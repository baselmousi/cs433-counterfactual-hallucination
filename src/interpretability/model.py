"""Load a Step 2 model config for white-box use and run differentiable forwards.

Loading mirrors benchmark.backends.hf.HFBackend (same AutoProcessor / AutoModelForImageTextToText,
pinned revision, processor_kwargs, the same expect_image_processor / expect_visual_tokens
checks, the same answer token ids) so the white-box model sees exactly the inputs of the Step 2
benchmark. Differences, all deliberate:
  * the model is in eval mode with every parameter frozen (requires_grad False): gradients are
    only taken w.r.t. the visual-token leaf the VisualHook creates;
  * no torch.inference_mode (it forbids autograd); pure forwards use torch.no_grad;
  * one forward over the prompt (logits_to_keep=1) instead of generate(): the logits of the last
    prompt position are the logits of the first generated position used by Step 2.
Models that fill more than half of the GPU use activation checkpointing over the language model's
layers (checkpoint_layers): they are recomputed during backward instead of kept in memory, which
changes no number and is what should let the 30B-class models fit on one GPU.
A white-box config may override device, dtype and processor settings (model_overrides); the run
records what was in effect.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

import torch
from PIL import Image, ImageFilter

from benchmark.backends import hf
from benchmark.items import Item
from benchmark.run import load_model_config
from interpretability.adapters import VisualAdapter, adapter_for
from interpretability.metric import margin

ROOT = hf.ROOT


@dataclass
class LoadedModel:
    name: str
    cfg: dict[str, Any]
    model: Any
    processor: Any
    tokenizer: Any
    device: str
    dtype_name: str
    image_token_id: int | None
    answer_ids: dict[str, list[int]]
    adapter: VisualAdapter
    probe_visual_tokens: dict[str, int] = field(default_factory=dict)
    load_seconds: float = 0.0

    @property
    def true_ids(self) -> list[int]:
        return self.answer_ids["True"]

    @property
    def false_ids(self) -> list[int]:
        return self.answer_ids["False"]

    def provenance(self) -> dict[str, Any]:
        return {
            "model_config_name": self.name,
            "model_config": self.cfg,
            "device": self.device,
            "dtype": self.dtype_name,
            "gpu": torch.cuda.get_device_name(0) if self.device == "cuda" else None,
            "image_processor": hf.image_settings(getattr(self.processor, "image_processor", None)),
            "probe_visual_tokens": self.probe_visual_tokens,
            "image_token_id": self.image_token_id,
            "answer_token_ids": {
                w: {"ids": ids, "tokens": self.tokenizer.convert_ids_to_tokens(ids)}
                for w, ids in self.answer_ids.items()},
            "adapter": {"name": self.adapter.name, "module": self.adapter.module_path,
                        "rows": self.adapter.rows, "cols": self.adapter.cols,
                        "merge": self.adapter.merge,
                        "notes": self.adapter.notes},
            "load_seconds": round(self.load_seconds, 1),
        }


def merged_model_config(name: str, overrides: dict[str, Any] | None) -> dict[str, Any]:
    """configs/models/<name>.yaml with a white-box config's model_overrides applied
    (processor_kwargs and expect_image_processor are merged key by key, the rest replaced)."""
    cfg = copy.deepcopy(load_model_config(name))
    for key, value in (overrides or {}).items():
        if key in ("processor_kwargs", "expect_image_processor") and isinstance(value, dict):
            cfg[key] = {**(cfg.get(key) or {}), **value}
        else:
            cfg[key] = value
    return cfg


def checkpoint_layers(model: Any) -> int:
    """Recompute each language-model layer in backward instead of storing its activations.
    transformers' own gradient checkpointing only works in training mode; this one leaves the
    model in eval mode. Forwards without gradients are unchanged. Returns the layer count."""
    from torch.utils.checkpoint import checkpoint

    lm = getattr(model.model, "language_model", None) or getattr(model.model, "text_model", None)
    for layer in lm.layers:
        def forward(*args, _plain=layer.forward, **kwargs):
            if not torch.is_grad_enabled():
                return _plain(*args, **kwargs)
            return checkpoint(_plain, *args, use_reentrant=False, preserve_rng_state=False,
                              **kwargs)
        layer.forward = forward
    return len(lm.layers)


def load_model(name: str, overrides: dict[str, Any] | None = None) -> LoadedModel:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    start = time.perf_counter()
    cfg = merged_model_config(name, overrides)
    if cfg.get("backend") != "hf":
        raise ValueError(f"{name}: white-box analysis needs an hf model config, got "
                         f"{cfg.get('backend')!r}")
    device = hf.pick_device(cfg.get("device", "auto"))
    dtype_name = cfg.get("dtype", "bfloat16")
    revision = None if str(cfg.get("revision", "none")) == "none" else cfg["revision"]
    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(cfg["model_id"], revision=revision,
                                              **(cfg.get("processor_kwargs") or {}))
    hf.check_image_processor(getattr(processor, "image_processor", None),
                             cfg.get("expect_image_processor"))
    tok_id = hf.image_token_id(processor, cfg.get("visual_token"))
    probe = hf.check_visual_tokens(processor, tok_id, cfg.get("expect_visual_tokens"))
    dtype = hf.torch_dtype(dtype_name)
    if device == "cuda":
        model = AutoModelForImageTextToText.from_pretrained(
            cfg["model_id"], revision=revision, dtype=dtype, device_map="cuda")
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            cfg["model_id"], revision=revision, dtype=dtype).to(device)
    model.eval()
    model.requires_grad_(False)
    if any(m.training for m in model.modules()):
        raise RuntimeError("a module is still in training mode (dropout active)")
    if device == "cuda":  # only if the weights leave little room for activations
        free, total = torch.cuda.mem_get_info()
        if total - free > 0.5 * total:
            checkpoint_layers(model)
    answer_ids = hf.answer_token_ids(processor.tokenizer)
    return LoadedModel(name=name, cfg=cfg, model=model, processor=processor,
                       tokenizer=processor.tokenizer, device=device, dtype_name=dtype_name,
                       image_token_id=tok_id, answer_ids=answer_ids, adapter=adapter_for(model),
                       probe_visual_tokens=probe, load_seconds=time.perf_counter() - start)


def encode_messages(lm: LoadedModel, messages: list[dict], images: list[Image.Image]) -> dict:
    """Chat-templated, tokenised inputs on the model's device (as HFBackend._encode)."""
    messages = copy.deepcopy(messages)
    imgs = iter(images)
    for part in messages[0]["content"]:
        if part["type"] == "image":
            part["image"] = next(imgs)
    enc = lm.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt")
    enc = enc.to(lm.device)
    if lm.adapter.tile and images:  # InternVL: how the processor cut the image
        enc.tiles = lm.adapter.tile_grid(lm.processor, images[0].size)
    return enc


def encode_item(lm: LoadedModel, item: Item, root=ROOT) -> dict:
    """Inputs for a Step 2 item, built with the Step 2 helper (image first, then the text)."""
    messages, images = hf.build_inputs(item, root)
    return encode_messages(lm, messages, images)


def encode_blurred(lm: LoadedModel, item: Item, root=ROOT, radius: float = 0.05) -> dict:
    """encode_item with every image blurred (Gaussian, radius as a fraction of its longer side):
    colours and layout survive, the details that identify an object or a culture do not, and a
    blank area stays as it was."""
    messages, images = hf.build_inputs(item, root)
    return encode_messages(lm, messages, [
        im.filter(ImageFilter.GaussianBlur(radius * max(im.size))) for im in images])


def chat_prompt(lm: LoadedModel, item: Item, root=ROOT) -> str:
    messages, _ = hf.build_inputs(item, root)
    return lm.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def forward_margin(lm: LoadedModel, enc: dict) -> torch.Tensor:
    """Margin of one forward over the prompt (grad flows if enabled and a leaf requires it).

    The answer tokens' logits are computed in float32 from the last hidden state. The model's own
    bfloat16 logits come in steps of about 0.125, which hides the effect of small patches; Step 2
    margins carry that rounding, so the two agree to about 0.1-0.2, not exactly."""
    hidden = lm.model.model(**enc, use_cache=False).last_hidden_state[0, -1].float()
    head = lm.model.get_output_embeddings()
    ids = [*lm.true_ids, *lm.false_ids]
    z = head.weight[ids].float() @ hidden
    if getattr(head, "bias", None) is not None:
        z = z + head.bias[ids].float()
    cap = getattr(lm.model.config.get_text_config(), "final_logit_softcapping", None)
    if cap:
        z = torch.tanh(z / cap) * cap
    n = len(lm.true_ids)
    return margin(z, list(range(n)), list(range(n, len(ids))))


def generate_margin(lm: LoadedModel, enc: dict) -> dict[str, Any]:
    """The Step 2 scoring path, for a consistency check: greedy generate() of a few tokens with
    output_logits, Step 2's answer_logprob on the first step's raw logits."""
    with torch.inference_mode():
        out = lm.model.generate(**enc, **hf.GREEDY, max_new_tokens=4, output_logits=True,
                                return_dict_in_generate=True)
    logprobs = torch.log_softmax(out.logits[0][0].float(), dim=-1)
    lp_t = hf.answer_logprob(logprobs, lm.true_ids)
    lp_f = hf.answer_logprob(logprobs, lm.false_ids)
    new = out.sequences[0, enc["input_ids"].shape[1]:]
    return {"logprob_true": lp_t, "logprob_false": lp_f, "margin": lp_t - lp_f,
            "raw_output": lm.tokenizer.decode(new, skip_special_tokens=True).strip()}
