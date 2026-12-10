"""Hugging Face transformers backend (Mac MPS and server GPU).

Any vision-language model that AutoModelForImageTextToText and AutoProcessor support, with the
model's own chat template. One user turn per item: the images first, then the prompt text. A
blank item gets a grey image (GREY) the size of its meta["blank_like"] image; text_only items
get no image.

Decoding is greedy (do_sample=False, repetition_penalty=1.0, the model's sampling defaults
cleared) for gen_params["max_new_tokens"] tokens, after torch.manual_seed(0). The generation
config generate() actually uses (the model's generation_config.json merged with these
overrides, by generate's own merge function) is saved in runs.jsonl.

Log-probs (when supports_logprobs, tf-style items only): from the raw logits at the first
generated position, log_softmax over the vocabulary, then for each answer word the logsumexp
over its single-token spellings "True" / " True" (resp. "False" / " False"). The token ids used
are reported by versions() and so saved in runs.jsonl.

Image resolution: processor_kwargs go to AutoProcessor.from_pretrained, but which keys a
transformers version honours varies (5.22 ignores Qwen's `size` and needs min_pixels /
max_pixels). So a model config may give `expect_image_processor`: settings the loaded image
processor must have (compared with image_processor.to_dict(); for a dict, only the keys given).
Loading fails if they differ. The settings in effect are saved in runs.jsonl either way.
Because to_dict() can disagree with what the processor does (InternVL's processor tiles by
default while to_dict() says crop_to_patches=False), a config may also give
`expect_visual_tokens`: {"<W>x<H>": n}, the number of visual tokens a grey W x H image must get.
The processor encodes such a probe image at load time and loading fails on a mismatch.

Visual tokens are counted as the processor's image token, or as the token named by the config's
`visual_token` when that token is not the one repeated per image (Gemma 3: the processor's image
token is <start_of_image>, once per image; the 256 visual tokens are <image_soft_token>).

On CUDA the weights are loaded straight onto the GPU (device_map), so a job needs little CPU RAM.
The config's `device_map` says how: "cuda" (the default) puts the whole model on one GPU; "auto"
splits its layers over every GPU the job can see (e.g. a 32B model on two 46 GB L40S), and the
inputs go to the device of the first layers. Loading fails if accelerate had to put any part of
the model on the CPU or disk (it does so silently when the GPUs are too small, and runs very
slowly). runs.jsonl records every visible GPU and the layer -> device map.

Per item, the output also has n_input_tokens (prompt length) and n_visual_tokens (image
placeholder tokens in the prompt). versions() also holds the chat-templated prompt of the first
item of each condition (`example_prompts`).
"""

from __future__ import annotations

import os
import re
import time
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from benchmark.backends.base import Backend
from benchmark.items import BLANK, Item

ROOT = Path(__file__).resolve().parents[3]
GREY = (128, 128, 128)
ANSWER_WORDS = ("True", "False")
# generate() overrides: greedy, the model's sampling defaults cleared
GREEDY = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None,
          "repetition_penalty": 1.0}
# effective generation-config keys saved in runs.jsonl
GENERATION_KEYS = ("do_sample", "temperature", "top_p", "top_k", "min_p", "typical_p",
                   "repetition_penalty", "no_repeat_ngram_size", "num_beams", "max_new_tokens",
                   "eos_token_id", "pad_token_id", "bos_token_id", "cache_implementation")
# image_processor.to_dict() keys saved in runs.jsonl (when present)
IMAGE_SETTINGS = ("size", "min_pixels", "max_pixels", "max_image_size", "patch_size",
                  "merge_size", "do_resize", "do_image_splitting", "crop_to_patches",
                  "min_patches", "max_patches", "do_pan_and_scan")
_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _version_or_none(pkg: str) -> str | None:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


# --- helpers (no model needed) ----------------------------------------------------------------


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


DEVICE_MAPS = ("cuda", "auto")
_OFF_GPU = {"cpu", "disk"}


def resolve_device_map(device: str, device_map: str | None) -> str | None:
    """The device_map passed to from_pretrained: on CUDA, the config's value ("cuda" when not
    given). Off CUDA the model is moved with .to(device), so the result is None, and a config
    asking for "auto" there is refused rather than silently ignored."""
    if device != "cuda":
        if device_map not in (None, "cuda"):
            raise ValueError(f"device_map {device_map!r} needs CUDA, but the device is {device!r}")
        return None
    device_map = device_map or "cuda"
    if device_map not in DEVICE_MAPS:
        raise ValueError(f"device_map must be one of {list(DEVICE_MAPS)}, got {device_map!r}")
    return device_map


def check_on_gpu(hf_device_map: dict[str, Any] | None) -> None:
    """Fail if any module of the loaded model sits on the CPU or disk (offloaded)."""
    off = sorted(name for name, dev in (hf_device_map or {}).items() if str(dev) in _OFF_GPU)
    if off:
        raise RuntimeError(
            f"{len(off)} module(s) offloaded to CPU/disk, e.g. {off[:3]}: the model does not fit "
            "on the visible GPUs; request more GPUs (sbatch --gres=gpu:N) or a larger GPU"
        )


def device_summary(hf_device_map: dict[str, Any] | None) -> dict[str, int] | None:
    """Number of top-level modules placed on each device, e.g. {"0": 40, "1": 39}."""
    if not hf_device_map:
        return None
    counts: dict[str, int] = {}
    for dev in hf_device_map.values():
        counts[str(dev)] = counts.get(str(dev), 0) + 1
    return counts


def gpu_names() -> list[str]:
    """Names of every GPU this process can see (empty without CUDA)."""
    if not torch.cuda.is_available():
        return []
    return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]


def torch_dtype(name: str) -> torch.dtype:
    if name not in _DTYPES:
        raise ValueError(f"dtype must be one of {sorted(_DTYPES)}, got {name!r}")
    return _DTYPES[name]


def _open_rgb(path: Path) -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(f"missing image {path}")
    with Image.open(path) as img:
        return img.convert("RGB")


def build_inputs(item: Item, root: Path = ROOT) -> tuple[list[dict], list[Image.Image]]:
    """(chat messages, images) for one item: one user turn, image placeholders then the text."""
    images = []
    for img in item.images:
        if img == BLANK:
            size = _open_rgb(root / item.meta["blank_like"]).size
            images.append(Image.new("RGB", size, GREY))
        else:
            images.append(_open_rgb(root / img))
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": item.text}]
    return [{"role": "user", "content": content}], images


def answer_token_ids(tokenizer: Any) -> dict[str, list[int]]:
    """word -> ids of its single-token spellings, with and without a leading space."""
    out = {}
    for word in ANSWER_WORDS:
        ids = []
        for variant in (word, " " + word):
            enc = tokenizer.encode(variant, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(enc[0])
        if not ids:
            raise ValueError(f"no single-token spelling of {word!r}; set supports_logprobs: false")
        out[word] = ids
    return out


def image_settings(image_processor: Any) -> dict[str, Any]:
    """The resolution-related settings of a loaded image processor (IMAGE_SETTINGS keys)."""
    if image_processor is None:
        return {}
    d = image_processor.to_dict()
    return {k: d[k] for k in IMAGE_SETTINGS if k in d}


def check_image_processor(image_processor: Any, expected: dict[str, Any] | None) -> None:
    """Raise if the loaded image processor does not have the expected settings."""
    if not expected:
        return
    if image_processor is None:
        raise ValueError("expect_image_processor is set but the processor has no image processor")
    actual = image_processor.to_dict()
    bad = []
    for key, want in expected.items():
        have = actual.get(key)
        if isinstance(want, dict):
            have_sub = {k: (have or {}).get(k) for k in want}
            if have_sub != want:
                bad.append(f"{key}: expected {want}, got {have}")
        elif have != want:
            bad.append(f"{key}: expected {want!r}, got {have!r}")
    if bad:
        raise ValueError("image processor settings differ from expect_image_processor (check "
                         "which processor_kwargs this transformers version honours): "
                         + "; ".join(bad))


def image_token_id(processor: Any, token: str | None = None) -> int | None:
    """Id of the token counted as a visual token: `token` (a model config's visual_token) if
    given, else the image placeholder token the processor expands per image, if it has one."""
    if token is not None:
        tok = processor.tokenizer
        tid = tok.convert_tokens_to_ids(token)
        if tid is None or tid == tok.unk_token_id:
            raise ValueError(f"visual_token {token!r} is not a token of this tokenizer")
        return tid
    tid = getattr(processor, "image_token_id", None)
    if tid is None and getattr(processor, "image_token", None) is not None:
        tid = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    return tid


def _probe_size(key: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)x(\d+)", str(key))
    if not m:
        raise ValueError(f"expect_visual_tokens keys are '<width>x<height>', got {key!r}")
    return int(m.group(1)), int(m.group(2))


def count_visual_tokens(processor: Any, token_id: int, size: tuple[int, int]) -> int:
    """Visual tokens the processor gives a grey image of `size` (W, H) in a one-turn chat."""
    messages = [{"role": "user", "content": [
        {"type": "image", "image": Image.new("RGB", size, GREY)},
        {"type": "text", "text": "Describe the image."}]}]
    enc = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                        return_dict=True, return_tensors="pt")
    return int((enc["input_ids"][0] == token_id).sum())


def check_visual_tokens(processor: Any, token_id: int | None,
                        expected: dict[str, int] | None) -> dict[str, int]:
    """Raise unless grey probe images get the expected numbers of visual tokens; returns the
    counts ({} when nothing is expected)."""
    if not expected:
        return {}
    if token_id is None:
        raise ValueError("expect_visual_tokens is set but no visual token is known; set "
                         "visual_token in the model config")
    got = {key: count_visual_tokens(processor, token_id, _probe_size(key)) for key in expected}
    bad = [f"{k}: expected {expected[k]}, got {got[k]}" for k in expected if got[k] != expected[k]]
    if bad:
        raise ValueError("visual tokens per probe image differ from expect_visual_tokens (check "
                         "which processor_kwargs this transformers version honours): "
                         + "; ".join(bad))
    return got


def effective_generation_config(model: Any, overrides: dict[str, Any]) -> dict[str, Any] | None:
    """The generation settings generate(**overrides) uses: the model's generation_config merged
    with the overrides by generate's own merge function (GENERATION_KEYS only)."""
    prepare = getattr(model, "_prepare_generation_config", None)
    if prepare is None:
        return None
    gc, _ = prepare(None, **overrides)
    d = gc.to_dict()
    return {k: d.get(k) for k in GENERATION_KEYS}


def answer_logprob(logprobs: torch.Tensor, ids: list[int]) -> float:
    """log P(any of ids) from a 1-D log-softmax vector."""
    return float(torch.logsumexp(logprobs[ids].float(), dim=0))


# --- backend ----------------------------------------------------------------------------------


class HFBackend(Backend):
    name = "hf"

    def __init__(self, cfg: dict[str, Any]):
        super().__init__(cfg)
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.root = ROOT
        self.device = pick_device(cfg.get("device", "auto"))
        self.device_map = resolve_device_map(self.device, cfg.get("device_map"))
        self.dtype_name = cfg.get("dtype", "bfloat16")
        if self.device == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "1":
            warnings.warn("PYTORCH_ENABLE_MPS_FALLBACK is not set; run with "
                          "`uv run --env-file .env ...`", stacklevel=2)
        torch.manual_seed(0)
        revision = None if self.revision == "none" else self.revision
        self.processor = AutoProcessor.from_pretrained(
            self.model_id, revision=revision, **(cfg.get("processor_kwargs") or {}))
        self.image_processor = getattr(self.processor, "image_processor", None)
        check_image_processor(self.image_processor, cfg.get("expect_image_processor"))
        self.image_token_id = image_token_id(self.processor, cfg.get("visual_token"))
        self.probe_visual_tokens = check_visual_tokens(
            self.processor, self.image_token_id, cfg.get("expect_visual_tokens"))
        dtype = torch_dtype(self.dtype_name)
        if self.device_map is not None:  # straight onto the GPU(s): no CPU copy of the weights
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_id, revision=revision, dtype=dtype, device_map=self.device_map).eval()
            self.hf_device_map = getattr(self.model, "hf_device_map", None)
            check_on_gpu(self.hf_device_map)
            self.input_device = self.model.device  # where the first layers are
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_id, revision=revision, dtype=dtype).to(self.device).eval()
            self.hf_device_map = None
            self.input_device = self.device
        self.tokenizer = self.processor.tokenizer
        self.token_ids = answer_token_ids(self.tokenizer) if self.supports_logprobs else None
        self.example_prompts: dict[str, dict[str, str]] = {}

    def versions(self) -> dict[str, Any]:
        out = {
            "torch": version("torch"),
            "transformers": version("transformers"),
            "torchvision": _version_or_none("torchvision"),
            "pillow": version("pillow"),
            "device": self.device,
            "gpu": torch.cuda.get_device_name(0) if self.device == "cuda" else None,
            "gpus": gpu_names() if self.device == "cuda" else [],
            "device_map": self.device_map,
            "modules_per_device": device_summary(self.hf_device_map),
            "hf_device_map": ({k: str(v) for k, v in self.hf_device_map.items()}
                              if self.hf_device_map else None),
            "torch_cuda": torch.version.cuda,
            "dtype": self.dtype_name,
            "image_processor": image_settings(self.image_processor),
            "probe_visual_tokens": self.probe_visual_tokens,
            "generation_config": {
                "model_defaults": self.model.generation_config.to_diff_dict(),
                "effective": effective_generation_config(self.model, self._generate_kwargs(
                    self.cfg.get("gen_params") or {})),
            },
            "example_prompts": self.example_prompts,
        }
        if self.token_ids:
            out["answer_token_ids"] = {
                word: {"ids": ids, "tokens": self.tokenizer.convert_ids_to_tokens(ids)}
                for word, ids in self.token_ids.items()
            }
        return out

    def _encode(self, item: Item) -> dict[str, torch.Tensor]:
        messages, images = build_inputs(item, self.root)
        if item.condition not in self.example_prompts:
            self.example_prompts[item.condition] = {
                "item_id": item.item_id,
                "prompt": self.processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False),
            }
        imgs = iter(images)
        for part in messages[0]["content"]:
            if part["type"] == "image":
                part["image"] = next(imgs)
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt",
        )
        return inputs.to(self.input_device)

    @staticmethod
    def _generate_kwargs(gen_params: dict[str, Any]) -> dict[str, Any]:
        return GREEDY | {"max_new_tokens": int(gen_params.get("max_new_tokens", 16))}

    def _generate_one(self, item: Item, gen_params: dict[str, Any]) -> dict[str, Any]:
        inputs = self._encode(item)
        start = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                **self._generate_kwargs(gen_params),
                output_logits=True,
                return_dict_in_generate=True,
            )
        latency = time.perf_counter() - start
        input_ids = inputs["input_ids"][0]
        n_visual = (int((input_ids == self.image_token_id).sum())
                    if self.image_token_id is not None else None)
        new_tokens = out.sequences[0, inputs["input_ids"].shape[1]:]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        lp_true = lp_false = None
        if self.token_ids and "T" in item.answer_set:
            logprobs = torch.log_softmax(out.logits[0][0].float(), dim=-1)
            lp_true = answer_logprob(logprobs, self.token_ids["True"])
            lp_false = answer_logprob(logprobs, self.token_ids["False"])
        return self.output(raw_output=raw, logprob_true=lp_true, logprob_false=lp_false,
                           latency_s=latency, n_input_tokens=int(input_ids.shape[0]),
                           n_visual_tokens=n_visual)

    def generate(self, items: list[Item], gen_params: dict[str, Any]) -> list[dict[str, Any]]:
        outs = []
        for item in items:
            try:
                outs.append(self._generate_one(item, gen_params))
            except Exception as e:  # one failing item must not stop the run
                if self.device == "mps":
                    torch.mps.empty_cache()
                outs.append(self.output(error=f"{type(e).__name__}: {e}"))
        return outs
