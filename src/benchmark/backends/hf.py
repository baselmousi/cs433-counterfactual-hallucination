"""Hugging Face transformers backend (Mac MPS and server GPU).

Any vision-language model that AutoModelForImageTextToText and AutoProcessor support, with the
model's own chat template. One user turn per item: the images first, then the prompt text. A
blank item gets a grey image (GREY) the size of its meta["blank_like"] image; text_only items
get no image.

Decoding is greedy (do_sample=False, repetition_penalty=1.0, the model's sampling defaults
cleared) for gen_params["max_new_tokens"] tokens, after torch.manual_seed(0).

Log-probs (when supports_logprobs, tf-style items only): from the raw logits at the first
generated position, log_softmax over the vocabulary, then for each answer word the logsumexp
over its single-token spellings "True" / " True" (resp. "False" / " False"). The token ids used
are reported by versions() and so saved in runs.jsonl.
"""

from __future__ import annotations

import os
import time
import warnings
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from benchmark.backends.base import Backend
from benchmark.items import BLANK, Item

ROOT = Path(__file__).resolve().parents[3]
GREY = (128, 128, 128)
ANSWER_WORDS = ("True", "False")
_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


# --- helpers (no model needed) ----------------------------------------------------------------


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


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
        self.dtype_name = cfg.get("dtype", "bfloat16")
        if self.device == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "1":
            warnings.warn("PYTORCH_ENABLE_MPS_FALLBACK is not set; run with "
                          "`uv run --env-file .env ...`", stacklevel=2)
        torch.manual_seed(0)
        revision = None if self.revision == "none" else self.revision
        self.processor = AutoProcessor.from_pretrained(
            self.model_id, revision=revision, **(cfg.get("processor_kwargs") or {}))
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, revision=revision, dtype=torch_dtype(self.dtype_name),
        ).to(self.device).eval()
        self.tokenizer = self.processor.tokenizer
        self.token_ids = answer_token_ids(self.tokenizer) if self.supports_logprobs else None

    def versions(self) -> dict[str, Any]:
        out = {
            "torch": version("torch"),
            "transformers": version("transformers"),
            "pillow": version("pillow"),
            "device": self.device,
            "dtype": self.dtype_name,
        }
        if self.token_ids:
            out["answer_token_ids"] = {
                word: {"ids": ids, "tokens": self.tokenizer.convert_ids_to_tokens(ids)}
                for word, ids in self.token_ids.items()
            }
        return out

    def _encode(self, item: Item) -> dict[str, torch.Tensor]:
        messages, images = build_inputs(item, self.root)
        imgs = iter(images)
        for part in messages[0]["content"]:
            if part["type"] == "image":
                part["image"] = next(imgs)
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt",
        )
        return inputs.to(self.device)

    def _generate_one(self, item: Item, gen_params: dict[str, Any]) -> dict[str, Any]:
        inputs = self._encode(item)
        start = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                max_new_tokens=int(gen_params.get("max_new_tokens", 16)),
                output_logits=True,
                return_dict_in_generate=True,
            )
        latency = time.perf_counter() - start
        new_tokens = out.sequences[0, inputs["input_ids"].shape[1]:]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        lp_true = lp_false = None
        if self.token_ids and "T" in item.answer_set:
            logprobs = torch.log_softmax(out.logits[0][0].float(), dim=-1)
            lp_true = answer_logprob(logprobs, self.token_ids["True"])
            lp_false = answer_logprob(logprobs, self.token_ids["False"])
        return self.output(raw_output=raw, logprob_true=lp_true, logprob_false=lp_false,
                           latency_s=latency)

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
