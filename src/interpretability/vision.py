"""Read the image of an input, and run the model on a modified image.

Two levels (analysis.level):

tokens   the visual tokens the language model reads (Vision, FastVision). The vision encoder has
         already mixed the whole image: a token's position is NOT where its information comes
         from. On SmolVLM and Qwen2.5-VL-7B blank padding tokens score as much as the picture.
pixels   the image's pixels, cut into one block per token (PixelVision). The vision encoder runs
         on the modified image, so position means position in the picture.

Every experiment needs only two operations:

    m, v = vision.capture(enc)     margin and visual tokens (n_images, n_tokens, d) of an input
    m = vision.margin(enc, v)      margin of the same input with its visual tokens set to v

margin() is differentiable w.r.t. v. `forward` is any callable enc -> scalar margin tensor and
`module` the connector module (adapter.get_module(model)).

Vision       works with any model: the connector runs and its output is replaced.
FastVision   same results for the transformers models, without running the vision encoder again:
             margin() hands v directly to the language model. This matters because one example
             takes dozens of margins of the same image.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from interpretability.adapters import VisualHook

Forward = Callable[[dict], torch.Tensor]


class Vision:
    def __init__(self, forward: Forward, module: torch.nn.Module):
        self.forward, self.module = forward, module

    def capture(self, enc: dict) -> tuple[float, torch.Tensor]:
        with torch.no_grad(), VisualHook(self.module, "capture") as h:
            m = float(self.forward(enc))
        self.widths = h.widths
        return m, h.value

    def margin(self, enc: dict, value: torch.Tensor) -> torch.Tensor:
        with VisualHook(self.module, "force", source=value):
            return self.forward(enc)


class FastVision(Vision):
    def __init__(self, forward: Forward, module: torch.nn.Module, inner: Any):
        """inner: the transformers model whose forward calls get_image_features (model.model)."""
        super().__init__(forward, module)
        self.inner = inner
        self.widths: list[int] | None = None

    def margin(self, enc: dict, value: torch.Tensor) -> torch.Tensor:
        if self.widths is None:
            raise RuntimeError("capture() an input before margin()")
        main, *deep = value[0].split(self.widths, -1)
        # gemma3, internvl read one tensor (n_images, n_tokens, d); the others one per image
        pooled = value if self.inner.config.model_type in ("gemma3", "internvl") else [main]
        features = SimpleNamespace(pooler_output=pooled, deepstack_features=[[x] for x in deep])
        self.inner.get_image_features = lambda *args, **kwargs: features
        try:
            return self.forward(enc)
        finally:
            del self.inner.get_image_features  # the class's own method again


class PixelVision(Vision):
    """Vision on the pixels: "token" i is the block of (normalised) pixels of grid cell i."""

    def __init__(self, forward: Forward, adapter: Any):
        self.forward, self.adapter = forward, adapter

    def _blocks(self, enc: dict) -> torch.Tensor:
        pv = enc["pixel_values"]
        if self.adapter.merge:  # Qwen: one row per patch, merge x merge patches of a token in turn
            return pv.reshape(1, -1, self.adapter.merge**2 * pv.shape[-1])
        (h, w), a = pv.shape[-2:], self.adapter
        if a.tile:  # InternVL: (tiles and thumbnail, 3, h, w)
            x = pv.reshape(len(pv), 3, a.tile, h // a.tile, a.tile, w // a.tile)
            return x.permute(0, 2, 4, 1, 3, 5).reshape(1, len(pv) * a.tile**2, -1)
        x = pv.reshape(3, a.rows, h // a.rows, a.cols, w // a.cols)
        return x.permute(1, 3, 0, 2, 4).reshape(1, a.n_tokens, -1)

    def _pixels(self, value: torch.Tensor, enc: dict) -> torch.Tensor:
        pv = enc["pixel_values"]
        if self.adapter.merge:
            return value.reshape(pv.shape)
        (h, w), a = pv.shape[-2:], self.adapter
        if a.tile:
            x = value.reshape(len(pv), a.tile, a.tile, 3, h // a.tile, w // a.tile)
            return x.permute(0, 3, 1, 4, 2, 5).reshape(pv.shape)
        x = value.reshape(a.rows, a.cols, 3, h // a.rows, w // a.cols)
        return x.permute(2, 0, 3, 1, 4).reshape(pv.shape)

    def capture(self, enc: dict) -> tuple[float, torch.Tensor]:
        with torch.no_grad():
            return float(self.forward(enc)), self._blocks(enc).detach().clone()

    def margin(self, enc: dict, value: torch.Tensor) -> torch.Tensor:
        return self.forward(dict(enc) | {"pixel_values": self._pixels(value, enc)})
