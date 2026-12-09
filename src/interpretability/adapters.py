"""Architecture-specific access to the visual tokens a VLM's language model consumes.

The intervention point is the output of the vision -> language connector: a tensor of shape
(n_images, n_tokens, d_model) that the model then writes (masked_scatter) into inputs_embeds at
the image placeholder positions. Reading it, making it a gradient leaf and replacing rows of it
all happen in one forward hook on that module (VisualHook), so Attribution Patching and actual
activation patching act on exactly the same computational location.

Supported architectures (both squash the whole image to a fixed square, so token i covers the
same normalised region of every image, whatever its aspect ratio):

    gemma3   model.model.multi_modal_projector  256 tokens, 16x16 grid
             (896x896 image -> SigLIP 64x64 patches -> 4x4 average pool)
    smolvlm  model.model.connector              64 tokens, 8x8 grid
             (512x512 image -> 32x32 patches -> pixel shuffle by 4)

SmolVLM is for the CPU plumbing test only and needs image splitting off (otherwise the number of
tiles depends on the aspect ratio and clean/corrupted tokens are not aligned). Token order is
row-major on the grid; this is checked at run time by localisation_probe() (run.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class VisualAdapter:
    name: str
    module_path: str           # attribute path from the *ForConditionalGeneration model
    rows: int
    cols: int
    notes: str
    encoder_side: int = 0      # vision-encoder patches per side feeding the connector (0: unknown)
    encoder_dim: int = 0       # vision-encoder hidden size (connector input width)

    @property
    def n_tokens(self) -> int:
        return self.rows * self.cols

    def get_module(self, model: Any) -> torch.nn.Module:
        obj = model
        for part in self.module_path.split("."):
            obj = getattr(obj, part)
        return obj

    def token_cell(self, i: int) -> tuple[int, int]:
        """(row, col) of token i on the grid (row-major)."""
        return divmod(int(i), self.cols)

    def cell_box(self, i: int) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) of token i in normalised [0, 1] coordinates of the whole image."""
        r, c = self.token_cell(i)
        return c / self.cols, r / self.rows, (c + 1) / self.cols, (r + 1) / self.rows

    def grid(self, values) -> Any:
        """A flat per-token vector reshaped to (rows, cols)."""
        return values.reshape(self.rows, self.cols)


def _square_grid(n: int, what: str) -> int:
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError(f"{what}: {n} tokens is not a square grid")
    return side


def adapter_for(model: Any) -> VisualAdapter:
    """The adapter for a loaded model, with the grid read from the model's own config."""
    cfg = model.config
    mtype = getattr(cfg, "model_type", None)
    if mtype == "gemma3":
        side = _square_grid(int(cfg.mm_tokens_per_image), "gemma3 mm_tokens_per_image")
        v = cfg.vision_config
        return VisualAdapter(
            name="gemma3", module_path="model.multi_modal_projector", rows=side, cols=side,
            notes=("Gemma3MultiModalProjector output: SigLIP last hidden state of the 896x896 "
                   "image, 4x4 average pooled, RMS-normed, projected to the LM width; "
                   "masked_scatter'ed at <image_soft_token> positions."),
            encoder_side=v.image_size // v.patch_size, encoder_dim=v.hidden_size)
    if mtype in ("smolvlm", "idefics3"):
        v = cfg.vision_config
        patches = v.image_size // v.patch_size
        if patches % cfg.scale_factor:
            raise ValueError("smolvlm: patch grid not divisible by scale_factor")
        side = patches // cfg.scale_factor
        return VisualAdapter(
            name="smolvlm", module_path="model.connector", rows=side, cols=side,
            notes=("SmolVLM/Idefics3 connector output (pixel shuffle + linear projection) of one "
                   "square image; requires do_image_splitting=False."),
            encoder_side=patches, encoder_dim=v.hidden_size)
    raise NotImplementedError(
        f"no visual-token adapter for model_type {mtype!r}: add one in adapters.py after "
        "checking how its visual tokens are aligned across images")


def connector_mapping_check(adapter: VisualAdapter, model: Any) -> dict[str, Any]:
    """Exact check of the token -> grid-cell mapping of the connector itself: feed it an encoder
    output that is zero except at one patch (r, c) of the encoder grid (row-major, as the
    patch embedding flattens it) and verify that only the token of cell (r // k, c // k) is
    non-zero, k = encoder_side // rows. Probes the four corners and a few inner patches."""
    side, k = adapter.encoder_side, adapter.encoder_side // max(adapter.rows, 1)
    module = adapter.get_module(model)
    param = next(module.parameters())
    probes = sorted({(0, 0), (0, side - 1), (side - 1, 0), (side - 1, side - 1),
                     (side // 3, 2 * side // 3), (2 * side // 3 + 1, 1)})
    bad = []
    for r, c in probes:
        x = torch.zeros(1, side * side, adapter.encoder_dim, dtype=param.dtype,
                        device=param.device)
        x[0, r * side + c] = 1.0
        with torch.no_grad():
            y = module(x)[0]
        nz = (y.float().abs().sum(-1) > 0).nonzero().flatten().tolist()
        want = (r // k) * adapter.cols + c // k
        if nz != [want]:
            bad.append({"patch": (r, c), "tokens": nz, "expected": want})
    return {"probes": probes, "mismatches": bad, "passed": not bad}


def check_pair_alignment(adapter: VisualAdapter, enc_clean: dict, enc_corr: dict,
                         image_token_id: int | None) -> list[str]:
    """Reasons why clean/corrupted visual tokens are NOT position-aligned ([] when aligned).

    Requires identical input_ids (so the text and the number/positions of image placeholders
    are the same: only the pixels differ), identical pixel tensor shapes, an unpadded image,
    and exactly adapter.n_tokens visual placeholders."""
    problems = []
    ids_c, ids_x = enc_clean["input_ids"], enc_corr["input_ids"]
    if ids_c.shape != ids_x.shape or not torch.equal(ids_c, ids_x):
        problems.append("input_ids differ between clean and corrupted (text or image placeholder "
                        "layout is not identical)")
    pv_c, pv_x = enc_clean.get("pixel_values"), enc_corr.get("pixel_values")
    if pv_c is None or pv_x is None:
        problems.append("no pixel_values")
    elif pv_c.shape != pv_x.shape:
        problems.append(f"pixel_values shapes differ: {tuple(pv_c.shape)} vs {tuple(pv_x.shape)}")
    for name, enc in (("clean", enc_clean), ("corrupted", enc_corr)):
        pam = enc.get("pixel_attention_mask")
        if pam is not None and not bool(pam.all()):
            problems.append(f"{name} image is padded (pixel_attention_mask not all ones)")
    if image_token_id is not None:
        n = int((ids_c == image_token_id).sum())
        if n != adapter.n_tokens:
            problems.append(f"{n} visual placeholder tokens, adapter expects {adapter.n_tokens} "
                            "(image split into several tiles?)")
    return problems


class VisualHook:
    """Forward hook on the connector module. Modes:

    capture  store a detached copy of the output (self.value); output unchanged
    grad     replace the output by a detached clone that requires grad (a leaf), stored in
             self.value: d(metric)/d(value) is then exactly the gradient w.r.t. the visual tokens
             the language model consumes
    patch    replace rows `tokens` (indices along the token axis, all images) by the same rows
             of `source`; the rest stays as computed. self.value is the patched output (detached)

    The connector must run exactly once per forward (one image); otherwise it raises.
    """

    def __init__(self, module: torch.nn.Module, mode: str = "capture",
                 source: torch.Tensor | None = None, tokens: list[int] | None = None):
        if mode not in ("capture", "grad", "patch"):
            raise ValueError(f"unknown mode {mode!r}")
        if mode == "patch" and (source is None or tokens is None):
            raise ValueError("patch mode needs source and tokens")
        self.module, self.mode, self.source = module, mode, source
        self.tokens = None if tokens is None else torch.as_tensor(list(tokens), dtype=torch.long)
        self.value: torch.Tensor | None = None
        self.calls = 0
        self._handle = None

    def _hook(self, module, args, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"connector output is {type(output).__name__}, expected a tensor")
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("connector ran more than once in one forward (several images?)")
        if self.mode == "capture":
            self.value = output.detach().clone()
            return None
        if self.mode == "grad":
            leaf = output.detach().clone().requires_grad_(True)
            self.value = leaf
            return leaf
        if self.source.shape != output.shape:
            raise ValueError(f"patch source shape {tuple(self.source.shape)} != output shape "
                             f"{tuple(output.shape)}")
        patched = output.clone()
        idx = self.tokens.to(output.device)
        patched[:, idx] = self.source[:, idx].to(device=output.device, dtype=output.dtype)
        self.value = patched.detach()
        return patched

    def __enter__(self) -> VisualHook:
        self._handle = self.module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
