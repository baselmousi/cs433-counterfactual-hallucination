"""Architecture-specific access to the visual tokens a VLM's language model consumes.

The intervention point is the output of the vision -> language connector: a tensor of shape
(n_images, n_tokens, d) that the model then writes (masked_scatter) into inputs_embeds at
the image placeholder positions. Reading it, making it a gradient leaf and replacing rows of it
all happen in one forward hook on that module (VisualHook), so Attribution Patching and actual
activation patching act on exactly the same computational location.

Supported architectures:

    gemma3         model.multi_modal_projector   256 tokens, 16x16 grid, image squashed to a
                   square (896x896 -> SigLIP 64x64 patches -> 4x4 average pool)
    qwen2_5_vl     model.visual                  rows x cols read from each image's
                   image_grid_thw (aspect ratio kept); the module's output is already back in
                   image order (its merger alone works in window order)
    qwen3_vl(_moe) model.visual                  same; the output also holds the DeepStack
                   features that the first LM layers add at the image positions. A token's value
                   is the concatenation [main, deepstack_1, ...], so scores sum over every
                   stream and patching a token replaces all of its copies together
    internvl       model.multi_modal_projector   the image cut into tiles of 16x16 tokens, followed
                   by a thumbnail of the whole image (16x16 tokens). Every place is thus shown
                   twice: regions() groups a place's tile and thumbnail tokens, so they are
                   always patched together. Tiles per image: encode_messages sets enc.tiles
    smolvlm        model.connector               64 tokens, 8x8 grid (512x512 image)

Two images are position-aligned only if their grids are equal. Always true for gemma3; for Qwen
true for every Batch 1 pair (1600x1200 copies) and for an image and its grey reference, but for
almost no pilot pair: those pairs skip the contrastive mode (check_pair_alignment).

SmolVLM is for the CPU plumbing test only and needs image splitting off (otherwise the number of
tiles depends on the aspect ratio and clean/corrupted tokens are not aligned). Token order is
row-major on the grid; this is checked at run time by localisation_probe() (run.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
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
    merge: int = 0             # >0: grid read per image, image_grid_thw // merge (Qwen)
    tile: int = 0              # >0: tokens per side of an image tile (InternVL)
    tiles: tuple[int, int] = (0, 0)  # rows, columns of tiles of this image (InternVL)

    @property
    def keep_aspect(self) -> bool:
        """The model keeps the image's aspect ratio (else: squashed to a square)."""
        return self.merge > 0

    def for_inputs(self, enc: dict) -> VisualAdapter:
        """This adapter with the token grid of the (single) image of these inputs."""
        if self.tile:
            tiles = getattr(enc, "tiles", None)
            if tiles is None:
                raise ValueError("the inputs carry no tile grid (enc.tiles)")
            out = replace(self, tiles=tiles, rows=tiles[0] * self.tile,
                          cols=tiles[1] * self.tile)
            n = enc["pixel_values"].shape[0]
            if n * self.tile**2 != out.n_tokens:
                raise ValueError(f"{n} image tiles, expected {tiles} plus a thumbnail")
            return out
        if not self.merge:
            return self
        grid = enc["image_grid_thw"]
        if grid.shape[0] != 1 or int(grid[0, 0]) != 1:
            raise ValueError(f"expected one image, got image_grid_thw {grid.tolist()}")
        return replace(self, rows=int(grid[0, 1]) // self.merge,
                       cols=int(grid[0, 2]) // self.merge)

    @property
    def n_tokens(self) -> int:
        thumbnail = self.tile**2 if self.tiles[0] * self.tiles[1] > 1 else 0
        return self.rows * self.cols + thumbnail

    def tile_grid(self, processor: Any, size: tuple[int, int]) -> tuple[int, int]:
        """(rows, columns) of the tiles the InternVL processor cuts a (width, height) image into,
        by the processor's own function."""
        from transformers.models.got_ocr2.image_processing_got_ocr2 import (
            get_optimal_tiled_canvas,
        )

        ip = processor.image_processor
        cols, rows = get_optimal_tiled_canvas(
            (size[1], size[0]), (ip.size["height"], ip.size["width"]), ip.min_patches,
            ip.max_patches)
        return rows, cols

    def centers(self) -> tuple[np.ndarray, np.ndarray]:
        """(x, y) of every token's centre in normalised [0, 1] image coordinates, in the order
        the model has them."""
        if not self.tile:
            y, x = np.divmod(np.arange(self.n_tokens), self.cols)
            return (x + 0.5) / self.cols, (y + 0.5) / self.rows
        y, x = np.divmod(np.arange(self.tile**2), self.tile)
        xs, ys = [], []
        for k in range(self.tiles[0] * self.tiles[1]):
            r, c = divmod(k, self.tiles[1])
            xs.append((c * self.tile + x + 0.5) / self.cols)
            ys.append((r * self.tile + y + 0.5) / self.rows)
        if len(xs) > 1:  # thumbnail
            xs.append((x + 0.5) / self.tile)
            ys.append((y + 0.5) / self.tile)
        return np.concatenate(xs), np.concatenate(ys)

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

    def regions(self, target: int | None) -> tuple[VisualAdapter, np.ndarray]:
        """Group neighbouring tokens into about `target` rectangular regions (None, or fewer
        tokens than that: one region per token). Returns the adapter of the region grid and the
        region index of every token. Grids that do not divide evenly get regions whose sizes
        differ by at most one token per side."""
        side = max(1, round(math.sqrt(self.rows * self.cols / target))) if target else 1
        rows, cols = (max(1, round(n / side)) for n in (self.rows, self.cols))
        if self.tile:
            x, y = self.centers()
            region = (y * rows).astype(int) * cols + (x * cols).astype(int)
            return replace(self, rows=rows, cols=cols, tile=0, tiles=(0, 0)), region
        r = np.arange(self.rows) * rows // self.rows
        c = np.arange(self.cols) * cols // self.cols
        return replace(self, rows=rows, cols=cols), (r[:, None] * cols + c[None, :]).ravel()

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
    if mtype in ("qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe"):
        notes = "Qwen vision model output (merged 2x2 patches, image order)"
        if mtype != "qwen2_5_vl":
            notes += (f" + {len(cfg.vision_config.deepstack_visual_indexes)} DeepStack streams, "
                      "concatenated per token")
        return VisualAdapter(name=mtype, module_path="model.visual", rows=0, cols=0,
                             notes=notes, merge=cfg.vision_config.spatial_merge_size)
    if mtype == "internvl":
        v = cfg.vision_config

        def one(x):  # config values may be [h, w]
            return int(x[0]) if isinstance(x, list | tuple) else int(x)

        return VisualAdapter(
            name="internvl", module_path="model.multi_modal_projector", rows=0, cols=0,
            notes="InternVL projector output: image tiles (row by row), then a thumbnail",
            tile=int(one(v.image_size) // one(v.patch_size) * cfg.downsample_ratio))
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
    g_c, g_x = enc_clean.get("image_grid_thw"), enc_corr.get("image_grid_thw")
    if g_c is not None and g_x is not None and not torch.equal(g_c, g_x):
        problems.append(f"image grids differ: {g_c.tolist()} vs {g_x.tolist()}")
    t_c, t_x = (getattr(e, "tiles", None) for e in (enc_clean, enc_corr))
    if t_c != t_x:
        problems.append(f"image tiles differ: {t_c} vs {t_x}")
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


def pack_output(output: Any) -> torch.Tensor:
    """The visual tokens of a connector output as one tensor (n_images, n_tokens, d)."""
    if isinstance(output, torch.Tensor):  # several tiles of one image: one sequence
        return output.reshape(1, -1, output.shape[-1])
    main = getattr(output, "pooler_output", None)
    if not isinstance(main, torch.Tensor) or main.dim() != 2:
        raise TypeError(f"cannot read visual tokens from {type(output).__name__}")
    return torch.cat([main, *(getattr(output, "deepstack_features", None) or [])], -1)[None]


def unpack_output(value: torch.Tensor, output: Any) -> Any:
    """Inverse of pack_output: `output` with its visual tokens replaced by `value`."""
    if isinstance(output, torch.Tensor):
        return value.reshape(output.shape)
    deep = getattr(output, "deepstack_features", None) or []
    parts = value[0].split([output.pooler_output.shape[-1], *(x.shape[-1] for x in deep)], -1)
    fields = dict(output.items()) | {"pooler_output": parts[0]}
    if deep:
        fields["deepstack_features"] = list(parts[1:])
    return type(output)(**fields)


class VisualHook:
    """Forward hook on the connector module. Modes:

    capture  store a detached copy of the output (self.value); output unchanged
    grad     replace the output by a detached clone that requires grad (a leaf), stored in
             self.value: d(metric)/d(value) is then exactly the gradient w.r.t. the visual tokens
             the language model consumes
    force    replace the whole output by `source`, keeping its gradient (vision.py)
    patch    replace rows `tokens` (indices along the token axis, all images) by the same rows
             of `source`; the rest stays as computed. self.value is the patched output (detached)

    The connector must run exactly once per forward (one image); otherwise it raises.
    """

    def __init__(self, module: torch.nn.Module, mode: str = "capture",
                 source: torch.Tensor | None = None, tokens: list[int] | None = None):
        if mode not in ("capture", "grad", "patch", "force"):
            raise ValueError(f"unknown mode {mode!r}")
        if mode == "force" and source is None:
            raise ValueError("force mode needs source")
        if mode == "patch" and (source is None or tokens is None):
            raise ValueError("patch mode needs source and tokens")
        self.module, self.mode, self.source = module, mode, source
        self.tokens = None if tokens is None else torch.as_tensor(list(tokens), dtype=torch.long)
        self.value: torch.Tensor | None = None
        self.widths: list[int] = []  # widths of the concatenated streams (DeepStack: several)
        self.calls = 0
        self._handle = None

    def _hook(self, module, args, output):
        value = pack_output(output)
        self.widths = [value.shape[-1]] if isinstance(output, torch.Tensor) else [
            x.shape[-1] for x in (output.pooler_output,
                                  *(getattr(output, "deepstack_features", None) or []))]
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("connector ran more than once in one forward (several images?)")
        if self.mode == "capture":
            self.value = value.detach().clone()
            return None
        if self.mode == "grad":
            self.value = value.detach().clone().requires_grad_(True)
            return unpack_output(self.value, output)
        if self.mode == "force":
            self.value = self.source
            return unpack_output(self.source, output)
        if self.source.shape != value.shape:
            raise ValueError(f"patch source shape {tuple(self.source.shape)} != output shape "
                             f"{tuple(value.shape)}")
        patched = value.clone()
        idx = self.tokens.to(value.device)
        patched[:, idx] = self.source[:, idx].to(device=value.device, dtype=value.dtype)
        self.value = patched.detach()
        return unpack_output(patched, output)

    def __enter__(self) -> VisualHook:
        self._handle = self.module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
