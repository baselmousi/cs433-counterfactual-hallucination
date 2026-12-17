"""How alike the two photos of each pair look, measured by a vision-only model (DINOv2).

The score never sees the statements, so it cannot reflect a language prior: it is a
model-free measure of how hard a pair is to tell apart from the pixels alone.

For every pair in data/final/pairs.jsonl:
  1. load both photos and check their sha256 against the pairs file;
  2. remove the uniform grey frame of the Batch 1 display copies (letterboxing to 1600x1200),
     so that two framed photos do not look alike because of their frames; pilot photos are
     the originals and are left as they are;
  3. embed each photo with DINOv2 and take the cosine similarity of the two embeddings, once
     with the CLS token and once with the mean of the patch tokens.

Writes data/final/pair_similarity.csv (one row per pair) and pair_similarity.json (model id,
resolved revision, library versions, preprocessing, crop statistics).

    uv run --extra hf python scripts/pair_similarity.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "facebook/dinov2-base"
REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"  # pinned Hub commit
FRAMED_SOURCE = "labelstudio"  # Batch 1 display copies; pilot photos are "pilot_original"


def frame_box(img: Image.Image, tol: int = 10, min_content: float = 0.01
              ) -> tuple[int, int, int, int] | None:
    """(left, top, right, bottom) of the photo inside a uniform border, or None.

    The border colour is the median of the four corners; there is a border only if the four
    corners agree within ``tol``. A row (column) belongs to the photo when more than
    ``min_content`` of its pixels differ from the border colour by more than ``tol``.
    """
    a = np.asarray(img.convert("RGB"), dtype=np.int16)
    h, w, _ = a.shape
    corners = np.stack([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]])
    border = np.median(corners, axis=0)
    if np.abs(corners - border).max() > tol:
        return None
    differs = np.abs(a - border).max(axis=2) > tol
    rows = np.flatnonzero(differs.mean(axis=1) > min_content)
    cols = np.flatnonzero(differs.mean(axis=0) > min_content)
    if len(rows) == 0 or len(cols) == 0:
        return None
    box = (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)
    if box == (0, 0, w, h):
        return None
    return box


def load_photo(rel: str, sha256: str, framed: bool) -> tuple[Image.Image, bool]:
    path = ROOT / rel
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{rel}: sha256 differs from pairs.jsonl")
    img = Image.open(path).convert("RGB")
    box = frame_box(img) if framed else None
    return (img.crop(box), True) if box else (img, False)


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.inference_mode()
def embed(images: list[Image.Image], processor, model, device: str) -> tuple[np.ndarray, ...]:
    """L2-normalised CLS and mean-patch embeddings, one row per image."""
    inputs = processor(images=images, return_tensors="pt").to(device)
    out = model(**inputs)
    cls = torch.nn.functional.normalize(out.pooler_output.float(), dim=-1)
    patch = torch.nn.functional.normalize(out.last_hidden_state[:, 1:].float().mean(1), dim=-1)
    return cls.cpu().numpy(), patch.cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", default="data/final/pairs.jsonl")
    ap.add_argument("--out", default="data/final/pair_similarity.csv")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    pairs = [json.loads(line) for line in open(ROOT / args.pairs, encoding="utf-8")]
    device = pick_device()
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION).eval().to(device)

    rows, cropped = [], 0
    for start in range(0, len(pairs), args.batch_size):
        batch = pairs[start:start + args.batch_size]
        photos, crops = [], []
        for p in batch:
            for side in "AB":
                img, was_cropped = load_photo(p[f"image_{side}"], p[f"image_sha256_{side}"],
                                              p[f"image_source_{side}"] == FRAMED_SOURCE)
                photos.append(img)
                crops.append(was_cropped)
        cls, patch = embed(photos, processor, model, device)
        for i, p in enumerate(batch):
            a, b = 2 * i, 2 * i + 1
            rows.append({
                "pair_id": p["pair_id"], "set": p["set"],
                "sim_cls": round(float(cls[a] @ cls[b]), 6),
                "sim_patch": round(float(patch[a] @ patch[b]), 6),
                "cropped_A": crops[a], "cropped_B": crops[b],
            })
        cropped += sum(crops)
        print(f"{start + len(batch)}/{len(pairs)} pairs", flush=True)

    out = ROOT / args.out
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "versions": {pkg: version(pkg) for pkg in ("torch", "transformers", "pillow", "numpy")},
        "device": device,
        "preprocessing": "grey frame of Batch 1 display copies removed (frame_box), then the "
                         "model's own processor (resize 256, centre crop 224)",
        "embeddings": {"sim_cls": "cosine of pooler_output (layer-normed CLS token)",
                       "sim_patch": "cosine of the mean of the patch tokens"},
        "n_pairs": len(rows),
        "n_photos_cropped": cropped,
        "created": datetime.now(UTC).isoformat(),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(rows)} pairs, {cropped} framed photos cropped)")


if __name__ == "__main__":
    main()
