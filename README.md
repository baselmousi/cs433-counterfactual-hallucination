# cs433-counterfactual-hallucination
CS-433 Project 2 at EPFL: Benchmarking and interpreting hallucinations in vision-language models using cultural counterfactuals, in collaboration with QCRI.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) (Python 3.11). From the repo root:

```bash
uv sync
uv run pytest -q
```

## Getting the images

The pair metadata (`data/final/pairs.jsonl`) is in this repository; the images are not.
Download them as one zip file (~280 MB, 842 images) from Google Drive:

**[cs433_cf_images.zip](https://drive.google.com/file/d/1bab-9nPbJYiPGYiAInPW_LX0sAS0hfXn/view?usp=sharing)**

Either download it in the browser, or from the command line with
[gdown](https://github.com/wkentaro/gdown):

```bash
uvx gdown "https://drive.google.com/uc?id=1bab-9nPbJYiPGYiAInPW_LX0sAS0hfXn" -O cs433_cf_images.zip
```

Unzip it **at the repo root**. The zip already contains the `data/images/` folder, so the
images land in `data/images/`:

```bash
unzip cs433_cf_images.zip
```

Check that every image is there and unchanged (prints `0 missing or changed images`):

```bash
uv run python - <<'EOF'
import hashlib, json
from pathlib import Path
bad = [p[f"image_{s}"] for p in map(json.loads, open("data/final/pairs.jsonl")) for s in "AB"
       if not Path(p[f"image_{s}"]).exists()
       or hashlib.sha256(Path(p[f"image_{s}"]).read_bytes()).hexdigest() != p[f"image_sha256_{s}"]]
print(f"{len(bad)} missing or changed images", bad[:5])
EOF
```

The images were collected from the web for research use; they remain the property of their
owners (`source_url_A` / `source_url_B` in `pairs.jsonl` give the origin of each Batch 1 image).
Do not redistribute them.

## Data layout

```
data/
  final/                     in git
    pairs.jsonl                the benchmark: one line per image pair
    pairs_pilot.jsonl          the 47 pilot pairs only (a subset of pairs.jsonl)
  images/                    from the zip, not in git
    <pair_id>_A.jpg            e.g. v4-2_A.jpg, web-1002_A.jpg
    <pair_id>_B.jpg
  raw/                       annotation inputs used to build pairs.jsonl, not in git
```

Each pair has two images, A and B, of the same kind of thing from two cultures, and one
validated description per image. `pairs.jsonl` is the benchmark: every pair accepted by a
majority vote of the three annotators (at least 2 of 3).

Pair ids starting with `v4-` are the pilot pairs; ids starting with `web-` are Batch 1. Pilot images are the original images; Batch 1 images are the display
copies the annotators saw in Label Studio (1600x1200, with a grey frame).

Main fields of a `pairs.jsonl` record (every field exists for side `_A` and side `_B`):

| field | meaning |
|---|---|
| `pair_id`, `set`, `topic` | pair id, `pilot` or `batch1`, what the pair compares |
| `image_A` | image path relative to the repo root, e.g. `data/images/v4-2_A.jpg` |
| `image_sha256_A` | sha256 of that image file |
| `description_A` | final validated description (the ground truth) |
| `statement_A` | `"This image shows " + description`, the statement shown to the models |
| `label_A` | short label of the image (context only, not ground truth) |
| `rationale_A`, `rationale_boxes_A`, `rationale_valid_A` | visual cues, their boxes (0–1000 coordinates of the original image, not the display copy), and whether a majority of annotators accepted them |
| `in_unanimous_set` | all three annotators accepted the pair (a stricter subset; the benchmark uses every pair) |

`pairs.jsonl` is rebuilt from the raw annotation files with
`uv run --extra build python scripts/build_dataset.py`; this needs `data/raw/`, which is not
distributed.
