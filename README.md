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

## Running experiments

An experiment config (`configs/experiments/*.yaml`) names the dataset, the model configs
(`configs/models/*.yaml`) and the conditions with their prompts (`configs/prompts/*.yaml`).
Everything a run produces goes to `results/<run_id>/`. The finished runs used in the report are
in git (see [Results in the repository](#results-in-the-repository)); new runs are not, until
they are added on purpose:

| file | content |
|---|---|
| `results.jsonl` | one line per model call, append-only: raw output, parsed answer, log-probs, latency, prompt and visual token counts |
| `plan.jsonl` | the item grid of the latest invocation (with gold answers and the unanimous flag) |
| `runs.jsonl` | one line per invocation: resolved config, library versions, git commit, GPU, image processor settings in effect, the chat-templated prompt of one item per condition |
| `metrics_all.csv`, `metrics_unanimous.csv` | written by `make_report.py` |

```bash
uv run python scripts/run_experiment.py configs/experiments/smoke_mock.yaml      # no model
uv sync --extra hf                                                                # transformers + torch
uv run --extra hf --env-file .env python scripts/run_experiment.py configs/experiments/pilot_qwen3b.yaml --max-pairs 5
uv run python scripts/make_report.py results/<run_id>                             # all pairs
uv run python scripts/make_report.py results/<run_id> --subset unanimous          # robustness check
```

Runs are resumable: rerunning a config skips every item that already has a non-error result
(matched by a cache key over model, revision, item, prompt text, image hashes and generation
parameters). The cache key does **not** include a model config's `dtype`,
`processor_kwargs` or `expect_image_processor`: when you change any of them, give the
experiment a new `run_id`.

**Image resolution.** The Qwen2.5-VL configs cap images at about 1024 visual tokens
(`max_pixels: 802816`), so the large pilot originals and the 1600x1200 Batch 1 copies get the
same budget. Which `processor_kwargs` keys transformers honours changes between versions
(5.22 needs `min_pixels` / `max_pixels` and silently ignores `size`), so each config also
states `expect_image_processor`: the backend refuses to load if those settings are not in
effect. Run ids ending in `_px1024` use the cap; the earlier pilot runs without the suffix used
full resolution (up to ~16k visual tokens per pilot image).

**On the Mac** (MPS): put `PYTORCH_ENABLE_MPS_FALLBACK=1` in `.env` and pass `--env-file .env`.
Qwen2.5-VL-3B takes about 1-2 s per call, so the full core grid (20 items per pair) on all
pairs takes a few hours; try `--max-pairs` first.

## Results in the repository

The finished runs are versioned (about 160 MB, no file over 6 MB), so every table and figure can
be recomputed without a GPU. All runs are greedy, on 421 pairs, on Kuma L40S GPUs (two for the
27–32B models):

| folders | what | per pair |
|---|---|---|
| `results/full_<model>_<tag>/` (13 models) | core grid: tf_v1–v3, blank, text_only, fc_v1, plus tf_v0 at 16 tokens (9 smaller models) | 20 or 24 calls |
| `results/abstain_<model>_<tag>/` (13 models) | `tf_v1_abstain` (True / False / Unsure) on tf, blank and text_only | 8 calls |
| `results/tf_v0_512_<model>_<tag>/` (9 models) | tf_v0 with up to 512 new tokens (not used in the report) | 4 calls |
| `results/pilot_full_qwen2_5_vl_{3b,7b}_px1024/` | first core-grid runs on the 47 pilot pairs | 20 calls |
| `results/analysis/` | `analysis.py` and `slides.py` (Basel's analysis of the first 7 full runs, Dec 9) with the tables, figures and slide tables they wrote; `tables/abstain_vs_tf_v1_*.csv` compare the abstain prompt with tf_v1 | |

```bash
uv run python scripts/make_report.py results/full_qwen3_vl_8b_vt1024   # recompute its metrics
```

Recomputing gives the stored values; runs reported before M10 gain `reject_rate` rows for the
controls. `results/analysis/analysis.py` also reads `data/raw/` (not distributed) for the
annotator tables. The Slurm logs are not included. One tf_v0_512 answer quotes a contact address
printed on a product package in a photo (pair web-5313).

## Running on a Slurm cluster

The scripts in `scripts/slurm/` were used on a cluster with A100 GPUs and work on any Slurm
cluster: they set only `--gres=gpu:1`, CPUs, memory and time, and you pass the cluster's
partition, account and QOS to `sbatch` (list yours with `sinfo -s` and
`sacctmgr show assoc user=$USER`). Submit everything from the repo root.

1. Clone the repo, then get the images with the zip above (`data/raw/` is not needed to run).
2. Create `.env` at the repo root (gitignored):

   ```bash
   HF_HOME=/path/on/a/large/disk/hf_cache   # weights are 4-67 GB per model; home quotas are small
   HF_TOKEN=<read token>                    # only for gated models (Gemma); never printed
   TORCH_CUDA_INDEX=cu128                   # only if the driver is too old, see below
   ```

   `uv.lock` pins the PyPI torch, which needs a recent NVIDIA driver. If `nvidia-smi` on a GPU
   node shows a "CUDA Version" older than that torch's build (on the A100 cluster it was 12.8),
   set `TORCH_CUDA_INDEX`: `setup_env.sh` then replaces torch and torchvision with that
   PyTorch index's build (torch 2.11.0 / torchvision 0.26.0 by default). Every job script sets
   `UV_NO_SYNC=1`, so `uv run` never puts the locked torch back; rerun `setup_env.sh` after
   pulling a change to `uv.lock`.
3. Set up and check (logs in `logs/<job>-<id>.out`):

   ```bash
   sbatch -p <partition> -A <account> scripts/slurm/setup_env.sh   # env + weights + tests
   sbatch -p <partition> -A <account> scripts/slurm/check_env.sh   # ends in ALL CHECKS PASSED
   ```

   `setup_env.sh` downloads the weights, so it needs internet; if compute nodes have none, run
   it on a login node with `bash scripts/slurm/setup_env.sh`.
4. Run the core grid (each model in turn on one GPU, then `make_report.py` for both subsets):

   ```bash
   sbatch -p <partition> -A <account> scripts/slurm/run_pilot_qwen.sh                # 47 pilot pairs
   sbatch -p <partition> -A <account> --time=12:00:00 scripts/slurm/run_full_qwen.sh  # all pairs
   sbatch -p <partition> -A <account> scripts/slurm/run_full_qwen.sh qwen2_5_vl_7b    # one model
   ```

   A job that dies or times out can simply be resubmitted: finished items are skipped.
5. Copy `results/<run_id>/` back with `rsync`, then add finished runs to git on a branch (see
   [Results in the repository](#results-in-the-repository)).

### More models: one job per model

`configs/models/` has one config per model (pinned revision, image settings and the load-time
checks), and `configs/experiments/{pilot_full,full}_<model>.yaml` the same core grid as Qwen2.5.
Each model runs as its own job on its own GPU (two on Kuma for the 27B to 32B models):

| model | weights (bf16) | GPUs | visual tokens per image | run_id tag |
|---|---|---|---|---|
| `qwen3_vl_2b`, `qwen3_vl_4b`, `qwen3_vl_8b` | 4, 9, 18 GB | Kuma L40S | at most 1024, the Qwen2.5 cap (small images: ~20% fewer than Qwen2.5) | `vt1024` |
| `qwen3_vl_32b`, `qwen3_vl_30b_a3b` (MoE) | 67, 62 GB | one A100 80GB, or two Kuma L40S | at most 1024 | `vt1024` |
| `qwen2_5_vl_32b` | 67 GB | one A100 80GB, or two Kuma L40S | at most 1024 | `vt1024` |
| `internvl3_5_8b`, `internvl3_5_14b` | 17, 30 GB | Kuma L40S | 1280: 2x2 tiles of 448 px + thumbnail | `vt1280` |
| `gemma3_4b`, `gemma3_12b` | 9, 24 GB | Kuma L40S | 256: one 896x896 image | `vt256` |
| `gemma3_27b` | 55 GB | one A100 80GB, or two Kuma L40S | 256 | `vt256` |

(`px1024` in the Qwen2.5-VL-3B/7B run ids means the same as `vt1024`.) The chat templates are
used as the models ship them: only Qwen2.5-VL adds a system prompt ("You are a helpful
assistant."); none of these models runs in a thinking mode. Gemma is gated: accept its license
on Hugging Face and put `HF_TOKEN=<read token>` in `.env` (scripts never print it).

```bash
# 1. weights at the pinned revisions (no GPU; on Kuma use the login node if CPU-only jobs are refused)
sbatch -p <partition> scripts/slurm/download_models.sh qwen3_vl_4b qwen3_vl_8b
# 2. each model cached, processor checks pass, smoke run with the first model
sbatch -p <partition> scripts/slurm/check_env.sh qwen3_vl_4b qwen3_vl_8b
# 3. one job per model, resources from the table in queue_models.sh (prints the job ids)
bash scripts/slurm/queue_models.sh kuma --split pilot qwen3_vl_4b qwen3_vl_8b
bash scripts/slurm/queue_models.sh kuma --split full --after <jobid> qwen3_vl_8b
```

`queue_models.sh` knows two clusters: `kuma` (`-p l40s`, memory as `--mem-per-cpu=5800M`) and
`qcri` (`-p gpu-A100 -A a100 -q a100_qos --gres=gpu:A100_80GB:1`, `--mem`); add account or
QOS with `KUMA_SBATCH_ARGS` / `QCRI_SBATCH_ARGS` in `.env`. It refuses a model that does not
fit that cluster, and asks for as many GPUs as the model's row says (`kuma:2` = two L40S).
`--dry-run` prints the `sbatch` commands without submitting. One model by hand: `sbatch
<options> scripts/slurm/run_full.sh <model> pilot|full` (pass a memory option: the script sets
none, and `--gres=gpu:2` for a 32B model on Kuma).

**tf_v0 with 512 tokens.** tf_v0 (`<statement> True or False?`) does not ask for a one-word
answer, so most models explain first and 16 new tokens cut many verdicts off. It is rerun alone
with up to 512 tokens (`configs/experiments/tf_v0_512_<model>.yaml`, which set `gen_params:
{max_new_tokens: 512}`; an experiment config may override only `max_new_tokens`, and the value
is part of the cache key). Decoding is greedy, so the first 16 tokens equal the `full_*` run's.
**tf_v0 is not used in the report**: its long answers have no fixed answer position, so the
first-word parser can pick a word from the explanation, and the first-token log-probs do not
hold the answer. The configs and runs stay as they were executed (the `full_*` runs of the 9
models include tf_v0 at 16 tokens); the analysis leaves out every tf_v0 cell. Other splits than
pilot and full take the full time column unless `--time` is given:

```bash
bash scripts/slurm/queue_models.sh kuma --split tf_v0_512 --time 08:00:00 qwen2_5_vl_3b gemma3_12b
```

**Abstain controls.** `tf_v1_abstain` is tf_v1 with a third answer, Unsure (answer set
`[T, F, U]`): it tests whether models accept statements in the blank and text_only controls
because of a language prior or because only True/False is allowed. It also runs on tf with the
real images, to tell selective abstention (Unsure only without evidence) from blanket hedging.
`configs/experiments/abstain_<model>.yaml`: tf, blank and text_only with that prompt, 8 items
per pair, 16 new tokens, run_id `abstain_<model>_<tag>` with the tag of the model's `full_*`
run. The control tables report `reject_rate` (share of False) beside accept, U and X rates.
The tf `score_discrimination` of this prompt uses logP(True) − logP(False) only and ignores
Unsure. The parser does not strip an echo of "true, false, or unsure" (it would read as True),
so check raw outputs first (`smoke_abstain.yaml`: 5 pairs, two models, `run_full.sh abstain
smoke`). Create the run folders on `/scratch` and symlink them into `results/` before queueing
(the shared `/work` group quota has killed jobs):

```bash
bash scripts/slurm/queue_models.sh kuma --split abstain --time 02:00:00 qwen2_5_vl_3b gemma3_12b
```

**Models split over two GPUs.** A model config with `device_map: auto` (`qwen2_5_vl_32b`,
`qwen3_vl_32b`, `qwen3_vl_30b_a3b` and `gemma3_27b`) has its layers spread over every GPU the
job can see, by `accelerate` (in the `hf` extra; rerun `setup_env.sh` after pulling this
change). With one 80 GB GPU it all lands on that GPU. Loading fails if any layer would end up on
the CPU or disk (too little GPU memory), and `runs.jsonl` records the GPUs and which layers went
where (`modules_per_device`, `hf_device_map`). `check_env.sh` asks for one GPU: for these
models' smoke runs, submit it with `--gres=gpu:2`.

**Larger models (optional).** `qwen2_5_vl_32b`, `qwen3_vl_32b`, `qwen3_vl_30b_a3b` and
`gemma3_27b` have the same grid as the other models (`full_<model>.yaml`: tf_v1 to tf_v3, blank,
text_only, fc; `abstain_<model>.yaml`) but no tf_v0 (not used in the report), so no
`tf_v0_512_<model>.yaml`.
`tests/test_configs.py` checks that every model's configs follow this grid. On Kuma each job
takes two L40S, and a user may hold four GPUs at once, so two such jobs run at a time. The smoke
run of `check_env.sh` uses only the first model given, so check each model in its own job:

```bash
sbatch -p l40s scripts/slurm/download_models.sh qwen3_vl_32b qwen2_5_vl_32b qwen3_vl_30b_a3b gemma3_27b
sbatch -p l40s --gres=gpu:2 scripts/slurm/check_env.sh qwen3_vl_32b      # one job per model
bash scripts/slurm/queue_models.sh kuma --split full qwen3_vl_32b qwen2_5_vl_32b qwen3_vl_30b_a3b gemma3_27b
bash scripts/slurm/queue_models.sh kuma --split abstain --time 03:00:00 qwen3_vl_32b qwen2_5_vl_32b qwen3_vl_30b_a3b gemma3_27b
```

Every model config states its image settings and checks them when it loads: the run stops if
the processor's settings differ from `expect_image_processor`, or if grey probe images do not
get the number of visual tokens in `expect_visual_tokens`. `runs.jsonl` records, per model,
the image settings, the probe counts, the model's own generation defaults and the effective
(greedy) generation config.

For example, on the A100 cluster: `sbatch -p gpu-A100 -A a100 -q a100_qos
--gres=gpu:A100_80GB:1 <script>` with `TORCH_CUDA_INDEX=cu128`.

**Colab:** `pip install uv`, clone, get the images, `uv sync --extra hf`, then run
`scripts/run_experiment.py` directly. A T4 has no bfloat16: use a copy of the model config with
`dtype: float16`, under a new `run_id`.
