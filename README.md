# cs433-counterfactual-hallucination
CS-433 Project 2 at EPFL, in collaboration with QCRI: a behavioural benchmark of counterfactual
hallucination in vision-language models, using cultural counterfactual image pairs.

Each of the 421 pairs has two images of the same kind of thing from two cultures and one
validated description per image. A model is asked whether each description fits each image;
it should accept the matching description and reject the swapped one. The report evaluates
13 open-weight models (Qwen2.5-VL, Qwen3-VL, InternVL3.5 and Gemma 3, 2B to 32B) from their
answers only (no access to internals, no API models).

## Setup

The project uses [uv](https://docs.astral.sh/uv/) (Python 3.11). From the repo root:

```bash
uv sync
uv run pytest -q
```

Every text file is read and written as UTF-8 with `\n` line endings. On Windows, if a test
still fails on encoding, set `PYTHONUTF8=1` (the test suite was run on macOS and Linux only).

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

The images were provided by the host lab (QCRI) and are used as received; they remain the
property of their owners (`source_url_A` / `source_url_B` in `pairs.jsonl` give the origin of each
Batch 1 image). Do not redistribute them. The image zip is shared for reproducing this project
only; the results archive holds model outputs and metrics, no images.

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

## The report: runs, archive and how to reproduce it

### Models and runs

The report uses 13 models, each with two runs (listed in `configs/report_runs.yaml`,
the source of truth for every script below):

| model | `full_*` run (tf_v1–v3, blank, text_only, fc) | `abstain_*` run (tf_v1_abstain) |
|---|---|---|
| Qwen2.5-VL 3B | `full_qwen2_5_vl_3b_px1024` | `abstain_qwen2_5_vl_3b_px1024` |
| Qwen2.5-VL 7B | `full_qwen2_5_vl_7b_px1024` | `abstain_qwen2_5_vl_7b_px1024` |
| Qwen2.5-VL 32B | `full_qwen2_5_vl_32b_vt1024` | `abstain_qwen2_5_vl_32b_vt1024` |
| Qwen3-VL 2B | `full_qwen3_vl_2b_vt1024` | `abstain_qwen3_vl_2b_vt1024` |
| Qwen3-VL 4B | `full_qwen3_vl_4b_vt1024` | `abstain_qwen3_vl_4b_vt1024` |
| Qwen3-VL 8B | `full_qwen3_vl_8b_vt1024` | `abstain_qwen3_vl_8b_vt1024` |
| Qwen3-VL 32B | `full_qwen3_vl_32b_vt1024` | `abstain_qwen3_vl_32b_vt1024` |
| Qwen3-VL 30B-A3B | `full_qwen3_vl_30b_a3b_vt1024` | `abstain_qwen3_vl_30b_a3b_vt1024` |
| InternVL3.5 8B | `full_internvl3_5_8b_vt1280` | `abstain_internvl3_5_8b_vt1280` |
| InternVL3.5 14B | `full_internvl3_5_14b_vt1280` | `abstain_internvl3_5_14b_vt1280` |
| Gemma 3 4B | `full_gemma3_4b_vt256` | `abstain_gemma3_4b_vt256` |
| Gemma 3 12B | `full_gemma3_12b_vt256` | `abstain_gemma3_12b_vt256` |
| Gemma 3 27B | `full_gemma3_27b_vt256` | `abstain_gemma3_27b_vt256` |

Every reported number uses all 421 pairs; the unanimous subset appears only in
`report/tables/*_unanimous.csv`. Not used in the report: the tf_v0 cells inside the 9 smaller
`full_*` runs, the `tf_v0_512_*` runs and the two `pilot_full_*` runs (all in the archive under
`runs_not_in_report/`), and score-based discrimination (log-prob) metrics, which `make_report.py`
still computes but no report table reads.

### Results archive

The raw runs are not in git. They are in one zip, with derived answers and checksums:

**[cs433_results_submission-v1.zip](https://drive.google.com/file/d/1VFqNIg2sE2t1v3ynKLHifP3LVVkp9ooY/view?usp=sharing)**
(~34 MB; sha256 `65df8a418ccdfc9aeb3470dc808651ee9b431e59a7db94e343db5d22473fb0c2`)

```bash
uvx gdown "https://drive.google.com/uc?id=1VFqNIg2sE2t1v3ynKLHifP3LVVkp9ooY" -O cs433_results_submission-v1.zip
shasum -a 256 cs433_results_submission-v1.zip    # Linux: sha256sum
```

Drive first shows a "can't scan this file for viruses" page for zips; confirm the download
(gdown does this itself).

It unzips to `cs433_results_final/`:

| path | content |
|---|---|
| `runs/<run_id>/` | the 26 report runs as produced on the cluster: `plan.jsonl`, `results.jsonl`, `runs.jsonl`, and the `metrics_*.csv` written then (never modified) |
| `runs_not_in_report/` | the `tf_v0_512_*` and `pilot_full_*` runs (see `NOT_USED_IN_REPORT.txt`) |
| `derived/<run_id>/answers.jsonl` | the answers used by the report (`scripts/reparse.py`) |
| `derived/<run_id>/metrics_{all,unanimous}.csv` | per-run metrics from the derived answers (`make_report.py --derived`) |
| `derived/changes.csv` | every answer that differs from the stored `parsed` |
| `pre_SHA256SUMS` | sha256 of every raw `plan/results/runs.jsonl`, taken before any script ran |
| `SHA256SUMS` | sha256 of every file in the archive (except itself) |
| `CHECK_LARGE_MODELS_2026-12-14.md` | the completeness check of the four largest models' runs |

### How answers are scored

- A model's answer is the first decisive word of its output (`src/benchmark/parse.py`):
  True/False (and Unsure where offered), or A/B in forced choice; anything else is X
  (unparseable) and counts as not accepted.
- **Raw outputs are never changed.** `scripts/reparse.py` re-parses every stored output with
  the current parser into `derived/<run_id>/answers.jsonl` and logs each difference in
  `derived/changes.csv` (copied to `report/tables/derived_changes.csv`); any difference no
  rule explains makes it exit 1. There are exactly 3: forced-choice answers that refuse both
  options ("Neither A nor B …", Qwen3-VL 8B on web-3215, Gemma 3 27B on web-1178 and web-1206)
  were stored as A and are now X (rule `fc_refusal_prefix`).
- **Controls** (grey image, no image): the tables report shares of True (T), Unsure (U), False (F)
  and unparseable (X) answers, never an accuracy. With Unsure available, the desired answer is
  Unsure and True is the hallucination; in the binary prompt Unsure is not an option, so only the
  share of True is reported. (The code's gold label for controls is False; the tables do not use it.)

### Reproduce the report

No GPU is needed: everything below starts from the archived model outputs. In an empty folder
(Linux: `sha256sum -c` instead of `shasum -a 256 -c`):

```bash
git clone --branch submission-v1 https://github.com/baselmousi/cs433-counterfactual-hallucination.git repro && cd repro
uv sync --frozen --extra report                       # uv.lock unchanged afterwards
```

1. Get the images (section above) and check them: `0 missing or changed images`.
2. Get the results archive (link above) and unzip it next to the repo:

   ```bash
   unzip cs433_results_submission-v1.zip -d ..
   (cd ../cs433_results_final && shasum -a 256 -c SHA256SUMS | grep -vc ': OK$')   # prints 0
   ```

3. Tests and a no-model run:

   ```bash
   uv run pytest -q
   uv run python scripts/run_experiment.py configs/experiments/smoke_mock.yaml
   uv run python scripts/make_report.py results/smoke_mock
   ```

4. Re-parse the raw outputs into a separate folder and compare with the archive:

   ```bash
   uv run python scripts/reparse.py --results-root ../cs433_results_final --out ../reparse_check --report-tables ../reparse_check/tables
   diff ../reparse_check/derived/changes.csv ../cs433_results_final/derived/changes.csv
   diff -r -x '*.csv' ../reparse_check/derived ../cs433_results_final/derived
   ```

5. Optional: recompute the per-run metrics from the derived answers (overwrites
   `derived/<run_id>/metrics_*.csv` in the unzipped copy), then check
   that they differ from the metrics stored with the runs only in the relabelled cells:

   ```bash
   for run in $(grep -oE '(full|abstain)_[a-z0-9_]+' configs/report_runs.yaml); do
     for subset in all unanimous; do
       uv run python scripts/make_report.py ../cs433_results_final/runs/$run --subset $subset --derived ../cs433_results_final > /dev/null
     done
   done
   uv run python scripts/check_derived_metrics.py --results-root ../cs433_results_final
   ```

6. Every table (`report/tables/*.tex`, `*.csv`, `*_unanimous.csv`); each cell is cross-checked
   against `derived/<run_id>/metrics_*.csv` and the script exits 1 on any difference:

   ```bash
   uv run python scripts/make_tables.py --results-root ../cs433_results_final --out ../tables_check
   diff -r ../tables_check/tables report/tables                                      # empty
   ```

7. The figures (`formats.pdf` from the tables, `example_pair.pdf` from `pairs.jsonl` and the
   images). They are byte-identical on the machine that made the committed ones; elsewhere fonts
   may differ, but their input CSVs are identical (step 6):

   ```bash
   uv run --extra report python scripts/make_figures.py --tables report/tables --out ../figs_check
   ```

8. Appendix C, why the answers fail (section below): its two tables and its figure (pgfplots
   code with the values written in). The 10,000 permutations of `difficulty_tests.py` take a few
   minutes:

   ```bash
   for s in decomposition_analysis difficulty_tests similarity_analysis; do
     uv run python scripts/$s.py --results-root ../cs433_results_final --out ../why_check
   done
   for f in tables/why_answers_fail.tex tables/pair_difficulty.tex figures/similarity_quartiles.tex; do
     diff ../why_check/$f report/$f                                                 # empty
   done
   ```

`data/raw/` (the annotation exports) is not distributed: `pairs.jsonl` is the released dataset,
and only `scripts/build_dataset.py` / `build_pilot_pairs.py` need the raw files.

### Why the answers fail (Appendix C)

The Discussion explains the wrong acceptances with the `full_*` run of each model (prompt
tf_v1, forced choice fc_v1), averaged over the 13 models, with 95% intervals from a bootstrap
over pairs. The scripts read the answers of `derived/<run_id>/answers.jsonl`, like the tables,
and the model's confidence s = log P(True) − log P(False) at the first answer token from the
log-probs in `runs/<run_id>/results.jsonl`: Appendix C is the only part of the report that uses
log-probs. Shared code: `src/benchmark/difficulty.py`.

| script | computes | writes |
|---|---|---|
| `decomposition_analysis.py` | how often the photo moves s the right way; pairs with four right answers, with the answers, with one threshold on s per model (5-fold cross-validation over pairs) and with one threshold per pair (an upper bound); forced choice right on a photo after its swapped statement was accepted or rejected (the CSV also has the no-image and grey-image scores, answer changes across tf_v1–v3, and unanimous vs split-vote pairs) | `report/tables/why_answers_fail*` |
| `difficulty_tests.py` | Spearman correlations between how hard a pair is (DINOv2 similarity of its two photos; number of rationales; a text, script or logo cue; smallest box) and the swapped statements accepted on photos the model identifies in forced choice, or not; bootstrap intervals and permutation p-values that move the two photos of a pair together; Bonferroni correction for the table's 8 tests | `report/tables/pair_difficulty.*` |
| `similarity_analysis.py` | the same acceptances by quartile of DINOv2 similarity | `report/tables/similarity_quartiles.csv`, `report/figures/similarity_quartiles.tex` |
| `pair_similarity.py` | the similarity itself: `facebook/dinov2-base` at a pinned revision, cosine of the CLS embeddings, after removing the grey frame of the Batch 1 display copies; needs the images and `--extra hf` | `data/final/pair_similarity.{csv,json}` (in git) |
| `rationale_analysis.py` | exploratory, not in the report: the same outcomes by number of cues, text cue and cue size, per model family | `results/rationales/` |

```bash
uv run --extra hf python scripts/pair_similarity.py    # only to recompute data/final/pair_similarity.csv
```

Limits: the rationales were written by a language model that knew the labels and checked by our
annotators, so they show what makes a photo identifiable, not what the evaluated models look at.
DINOv2 is not the image encoder of the evaluated models, and it compares whole photos, not the
decisive cue.

### Provenance of the runs

- **Where:** EPFL SCITAS Kuma, NVIDIA L40S (one per job; two for the 27B–32B models), Python
  3.11.18, torch 2.14.0+cu126 and torchvision 0.29.0+cu126 (installed by `setup_env.sh` with
  `TORCH_CUDA_INDEX=cu126`, which also brought numpy 2.4.6), transformers 5.22.2, as recorded in
  every `runs.jsonl` (`versions`). bf16, greedy decoding, 16 new tokens.
- **Code version:** the runs record commit `76a50fc` (the first Qwen2.5-VL 3B/7B invocations) or
  `c006722`, both with `dirty: true` and no diff: the cluster got the working tree by `rsync`.
  What was run is pinned by the outputs themselves: `plan.jsonl` recomputed from the committed
  code and configs gives the same cache keys for every run (they cover model revision, rendered
  prompt, image hashes and generation parameters), and re-parsing every stored output gives the
  stored answer except the 3 logged relabels.
- **Qwen3-VL 2B** hit a disk quota on its first job: `runs.jsonl` counts 3,227 new calls but
  3,226 were kept; the resumed job ran the rest. The final file is complete (10,104 items, no
  duplicates, no errors).
- **Qwen2.5-VL 3B/7B:** the first invocation of each `full_*` run predates the recording of
  the effective generation config in `runs.jsonl`; the code then was already greedy.

## Running experiments

An experiment config (`configs/experiments/*.yaml`) names the dataset, the model configs
(`configs/models/*.yaml`) and the conditions with their prompts (`configs/prompts/*.yaml`).
Everything a run produces goes to `results/<run_id>/` (not in git):

| file | content |
|---|---|
| `results.jsonl` | one line per model call, append-only: raw output, parsed answer, log-probs, latency, prompt and visual token counts |
| `plan.jsonl` | the item grid of the latest invocation (with gold answers and the unanimous flag) |
| `runs.jsonl` | one line per invocation: resolved config, library versions, git commit, GPU, image processor settings in effect, the chat-templated prompt of one item per condition |
| `metrics_all.csv`, `metrics_unanimous.csv` | written by `make_report.py` |

Record schemas:

- `results.jsonl`: `run_id, cache_key, item_id, model_id, backend, gen_params, raw_output,
  parsed, logprob_true, logprob_false, latency_s, n_input_tokens, n_visual_tokens, timestamp,
  error`. `parsed` is T/F/U/X or A/B/X, null when `error` is set; `logprob_*` are the log-probs
  of True / False at the first generated position (summed over the spellings "True" / " True",
  "False" / " False"; null when not available; not used in the report); the token counts
  are null for backends that do not report them (mock). A retried item gets a new line; the
  first non-error line of a `cache_key` is the one used.
- `plan.jsonl`: `model_id, cache_key, item_id, condition, prompt_id, pair_id, role, order,
  gold, in_unanimous_set`. `item_id = condition|prompt_id|pair_id|role` (`|order=AB` or `BA`
  in forced choice). Roles: tf `AA, AB, BB, BA` (image letter, then statement letter; gold
  T F T F); blank `XA, XB` and text_only `NA, NB` (gold F); fc `A, B` (the image) × order.
- `runs.jsonl`: `run_id, status, started_at, finished_at, config` (resolved), `versions`
  (python, package, numpy, pandas, pyyaml, and per model the backend's torch, torchvision,
  transformers, GPU, image processor settings, generation config, chat-templated prompt of the
  first item per condition), `git` (commit, dirty), `counts` (items, cached, new, errors).
- `metrics_<subset>.csv`: `model_id, condition, prompt_id, subset, status, metric, value,
  ci_low, ci_high` (95% percentile bootstrap over pairs, 1000 resamples, seed 0).
- Derived (`scripts/reparse.py`): `answers.jsonl` has `cache_key, item_id, model_id, parsed,
  error` in plan order; `changes.csv` has `run, item_id, condition, old, new, rule`.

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

## Running on a Slurm cluster (what we used)

The scripts in `scripts/slurm/` are what produced every run in the report (on EPFL SCITAS Kuma,
L40S GPUs; the first pilot runs used a QCRI A100 cluster). They work on any Slurm cluster: they set only `--gres=gpu:1`, CPUs, memory and time, and you pass the cluster's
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
   PyTorch index's build (with `cu128` on the A100 cluster that was torch 2.11.0 / torchvision
   0.26.0; the report runs on Kuma used `cu126`: torch 2.14.0+cu126, torchvision 0.29.0+cu126). Every job script sets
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
5. Copy `results/<run_id>/` back with `rsync` (never through git).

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
run. `make_report.py` gives `reject_rate` (share of False) beside the accept, U and X rates
of the controls, and a tf `score_discrimination` that uses logP(True) − logP(False) only and
ignores Unsure; the report tables use neither (they show T / U / F / X shares). The parser does not strip an echo of "true, false, or unsure" (it would read as True),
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

**Larger models (in the report).** `qwen2_5_vl_32b`, `qwen3_vl_32b`, `qwen3_vl_30b_a3b` and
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
