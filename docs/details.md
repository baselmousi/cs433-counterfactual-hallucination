# Details: data, runs, archive, provenance and file formats

Back to the [README](../README.md). Cluster setup and running models:
[running_experiments.md](running_experiments.md).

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

Once the images are unzipped (see [Data](../README.md#data)), check that every image is there
and unchanged (prints `0 missing or changed images`):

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
Batch 1 image). Do not redistribute them. The results archive holds model outputs and metrics,
no images.

## Models and runs in the report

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

Every model result in the report uses all 421 pairs; the unanimous subset appears only in
`report/tables/*_unanimous.csv`. Not used in the report: the tf_v0 cells inside the 9 smaller
`full_*` runs, the `tf_v0_512_*` runs and the two `pilot_full_*` runs (all in the archive under
`runs_not_in_report/`), and the score-based discrimination metric (`score_discrimination`) that
`make_report.py` still computes but no report table reads. The log-probs themselves are used
only in the report's Appendix C ([why the answers fail](#why-the-answers-fail-appendix-c)).

## Results archive

The raw runs are not in git. They are in one zip, with derived answers and checksums (link and
SHA-256 in the [README](../README.md#results-archive)). Drive first shows a "can't scan this
file for viruses" page for zips; confirm the download (gdown does this itself).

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

## How answers are scored (details)

- A model's answer is the first decisive word of its output (`src/benchmark/parse.py`):
  True/False (and Unsure where offered), or A/B in forced choice; anything else is X
  (unparseable) and counts as not accepted.
- **Raw outputs are never changed.** `scripts/reparse.py` re-parses every stored output with
  the current parser into `derived/<run_id>/answers.jsonl` and logs each difference in
  `derived/changes.csv` (copied to `report/tables/derived_changes.csv`); any difference no
  rule explains makes it exit 1. There are exactly 3: forced-choice answers that refuse both
  options ("Neither A nor B …", Qwen3-VL 8B on web-3215, Gemma 3 27B on web-1178 and web-1206)
  were stored as A and are now X (rule `fc_refusal_prefix`).
- **Controls** (grey image, no image): the controls table in the report's appendix gives the
  shares of True (T), Unsure (U), False (F) and unparseable (X) answers. With Unsure available,
  the correct answer is False on a grey image and Unsure without an image; the report's Table II
  reports the share of all other answers. In the binary prompt Unsure is not an option, so only
  the share of True is reported. (The code's gold label for both controls is False: the
  report's correct answer on a grey image, not without an image.)

## Further reproduction checks

These extend the README's "Reproduce the report" (same folders).

Tests and a no-model run (the mock run needs the images):

```bash
uv run pytest -q
uv run python scripts/run_experiment.py configs/experiments/smoke_mock.yaml
uv run python scripts/make_report.py results/smoke_mock
```

Optional: recompute the per-run metrics from the derived answers (overwrites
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

`scripts/make_tables.py` cross-checks each table cell against `derived/<run_id>/metrics_*.csv`
and exits 1 on any difference.

## Why the answers fail (Appendix C)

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

## Report figures

`report/figures/similarity_quartiles.tex` (Fig. 3) is written by `scripts/similarity_analysis.py`.
Fig. 1 (`report/figures/example_pair_plov_preview.png`, pair v4-52) and Fig. 2
(`report/figures/ranking.pdf`, the ranks of the models by coverage and by pair accuracy with
prompt v1) were made by hand; no script in this repository rebuilds them. The report's Table II
was also assembled outside the repository, from `report/tables/main_tf_v1.csv`,
`forced_choice.csv` and `controls.csv`.

## Provenance of the runs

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

## Record schemas

- `results.jsonl`: `run_id, cache_key, item_id, model_id, backend, gen_params, raw_output,
  parsed, logprob_true, logprob_false, latency_s, n_input_tokens, n_visual_tokens, timestamp,
  error`. `parsed` is T/F/U/X or A/B/X, null when `error` is set; `logprob_*` are the log-probs
  of True / False at the first generated position (summed over the spellings "True" / " True",
  "False" / " False"; null when not available; used in the report only in Appendix C); the token counts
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

## Cache key

Runs are resumable: rerunning a config skips every item that already has a non-error result
(matched by a cache key over model, revision, item, prompt text, image hashes and generation
parameters). The cache key does **not** include a model config's `dtype`,
`processor_kwargs` or `expect_image_processor`: when you change any of them, give the
experiment a new `run_id`.

## Text encoding

Every text file is read and written as UTF-8 with `\n` line endings. On Windows, if a test
still fails on encoding, set `PYTHONUTF8=1` (the test suite was run on macOS and Linux only).

## Exploratory white-box analysis

Josselin Dizerens explored the models' internals (white-box analysis, `src/interpretability/`) on
the branch `Testing_JD` (commit `f783a47`). It is not merged, and no number in the report depends
on it.
