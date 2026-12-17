# Counterfactual hallucination on validated image pairs

EPFL CS-433 Project 2, hosted by the Qatar Computing Research Institute (QCRI).

We test whether vision-language models (VLMs) reject the description of a *similar* item. Each of
the 421 pairs has two photos of the same kind of thing from two cultures or regions, and one
validated description per photo. A model is asked whether each description fits each photo: it
should accept the matching description and reject the swapped one. We evaluate 13 open-weight
models (Qwen2.5-VL, Qwen3-VL, InternVL3.5, Gemma 3; 2B to 32B) from their answers only.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) (Python 3.11).

```bash
uv sync --frozen
uv run pytest -q
```

## What is where

| path | content |
|---|---|
| `data/final/pairs.jsonl` | the benchmark: 421 pairs (descriptions, labels, rationales, SHA-256 of every photo) |
| `src/benchmark/` | dataset, prompts, model backends, answer parsing, metrics, tables |
| `scripts/` | run experiments, compute metrics, rebuild the report's tables and figures |
| `configs/` | models (pinned revisions), prompts, experiments; `report_runs.yaml` lists the 26 runs in the report |
| `report/tables/`, `report/figures/` | every table and figure of the report, as generated |
| `tests/` | unit tests |
| `docs/` | running models on a GPU cluster, run provenance, file formats |

## Data

**The photos are not public.** The host lab provided them on the condition that they are shared
only with the course's grading TAs, for grading. To get them, email Dr. Nadir Durrani (QCRI,
ndurrani@hbku.edu.qa) from an EPFL address and confirm in writing that the images will be used
only to grade this project, not passed on, and deleted afterwards. The host lab then shares
`cs433_cf_images.zip` (842 images) with that address. Unzip it at the repo root (it contains
`data/images/`). `pairs.jsonl` holds the SHA-256 of every photo, so a copy can be checked.

**You do not need the photos to reproduce the report's numbers.** Every table is rebuilt from the
public results archive below. The photos are needed only to rerun the models, for the mock smoke
run and for Fig. 1.

The raw annotation files (`data/raw/`) are not distributed; `pairs.jsonl` is the released dataset.

## Results archive

All model outputs of the 26 report runs, the parsed answers and per-run metrics (~34 MB, no images):

**[cs433_results_submission-final.zip](https://drive.google.com/file/d/1mafzI6zVlfR7i3UOg-xGw9zgrCq0kezA/view?usp=sharing)**,
SHA-256 `9a3c562df21862c0af6a2e4c124d9a4332b0ccb8b7315e967624efb430b93674`

```bash
uvx gdown "https://drive.google.com/uc?id=1mafzI6zVlfR7i3UOg-xGw9zgrCq0kezA" -O cs433_results_submission-final.zip
shasum -a 256 cs433_results_submission-final.zip          # Linux: sha256sum
```

## Reproduce the report (no GPU, no photos)

In an empty folder:

```bash
git clone --branch submission-v1 https://github.com/baselmousi/cs433-counterfactual-hallucination.git repo && cd repo
uv sync --frozen --extra report
# put the results archive here, then:
unzip ../cs433_results_submission-final.zip -d ..
(cd ../cs433_results_final && shasum -a 256 -c SHA256SUMS | grep -vc ': OK$')   # prints 0
```

1. **Re-parse the raw outputs** and compare with the archive (both diffs print nothing):

   ```bash
   uv run python scripts/reparse.py --results-root ../cs433_results_final --out ../reparse_check --report-tables ../reparse_check/tables
   diff ../reparse_check/derived/changes.csv ../cs433_results_final/derived/changes.csv
   diff -r -x '*.csv' ../reparse_check/derived ../cs433_results_final/derived
   ```

2. **Rebuild the main tables** (Tables II–VI); every rebuilt file is identical to the committed one
   (prints nothing):

   ```bash
   uv run python scripts/make_tables.py --results-root ../cs433_results_final --out ../tables_check
   for f in ../tables_check/tables/*; do cmp "$f" "report/tables/$(basename "$f")"; done
   ```

3. **Rebuild Appendix C** (Tables VII–VIII, Fig. 3; the permutation tests take a few minutes):

   ```bash
   for s in decomposition_analysis difficulty_tests similarity_analysis; do
     uv run python scripts/$s.py --results-root ../cs433_results_final --out ../why_check
   done
   for f in tables/why_answers_fail.tex tables/pair_difficulty.tex figures/similarity_quartiles.tex; do
     diff ../why_check/$f report/$f
   done
   ```

## How answers are scored

- A model's answer is the first decisive word of its output (`src/benchmark/parse.py`): True,
  False (and Unsure where offered), or A/B in forced choice; anything else is unparseable and
  counts as not accepted.
- Raw outputs are never modified. `scripts/reparse.py` re-parses them with the current parser and
  logs every difference in `report/tables/derived_changes.csv`: three forced-choice answers that
  refuse both options ("Neither A nor B …") are scored as unparseable.
- Controls: with Unsure available, the correct answer is False on a grey image and Unsure without
  an image; the report's Table II gives the share of all other answers.
- Metrics (`src/benchmark/metrics.py`): coverage, pair-level CFHR and pair accuracy, with 95%
  percentile bootstrap intervals over pairs (1000 resamples, seed 0). Definitions in the report,
  Section III.

## Rerunning the models

Every run in the report used Hugging Face `transformers` on NVIDIA L40S GPUs (EPFL SCITAS Kuma),
bfloat16, greedy decoding, 16 new tokens, at the revisions pinned in `configs/models/`. One run:

```bash
uv sync --extra hf
uv run python scripts/run_experiment.py configs/experiments/smoke_mock.yaml   # no model, needs the photos
uv run python scripts/run_experiment.py configs/experiments/full_qwen2_5_vl_3b.yaml
uv run python scripts/make_report.py results/<run_id>
```

Runs are resumable. Cluster setup, the job scripts, large models on two GPUs and per-model image
settings: [`docs/running_experiments.md`](docs/running_experiments.md). Software versions, run
history and output file formats: [`docs/details.md`](docs/details.md).

## License

Code: MIT. The photos remain the property of their owners and are not covered by this license.
