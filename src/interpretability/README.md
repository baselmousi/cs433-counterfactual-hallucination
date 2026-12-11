# Step 3: white-box interpretability (Attribution Patching + activation patching)

Question: *which visual tokens, as the language model receives them, causally drive the model's
True/False decision for a cultural description, and do they match the visual evidence the
annotators validated?*

This package builds on the Step 2 benchmark (`src/benchmark/`) without modifying it: it uses the
same pairs file, the same `tf` items and prompts, the same model configs (pinned revision,
processor settings and load-time checks), the same chat template and the same True/False answer
tokens.

## 1. Models

Every experiment runs on every Qwen model of Step 2 and on Gemma 3 12B, with one config and
`--model <name>`:

| `--model` | visual tokens (1600x1200 image) | where they are read and patched |
|---|---|---|
| `gemma3_12b` | 256 (16x16, image squashed) | `model.multi_modal_projector` output |
| `qwen2_5_vl_3b`, `qwen2_5_vl_7b`, `qwen2_5_vl_32b` | 972 (27x36, aspect ratio kept) | `model.visual` output |
| `qwen3_vl_4b`, `qwen3_vl_8b`, `qwen3_vl_32b`, `qwen3_vl_30b_a3b` | 972 (27x36) | `model.visual` output, main stream + DeepStack streams together |

The contrastive mode needs both images of a pair on the same token grid: always the case for
Gemma, and for Qwen on all 374 Batch 1 pairs but only 1 of the 47 pilot pairs (the others are
flagged `not_aligned`). The single-image mode works for every pair on every model. To compare
models, use Batch 1 pairs, as `all_models_*.yaml` do, and compare groups of tokens by fraction
(`group_fracs`), not by count.

### Why Gemma 3 12B is the reference model

| criterion | Gemma 3 12B |
|---|---|
| open weights | yes (Gemma terms; gated: accept the license, `HF_TOKEN` in `.env`) |
| in the Step 2 pipeline | yes, unchanged: `configs/experiments/{pilot_full,full}_gemma3_12b.yaml`, in `queue_models.sh` |
| GPU | 24 GB bf16: one L40S (Kuma) or A100 |
| intervention point | one module: `model.model.multi_modal_projector` output, (1, 256, 3840) |
| token alignment | **native**: every image is squashed to 896x896, SigLIP gives 64x64 patches, the projector average-pools them 4x4 into a fixed 16x16 grid. Token *i* covers the same normalised region of every image, with exactly the Step 2 preprocessing |
| gradients | plain PyTorch autograd through the language model to the projector output |

InternVL3.5 is not supported: it tiles images by aspect ratio.

Alternative, only if 12B behaves too poorly to be interesting: **Gemma 3 27B**
(`gemma3_27b`, A100 80 GB), same architecture and code path; change `model:` in the config.

Caveat: Gemma squashes the image (aspect ratio not kept). That is what the model sees in Step 2
too, so it is the right frame; figures are drawn on the squashed image.

## 2. Method

**Examples.** For each pair and each description (direction):

| direction | statement | CLEAN item (gold T) | CORRUPTED item (gold F) |
|---|---|---|---|
| A | statement_A | `tf|<prompt>|<pair>|AA` (image A) | `tf|<prompt>|<pair>|BA` (image B) |
| B | statement_B | `tf|<prompt>|<pair>|BB` (image B) | `tf|<prompt>|<pair>|AB` (image A) |

Both items come from `benchmark.items.build_items`, so the text is the same; the run also checks
that the tokenised inputs (`input_ids`, image placeholders included) are identical and that the
pixel tensors have the same shape. Only the image differs. Example id:
`<pair_id>__desc<A|B>__<prompt_id>`.

**Metric.** `m = LSE(z[True ids]) - LSE(z[False ids])` on the logits `z` of the last prompt
position, with the Step 2 answer ids (`"True"`/`" True"`, `"False"`/`" False"`, single tokens,
from `benchmark.backends.hf.answer_token_ids`). This equals Step 2's
`logprob_true - logprob_false` exactly (the log-softmax normaliser cancels) and reduces to
`logit(True) - logit(False)` with one spelling per word. No sampling. Each run also recomputes
the margin through Step 2's own path (`generate` + first-step logits) and flags any difference
(`forward_vs_generate_margin_*`); when Step 2 results exist, `step2_minus_step3_m_*` compares
with the stored numbers. `delta_m = m_clean - m_corr`.

**Attribution Patching** (`atp.py`). Clean forward: capture `V_clean` (detached). Corrupted
forward: the hook replaces the projector output by a detached copy that requires grad, a leaf
`V_corr` of the graph; `m_corr.backward()` gives `g = dm_corr/dV_corr`. Model in `eval()`, all
parameters frozen, no `inference_mode`. The run fails if the gradient is missing, non-finite or
zero. Then

    A_i = sum_d g[i, d] * (V_clean[i, d] - V_corr[i, d])

the first-order estimate of the margin change when token *i* is set to its clean value. Signs
are kept. Tokens are ranked by `s * A_i`, `s = sign(delta_m)`: "top" = predicted to move the
margin towards its clean value.

**Activation patching** (`patching.py`), from the corrupted run, at the same hook: replace rows by
their clean values, keep the rest corrupted, run the model.
`patch_effect = m_patched - m_corr`, `recovery = patch_effect / delta_m` (NaN and flag
`low_separation` when `|delta_m| < min_delta`, default 1 nat). Interventions: top-5 single
tokens, 2 most negative tokens, top-k groups with size-matched random groups (5 draws per size, different
for every example), 5
random single tokens, 3 lowest-|A| tokens, and all 256 tokens (must reproduce `m_clean`; flag
`full_patch_mismatch` otherwise). About 35 forwards per analysed image, not exhaustive.

**Single-image mode** (`analysis.modes: [..., single_image]`, `run.run_single_image`). The
contrastive mode explains the *difference* between the two images. The single-image mode
explains each image's decision **on its own**, with the same statement, against a neutral
reference: a grey image of the same size (Step 2's `blank` condition, `hf.GREY`). It runs for
the matching image (statement true) and for the other image (statement false), independently.

* `m_image`, `m_grey`; **image effect** = `m_image - m_grey` (how far the image moves the answer
  compared with showing nothing informative). `m_text_only` (no image at all, Step 2's
  `text_only`) gives the language prior.
* Support score, same AtP machinery with the grey tokens as the reference:

      S_i = sum_d (dm/dV_image)[i, d] * (V_image[i, d] - V_grey[i, d])

  the first-order contribution of token *i*'s image content to `m`. **Red (S_i > 0) pushes the
  answer towards True, blue towards False.** `Σ S_i` estimates the image effect.
* Causal check (ablation): replace the top-k tokens (and random k as control) by their grey-image
  values in the real-image run; `evidence_removed_frac = (m_ablated - m_image) / (m_grey -
  m_image)`. Replacing all tokens must give `m_grey` (flag `si_<role>_full_ablation_mismatch`).
  "Top" = tokens carrying the most evidence in the direction of the image effect.

Use it to ask, for example: in a false acceptance, which regions of the wrong image push towards
True? Does the matching image's evidence fall inside its rationale boxes? The grey reference has
limits: grey is itself an input the model reacts to (see `m_grey`), and greying a token is an
out-of-distribution intervention, so the ablation effects are upper bounds on "how much the model
needs this token".

**Alignment checks.** Per example: identical `input_ids`, same pixel shapes, no padding, exactly
256 placeholders; otherwise the example is `not_aligned` and skipped (recorded, never compared).
The same check is applied between each image and its grey reference.
Per run (`localisation_probe` in `runs.jsonl`): (1) one-hot encoder patches through the projector
must land on the expected grid cell (exact); (2) a red block added to a noise image must change
the expected token most.

## 3. Workflow and commands

Run everything from the repo root on the cluster (`README.md` at the root covers setup).

### 3.1 Step 2 on Gemma 3 12B (existing pipeline, no changes)

```bash
sbatch -p <partition> scripts/slurm/download_models.sh gemma3_12b    # weights (needs HF_TOKEN)
sbatch -p <partition> scripts/slurm/check_env.sh gemma3_12b          # ends in ALL CHECKS PASSED
bash scripts/slurm/queue_models.sh kuma --split pilot gemma3_12b     # 47 pilot pairs
bash scripts/slurm/queue_models.sh kuma --split full  gemma3_12b     # all 421 pairs
# (qcri instead of kuma on the A100 cluster)
```

This runs `configs/experiments/{pilot_full,full}_gemma3_12b.yaml` and writes
`results/{pilot_full,full}_gemma3_12b_vt256/`: `results.jsonl` (one line per call: `item_id`,
`parsed`, `logprob_true`, `logprob_false`, ...), `plan.jsonl`, `runs.jsonl`, and the metric
tables from `make_report.py`. Step 3 reads `plan.jsonl` + `results.jsonl` with
`benchmark.report.load_run`.

### 3.2 Step 3 (white box)

One-off, after `setup_env.sh` (it does not install matplotlib, and a `uv sync` would undo its
torch swap):

```bash
uv pip install "matplotlib==3.11.2"
```

All models at once, one job per model (`kuma`: the models that fit an L40S; `qcri`: all eight):

```bash
# before Step 2 results exist: the same 8 hand-picked Batch 1 examples for every model
bash scripts/slurm/queue_whitebox.sh kuma configs/whitebox/all_models_manual.yaml all
# after Step 2: examples chosen from each model's own results
bash scripts/slurm/queue_whitebox.sh kuma configs/whitebox/all_models_step2.yaml all
# chosen models only
bash scripts/slurm/queue_whitebox.sh qcri configs/whitebox/all_models_manual.yaml qwen3_vl_32b qwen2_5_vl_32b
```

Every pair of the dataset (421 pairs x 2 statements = 842 examples, 24 h limit, no Step 2 results
needed), with the dataset-level summary and the run's timing:

```bash
bash scripts/slurm/queue_whitebox.sh kuma configs/whitebox/all_pairs.yaml qwen2_5_vl_7b
WB_TIME=48:00:00 bash scripts/slurm/queue_whitebox.sh kuma configs/whitebox/all_pairs.yaml gemma3_12b
```

A job that hits its time limit loses nothing: submit it again to continue, or look at what it has
so far (no GPU, no model) with
`uv run --frozen --extra hf python scripts/run_whitebox.py --summary results/whitebox/<run_id>`.

Results: `results/whitebox/{manual,step2,all_pairs}_<model>/`. Resubmitting continues a run (`--resume`).
`gemma3_12b_manual.yaml` / `gemma3_12b_step2.yaml` remain for Gemma alone (pilot pairs, which
have rationale boxes).

Without Slurm: `uv run --extra hf --extra whitebox --env-file .env python scripts/run_whitebox.py <config> [--model NAME] [--max-examples N] [--resume] [--device cuda]`.

### 3.3 Selecting examples (`selection:` in the config)

* `mode: step2` - categories from the Step 2 parsed answers of the clean and corrupted items of
  each direction (for `prompt_id`, default `tf_v1`): `correct` (T, F), `false_accept` (T, T),
  `false_reject` (F, F), `inverted` (F, T), `unparsed`. Draw `per_category` examples (seeded),
  only descriptions whose rationale annotators validated (`require_rationale_valid`), unanimous
  pairs first (`prefer_unanimous`). The Step 2 run must be of the same `model_id` (checked).
  To analyse more examples, raise `per_category` under a new `run_id` (or the same with
  `--resume`: selection is deterministic for a fixed seed, so earlier examples are kept).
* `mode: all` - every pair, both statements (`sets: [batch1]` to restrict).
* `mode: manual` - a list of `{pair_id, direction}`; the documented fallback until Step 2 has run.
  If `step2_run` exists its behaviour is attached, else the category is `unknown`.

Every candidate is listed in `selection.csv` with why it was or was not selected. Examples with
little separation are kept and flagged, not dropped.

### 3.4 CPU smoke test (no GPU)

```bash
uv sync --extra hf --extra whitebox
uv run pytest -q tests/test_whitebox_math.py                                   # synthetic, seconds
uv run python scripts/run_whitebox.py configs/whitebox/smoke_smolvlm_cpu.yaml  # ~15 min, real model
```

It uses SmolVLM-256M (CPU, fp32, image splitting off: 64 tokens on an 8x8 grid) to validate the
mechanics only. **Its numbers are not results.**

### 3.5 Redrawing figures (no model)

Every figure can be redrawn from a finished run's saved CSV/JSON files, e.g. after copying the run
back from the cluster or after changing `viz.py`:

```bash
uv run --extra hf --extra whitebox python scripts/run_whitebox.py --figures-only results/whitebox/<run_id>
```

## 4. Outputs: `results/whitebox/<run_id>/`

Like Step 2's `results/<run_id>/` (gitignored). An existing directory is never overwritten
(`--resume` continues it, skipping examples with `done.json`; aggregate files are rebuilt).

| file | content |
|---|---|
| `runs.jsonl` | one line per invocation: resolved config, model config and overrides, device/dtype, image-processor settings, answer token ids, adapter (module, grid), localisation probe, library versions, git commit, counts, status |
| `whitebox.log` | log of all invocations, warnings included |
| `selection.csv` | every candidate example: provenance, Step 2 answers/margins (tf, blank, text_only), category, `selected`, `reason` |
| `examples.csv` | one row per selected example: pair/image/description ids, item ids, image sha256, statement, chat prompt, `m_text_only`; contrastive: `m_clean`, `m_corr`, `delta_m`, `atp_sum`, `full_patch_m`, `atp_vs_full_patch_error`, `n50_frac`; single image, per role `matching`/`other`: `si_<role>_m_image`, `_m_grey`, `_image_effect`, `_support_sum`, `_full_ablation_m`, `_n50_frac`, `_evidence_in_own_boxes_frac`; generate-path margins, Step 2 differences, `flags`, `status` |
| `token_attributions.csv` | contrastive, example x token: `token`, `row`, `col`, `atp_score` (A_i, nats), `rank` (towards clean), `abs_rank`, `diff_norm` = ‖V_clean−V_corr‖, `grad_norm`, `rationale_coverage` |
| `patching.csv` | contrastive, example x intervention: `kind`, `tokens`, `n_tokens`, `predicted_effect` (Σ A_i), `m_patched`, `patch_effect`, `recovery`, `predicted_recovery` |
| `single_image_tokens.csv` | single image, example x role x token: `support_score` (S_i, nats), `rank`, `abs_rank`, `diff_norm` = ‖V_image−V_grey‖, `grad_norm`, `own_box_coverage` |
| `single_image_patching.csv` | single image, example x role x intervention (tokens greyed out): `predicted_effect`, `m_ablated`, `patch_effect`, `evidence_removed_frac`, `predicted_evidence_removed_frac` |
| `summary.csv` | **dataset-level metrics**: one row per group (`all`, dataset part, behavioural category) and metric, with `value` (mean or median, see `stat`), 95% interval (`ci_low`, `ci_high`: bootstrap over pairs) and `n_examples` |
| `timing.json` | `seconds_per_example_mean`, `total_hours`, `seconds_per_forward_pass`, `peak_gpu_gb`, `load_seconds` |
| `figures/` | aggregate figures (below) |
| `examples/<id>/` | the same CSVs for one example, `summary.json`, `activations.npz` (with `save_activations`: clean/corrupted/grey tokens fp16, gradients fp32, scores), the per-example figures, `done.json` |

Flags: `low_separation`, `corrupted_favoured` (delta_m < 0), `full_patch_mismatch`,
`forward_vs_generate_margin_*`, `*_image_sha256_mismatch`, `not_aligned`,
`si_<role>_small_image_effect` (|m_image − m_grey| < min_delta), `si_<role>_full_ablation_mismatch`,
`si_<role>_not_aligned`.

### Figures

Shared conventions: margins in nats of `m = log-odds(True vs False)` (m > 0: answers True); token
maps always use red = pushes towards True, blue = towards False, symmetric scale in nats, shared
by the maps of a figure; black outlined cells = 5 top-ranked tokens; dashed boxes = annotated
rationale boxes (`rationale_boxes_*` in `pairs.jsonl`, 0–1000 coordinates of the original image,
scaled onto the squashed image; pilot images only).

| figure | what it shows |
|---|---|
| `examples/<id>/contrastive_map.png` | both images with their rationale boxes; AtP scores on each; margin for no / grey / matching / other image; margin after patching top-k vs random k tokens |
| `examples/<id>/contrastive_validation.png` | predicted vs measured effect of each intervention; strongest tokens; concentration of the scores (dashed: uniform) |
| `examples/<id>/single_image_map.png` | per image: rationale boxes, support scores; margins; margin after greying out top-k vs random k tokens |
| `examples/<id>/single_image_validation.png` | the same validation panels, one row per image |
| `figures/summary.png` | **the whole dataset on one page**: answers on the two images; margin by image shown; margin gap; patching and greying-out curves, top-scoring vs random tokens; reliability of the heatmaps (predicted vs measured, per example) |
| `figures/baseline_margins.png` | m_clean vs m_corr by Step 2 category; margin ladder per example (no image, grey, matching, other) |
| `figures/atp_vs_patching.png` | all contrastive interventions, predicted vs measured; recovery [%] by intervention type |
| `figures/recovery_vs_k.png` | does the ranking beat chance? recovery (contrastive) and image effect removed (single image) vs k, top vs random, per example and median |
| `figures/evidence_concentration.png` | % of tokens holding 50% of the score, by Step 2 category (localised vs diffuse evidence) |
| `figures/rationale_box_mass.png` | share of the positive score inside the rationale boxes vs the boxes' area (chance), per example |

Runs of more than 100 examples keep the token tables per example only. The behavioural category
comes from Step 2 when its run exists, else from the white-box margins (`margin_category`).

Reading order: `summary.png`, `baseline_margins.png` (is there a margin to explain, and does the image matter
beyond the text prior?), then `recovery_vs_k.png` (does the ranking beat random tokens?), then
the per-example maps for the cases of interest.

**Rationale-box statistics** (`pos_attr_in_rationale_frac` vs `rationale_area_frac`, and
`si_<role>_evidence_in_own_boxes_frac` vs `si_<role>_own_box_area_frac`): share of the positive
(towards-clean, resp. in-the-direction-of-the-image-effect) score in cells covered by that image's
rationale boxes, against the area those boxes cover (chance). Pilot images only. Descriptive.

## 5. What was tested and what was not

| component | tested with | status |
|---|---|---|
| margin = Step 2 log-prob difference; AtP formula; exactness on a linear model; gradient equals autograd w.r.t. the visual leaf; parameters stay frozen; patch hook changes only chosen rows; one connector call per forward; ranking/intervention plan; recovery NaN handling; alignment check; cell geometry; rationale coverage; Step 2 categorisation and selection from fake run files (incl. blank / text_only margins); single-image scores = gradient × (image − grey) and full ablation reaching m(grey); grey / text-only items keep the text; localisation measure; rank-based Spearman; every figure renders on synthetic results with no overlapping or cut-off text | synthetic (`tests/test_whitebox_math.py`, 30 tests) | pass |
| loading through the Step 2 model config + processor checks; encoding through `hf.build_inputs` + chat template; identical text/`input_ids` for clean and corrupted; connector hook capture/grad/patch; gradient reaching the visual tokens; AtP scores; 22 patching interventions; full patch reproduces `m_clean` exactly; forward margin equals the Step 2 generate-path margin (to 1e-6); localisation probe (exact connector mapping + end-to-end); single-image mode on both images (grey reference aligned, gradients, 22 ablations each, greying all tokens reproduces m(grey) exactly); text-only margin; CSV/npz/JSON outputs; all figures; `--figures-only`; overwrite refusal; `--resume` | **real model on CPU**: SmolVLM-256M, fp32, 3 examples (v4-30 A/B, v4-69 A) | pass |
| every architecture (Gemma 3, Qwen2.5-VL, Qwen3-VL, Qwen3-VL-MoE): hook, gradient = finite differences, full patch = clean run, DeepStack patched together, image order of Qwen tokens, checkpointing changes no number, whole examples with figures, different image shapes refused | the **real transformers code with tiny random weights** (`tests/test_whitebox_models.py`, 30 tests, including a whole all-pairs run that is interrupted and resumed) | pass |
| the released Gemma and Qwen weights and processors, bf16 gradients, GPU memory and time (32B models on one A100 in particular), `step2` selection on real Step 2 files, the slurm scripts | - | **untested: validate on the cluster** (start with `all_models_manual.yaml --model <name> --max-examples 1`) |

Things to check in the first GPU run: `runs.jsonl` → `localisation_probe.passed`;
`examples.csv` → no `full_patch_mismatch` / `forward_vs_generate_margin_*` flags. In bf16 the
gradient is computed in bf16 at the visual leaf; if AtP and patching disagree badly, rerun a few
examples in fp32 on an A100 80 GB (`model_overrides: {dtype: float32}`, new `run_id`; ~49 GB). With both modes an example costs
about 3 backward and ~110 forward passes (~3x the contrastive mode alone); set
`modes: [contrastive]` to save time.

## 6. Limitations (read before interpreting)

* **AtP is a first-order estimate.** It can be badly wrong for individual tokens (in the CPU
  smoke run one top-ranked token was predicted +0.87 and actually moved the margin by -2.06).
  Only the patching numbers are causal statements, and only about this model, this hook point and
  these inputs.
* **Entangled tokens.** SigLIP attends globally, so a token carries information from the whole
  image; its grid cell is where it is *anchored*, not all that it encodes. Group patching is
  not additive over single tokens.
* **Paired images differ in many ways** (background, lighting, viewpoint, quality, Batch 1 grey
  frames, watermarks). A high-attribution token may reflect such a difference, not cultural
  evidence. The rationale-box overlap is a descriptive check, not proof.
* **Squashing**: 896x896 without aspect ratio; cells are rectangles of the original image.
* **Gemma image tokens attend to each other bidirectionally** in the LM; patching the projector
  output changes them before that mixing, which is the intended "input to the LM" intervention.
* **Small N**: a handful of pairs per category. Compare top groups with size-matched random
  groups and report spread over examples, not single maps. High attribution does not show that
  the model "understands" a culture.
* **Grey reference** (single-image mode): grey is not "no information": the model reacts to it
  (`m_grey` can be far from `m_text_only`), and a grey token inside a real image is an unnatural
  input. The support map answers "what does this image add compared with a grey image", nothing
  more. In the CPU smoke run the first-order estimate was sometimes poor here too (Σ S_i = −1.99
  vs a measured image effect of +0.09 for one image), so always read the ablation curves.
* AtP and patching here are about the visual-token input only, not attention heads, MLPs or
  text positions.

## Code

`adapters.py` (hook point, grid, alignment and mapping checks, `VisualHook`), `model.py`
(loading and forwards through the Step 2 helpers), `metric.py`, `atp.py`, `patching.py`,
`selection.py`, `viz.py`, `run.py`; entry point `scripts/run_whitebox.py`; configs in
`configs/whitebox/`; slurm `scripts/slurm/run_whitebox.sh`. To add a model, add an adapter in
`adapters.py` after checking how its visual tokens are aligned across images.
