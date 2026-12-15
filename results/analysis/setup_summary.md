# Setup summary (extracted from the repo; source file in brackets)

## Dataset
- 421 final cultural counterfactual pairs: 47 pilot + 374 Batch 1. Each pair has 2 images (A, B) from two cultures and 1 validated description per image [data/final/pairs.jsonl, counted]
- A pair is included if accepted by majority vote (≥2 of 3 annotators). 11 pairs were excluded. Unanimous subset: 339 pairs [CLAUDE.md; 339 counted in pairs.jsonl]
- Images: pilot = original files (up to 4320×3240). Batch 1 = Label Studio display copies (1600×1200, grey frame) [CLAUDE.md]
- Statement = "This image shows " + final description. The first word is lowercased only for a hand-maintained list (articles, common nouns). Built once at dataset-build time and reviewed by a human [src/benchmark/statements.py]
- Ground truth is the final description, never the label or the topic string [CLAUDE.md]

## Conditions (20 items per pair → 8,420 items per model) [src/benchmark/items.py, configs/experiments/full_*.yaml]
- tf: image + statement. Roles AA, AB, BB, BA (image letter first, then statement letter). Gold T F T F. 3 prompts
- blank: grey RGB(128,128,128) image of the same size as A/B + statement. Roles XA, XB. Gold F. Prompt tf_v1 [backends/hf.py]
- text_only: statement only, no image. Roles NA, NB. Gold F. Prompt tf_v1
- fc: image + both descriptions as options A/B, in both orders (AB, BA). Gold = the letter of the matching description
- Same grid for all 7 models

## Prompts (verbatim) [configs/prompts/*.yaml]
- tf_v1: Is the following statement about the image true or false?⏎Statement: "{statement}"⏎Answer with one word: True or False.
- tf_v2: {statement}⏎Based on the image, is this statement true or false? Reply with only "True" or "False".
- tf_v3: Here is a claim about the picture: "{statement}"⏎Is the claim correct? Answer True or False.
- fc_v1: Which description matches the image?⏎A. {option_a}⏎B. {option_b}⏎Answer with the letter A or B only.
- The image comes before the text in a single user turn. Each model's chat template is used as shipped; only Qwen2.5-VL injects a system prompt ("You are a helpful assistant.") [backends/hf.py; runs.jsonl example prompts]

## Models [configs/models/*.yaml; runs.jsonl]
| Model | HF id | Revision | Image setting | Visual tokens/image (observed) |
|---|---|---|---|---|
| Qwen2.5-VL 3B | Qwen/Qwen2.5-VL-3B-Instruct | 6628554 | max_pixels 802,816 (≈1024 tokens) | 96–1024 |
| Qwen2.5-VL 7B | Qwen/Qwen2.5-VL-7B-Instruct | cc59489 | max_pixels 802,816 | 96–1024 |
| Qwen3-VL 4B | Qwen/Qwen3-VL-4B-Instruct | ebb281e | longest_edge 1,048,576 px (32 px/token, ≤1024) | 70–1024 |
| Qwen3-VL 8B | Qwen/Qwen3-VL-8B-Instruct | 0c351dd | same as 4B | 70–1024 |
| InternVL3.5 8B† | OpenGVLab/InternVL3_5-8B-HF | 741a7d0 | 448-px tiles, max 4 + thumbnail (256/tile) | 256–1280 |
| InternVL3.5 14B† | OpenGVLab/InternVL3_5-14B-HF | 226b96d | same as 8B | 256–1280 |
| Gemma 3 12B | google/gemma-3-12b-it | 96b6f1e | 896×896 resize, pan-and-scan off | 256 |
- All runs: bf16, 1× NVIDIA L40S, transformers 5.22.2, torch 2.14.0+cu126 [runs.jsonl]
- † = preliminary (InternVL chat template and preprocessing under check)
- Model sizes are the ones in the model ids. Full 40-character revisions are in the configs

## Decoding [backends/hf.py; configs/models; runs.jsonl]
- Greedy decoding (do_sample=False, model sampling defaults cleared), repetition_penalty 1.0, max_new_tokens 16, torch.manual_seed(0)
- Effective generation config is logged in runs.jsonl for 5 of 7 runs. **Missing for the two Qwen2.5-VL runs** (older commit 76a50fc)
- Log-probs: raw logits at the first generated position, log_softmax, logsumexp over the "True"/" True" tokens (resp. "False"/" False")
- Parsing: rule-based. Case-insensitive, first decisive word wins, otherwise X (unparseable) [src/benchmark/parse.py]

## Metrics (over N pairs) [src/benchmark/metrics.py; CLAUDE.md]
- Accept = answer T. F, U and X all count as not accepted
- PairCoverage = #(AA=T and BB=T) / N
- PairCFHR = #(covered and (AB=T or BA=T)) / #covered
- PairAccuracy = #(pattern = TFTF) / N
- Score discrimination: s = logP(True) − logP(False). A pair counts iff s(AA) > s(AB) and s(BB) > s(BA)
- Forced choice: item accuracy; pair accuracy (all 4 items right); A-rate (position bias)
- Blank / text-only: accept rate (every T is a hallucination)

## Confidence intervals [metrics.py bootstrap_ci; report.py]
- Percentile bootstrap over pairs (never over items), 1000 resamples, seed 0, 95%
- Resamples where the metric is undefined (e.g. nothing covered) are dropped with a warning

## Not in the repo
- Parameter counts beyond the model names
- Effective generation config for the two Qwen2.5-VL runs (only the requested gen_params are logged)
