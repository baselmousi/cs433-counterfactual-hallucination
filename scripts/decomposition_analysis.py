"""Why do the yes/no answers fail? Steps 3-5 of the analysis, with bootstrap intervals.

For the full_* run of every report model (configs/report_runs.yaml), read from the results
archive (benchmark.difficulty.load_items; prompt tf_v1 unless stated), with the confidence
s = log P(True) - log P(False) at the first answer token:

Step 3, the bar for saying True
  accept_right    own statements answered True (AA, BB)
  accept_wrong    counterfactual statements answered True (AB, BA)
  image_moves     statements scored higher on their own photo than on the other one
                  (s(AA) > s(BA), s(BB) > s(AB)): the photo pushes the right way
  pair_answers    all four answers right (TFTF)
  pair_cut_cv     all four right with ONE cut-off on s per model, chosen by 5-fold
                  cross-validation over pairs
  pair_cut_pair   all four right with a cut-off chosen per pair, an upper bound:
                  min(s(AA), s(BB)) > max(s(AB), s(BA))
  rank_pair       each photo's own statement scored above the other one (score discrimination)
Step 4, what does not explain it
  rho_text        Spearman correlation between a statement's score with no image and its score
                  on the wrong photo; rho_grey the same with a grey image
  flips_low/mid/high  items (pair x role) whose answer differs across tf_v1, tf_v2 and tf_v3,
                  by tercile of the model's confidence |s| under tf_v1
  annotator_split.csv  unanimous vs split-vote pairs, pooled over models
Step 5, two kinds of wrong acceptance
  fc_after_accept / fc_after_reject  forced choice right on a photo (both option orders) when
                  its counterfactual statement was accepted / rejected; fc_after_accept is
                  also the share of wrong acceptances where the model "sees the difference"

Intervals: percentile bootstrap over pairs, 1000 resamples shared by all models; pooled values
average the models, each weighing the same. Writes, in <out>/tables: why_answers_fail.csv (per
model), why_answers_fail_pooled.csv, why_answers_fail_annotator_split.csv and
why_answers_fail.tex (Table tab:why of the report's Appendix C).

    uv run python scripts/decomposition_analysis.py --results-root ../cs433_results_final
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import difficulty
from benchmark.tables import load_models

ROOT = Path(__file__).resolve().parents[1]
ROLES = ("AA", "AB", "BB", "BA")
TF_PROMPTS = ("tf_v1", "tf_v2", "tf_v3")
METRICS = ["accept_right", "accept_wrong", "image_moves", "pair_answers", "pair_cut_cv",
           "pair_cut_pair", "rank_pair", "rho_text", "rho_grey", "flips_low", "flips_mid",
           "flips_high", "fc_after_accept", "fc_after_reject"]
TABLE_COLS = ["image_moves", "pair_answers", "pair_cut_cv", "pair_cut_pair", "fc_after_accept",
              "fc_after_reject"]
TABLE_HEAD = r"""% Written by scripts/decomposition_analysis.py (do not edit by hand).
\begin{table}[h]
  \centering
  \caption{Per model, prompt v1. Moved: share of statements whose confidence is higher on their
  own photo. All four right: share of pairs with four right answers, with the model's answers,
  with one threshold per model (cross-validated) and with a threshold per pair (upper bound). FC
  right: share of photos solved in forced choice after their swapped statement was accepted or
  rejected. Last row: mean of the models, with 95\% bootstrap CIs over pairs.}
  \label{tab:why}
  \footnotesize
  \setlength{\tabcolsep}{2.5pt}
  \resizebox{\columnwidth}{!}{%
  \begin{tabular}{@{}lrrrrrr@{}}
    \toprule
    & & \multicolumn{3}{c}{All four right} & \multicolumn{2}{c}{FC right after} \\
    \cmidrule(lr){3-5}\cmidrule(l){6-7}
    Model & Moved & answers & one $t$ & $t$ per pair & accept & reject \\
    \midrule
"""
TABLE_TAIL = r"""    \bottomrule
  \end{tabular}}
\end{table}
"""


def arrays(items: pd.DataFrame, pair_ids: list[str]) -> dict[str, np.ndarray]:
    """Per pair, in pair_ids order: tf scores and answers, control scores, forced choice."""
    a: dict[str, np.ndarray] = {}
    for prompt in TF_PROMPTS:
        sub = items[(items["condition"] == "tf") & (items["prompt_id"] == prompt)]
        for role in ROLES:
            r = sub[sub["role"] == role].set_index("pair_id").reindex(pair_ids)
            a[f"ans_{prompt}_{role}"] = r["parsed"].to_numpy()
            if prompt == "tf_v1":
                a[f"s_{role}"] = r["s"].to_numpy(dtype=float)
    for cond, prefix in (("text_only", "N"), ("blank", "X")):
        sub = items[(items["condition"] == cond) & (items["prompt_id"] == "tf_v1")]
        for st in "AB":
            r = sub[sub["role"] == prefix + st].set_index("pair_id").reindex(pair_ids)
            a[f"{cond}_{st}"] = r["s"].to_numpy(dtype=float)
    fc = items[(items["condition"] == "fc") & (items["prompt_id"] == "fc_v1")]
    fc = fc.assign(ok=fc["parsed"] == fc["gold"])
    for x in "AB":
        g = fc[fc["role"] == x].groupby("pair_id")["ok"]
        if (g.size() != 2).any():
            raise ValueError("forced choice needs both option orders for every photo")
        a[f"fc_{x}"] = g.all().reindex(pair_ids).to_numpy(dtype=bool)
    for key, v in a.items():
        if v.dtype == float and np.isnan(v).any():
            raise ValueError(f"{key}: missing scores")
        if v.dtype == object and pd.isna(v).any():
            raise ValueError(f"{key}: missing answers")
    # per item: answer changes across the 3 prompts; tercile of the tf_v1 confidence |s|
    v1, v2, v3 = ({r: a[f"ans_{p}_{r}"] for r in ROLES} for p in TF_PROMPTS)
    a["flipped"] = np.stack([~((v1[r] == v2[r]) & (v1[r] == v3[r])) for r in ROLES], axis=1)
    conf = np.abs(np.stack([a[f"s_{r}"] for r in ROLES], axis=1))
    a["tercile"] = np.searchsorted(np.quantile(conf, [1 / 3, 2 / 3]), conf, side="right")
    a["cv_correct"] = difficulty.cv_cutoff_correct(np.minimum(a["s_AA"], a["s_BB"]),
                                                   np.maximum(a["s_AB"], a["s_BA"]))
    return a


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])


def stats(a: dict[str, np.ndarray], i: np.ndarray) -> dict[str, float]:
    """All METRICS on the pairs i (a resample of pair indices)."""
    s = {r: a[f"s_{r}"][i] for r in ROLES}
    ans = {r: a[f"ans_tf_v1_{r}"][i] for r in ROLES}
    # photo-level, photo A then photo B: the counterfactual statement on A is AB, on B is BA
    wrong_true = np.concatenate([ans["AB"] == "T", ans["BA"] == "T"])
    wrong_false = np.concatenate([ans["AB"] == "F", ans["BA"] == "F"])
    fc_ok = np.concatenate([a["fc_A"][i], a["fc_B"][i]])
    # statement-level, statement A then statement B: A is wrong on photo B (BA), B on A (AB)
    on_wrong_photo = np.concatenate([s["BA"], s["AB"]])
    flipped, tercile = a["flipped"][i].ravel(), a["tercile"][i].ravel()
    return {
        "accept_right": np.concatenate([ans["AA"] == "T", ans["BB"] == "T"]).mean(),
        "accept_wrong": wrong_true.mean(),
        "image_moves": np.concatenate([s["AA"] > s["BA"], s["BB"] > s["AB"]]).mean(),
        "pair_answers": ((ans["AA"] == "T") & (ans["AB"] == "F") & (ans["BB"] == "T")
                         & (ans["BA"] == "F")).mean(),
        "pair_cut_cv": a["cv_correct"][i].mean(),
        "pair_cut_pair": (np.minimum(s["AA"], s["BB"]) > np.maximum(s["AB"], s["BA"])).mean(),
        "rank_pair": ((s["AA"] > s["AB"]) & (s["BB"] > s["BA"])).mean(),
        "rho_text": spearman(np.concatenate([a["text_only_A"][i], a["text_only_B"][i]]),
                             on_wrong_photo),
        "rho_grey": spearman(np.concatenate([a["blank_A"][i], a["blank_B"][i]]), on_wrong_photo),
        "flips_low": flipped[tercile == 0].mean(),
        "flips_mid": flipped[tercile == 1].mean(),
        "flips_high": flipped[tercile == 2].mean(),
        "fc_after_accept": fc_ok[wrong_true].mean(),
        "fc_after_reject": fc_ok[wrong_false].mean(),
    }


def annotator_split(per_pair: dict[str, np.ndarray], unanimous: np.ndarray, n: int, seed: int
                    ) -> pd.DataFrame:
    """Pooled per-pair values, unanimous vs split-vote pairs, and their difference."""
    rng = np.random.default_rng(seed)
    groups = {"unanimous": np.flatnonzero(unanimous), "split": np.flatnonzero(~unanimous)}
    rows = []
    for metric, v in per_pair.items():
        boot = {g: v[idx[rng.integers(0, len(idx), (n, len(idx)))]].mean(axis=1)
                for g, idx in groups.items()}
        point = {g: v[idx].mean() for g, idx in groups.items()}
        for g in groups:
            lo, hi = np.quantile(boot[g], [0.025, 0.975])
            rows.append({"metric": metric, "group": g, "n_pairs": len(groups[g]),
                         "value": point[g], "ci_low": lo, "ci_high": hi})
        diff = boot["split"] - boot["unanimous"]
        lo, hi = np.quantile(diff, [0.025, 0.975])
        rows.append({"metric": metric, "group": "split - unanimous", "n_pairs": None,
                     "value": point["split"] - point["unanimous"], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def _num(x: float) -> str:
    """0.887 -> .89 (two decimals, no leading zero), as in the report's tables."""
    return f"{x:.2f}".lstrip("0") if x < 1 else f"{x:.2f}"


def latex_table(per_model: pd.DataFrame, pooled: pd.DataFrame) -> str:
    """The per-model appendix table (tab:why), models in run-list order with a rule between
    families: photo moves s, pair accuracy with the answers, one cut-off per model
    (cross-validated), one cut-off per pair, forced choice right after a wrong acceptance and
    after a rejection; then the mean of the models with its 95% CI."""
    wide = per_model.pivot(index="model", columns="metric", values="value")
    models = per_model.drop_duplicates("model")[["model", "family"]]
    lines, family = [], None
    for label, fam in models.itertuples(index=False):
        if family is not None and fam != family:
            lines.append(r"    \midrule")
        family = fam
        lines.append(f"    {label} & " + " & ".join(_num(wide.loc[label, c]) for c in TABLE_COLS)
                     + r" \\")
    pool = pooled.set_index("metric")
    lines.append(r"    \midrule")
    lines.append(f"    Mean of {len(models)} models & " + " & ".join(
        f"\\ci{{{_num(pool.loc[c, 'value'])}}}{{{_num(pool.loc[c, 'ci_low'])}}}"
        f"{{{_num(pool.loc[c, 'ci_high'])}}}" for c in TABLE_COLS) + r" \\")
    return TABLE_HEAD + "\n".join(lines) + "\n" + TABLE_TAIL


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-root", type=Path, required=True,
                    help="the unzipped results archive, with runs/<run_id>/ and derived/<run_id>/")
    ap.add_argument("--runs-file", type=Path, default=ROOT / "configs/report_runs.yaml")
    ap.add_argument("--pairs", type=Path, default=ROOT / "data/final/pairs.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "report", help="tables go to <out>/tables")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.pairs) as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    pair_ids = [p["pair_id"] for p in pairs]
    unanimous = np.array([bool(p["in_unanimous_set"]) for p in pairs])
    models = load_models(args.runs_file)
    draws = np.random.default_rng(args.seed).integers(0, len(pair_ids),
                                                      (args.n_boot, len(pair_ids)))
    everything = np.arange(len(pair_ids))

    per_model, pooled_boot, pooled_point, split_parts = [], [], [], []
    for mdl in models:
        run = mdl["full"]
        items = difficulty.load_items(args.results_root, run)
        for cond in ("text_only", "blank"):  # the controls' scores must match their answers
            c = items[(items["condition"] == cond) & items["parsed"].isin(["T", "F"])]
            agree = ((c["s"] > 0) == (c["parsed"] == "T")).mean()
            if agree < 0.95:
                print(f"warning: {run} {cond}: score sign matches the answer for "
                      f"{agree:.1%} of items only")
        a = arrays(items, pair_ids)
        point = stats(a, everything)
        boot = pd.DataFrame([stats(a, i) for i in draws])
        lo, hi = boot.quantile(0.025), boot.quantile(0.975)
        per_model += [{"model": mdl["label"], "family": mdl["family"], "run": run, "metric": m,
                       "value": point[m], "ci_low": lo[m], "ci_high": hi[m]} for m in METRICS]
        pooled_boot.append(boot[METRICS].to_numpy())
        pooled_point.append([point[m] for m in METRICS])
        ans = {r: a[f"ans_tf_v1_{r}"] for r in ROLES}
        split_parts.append({
            "wrong_acc": ((ans["AB"] == "T").astype(float) + (ans["BA"] == "T")) / 2,
            "pair_answers": ((ans["AA"] == "T") & (ans["AB"] == "F") & (ans["BB"] == "T")
                             & (ans["BA"] == "F")).astype(float),
            "fc_pair": (a["fc_A"] & a["fc_B"]).astype(float),
        })

    per_model = pd.DataFrame(per_model)
    boot = np.mean(pooled_boot, axis=0)
    pooled = pd.DataFrame({"metric": METRICS, "value": np.mean(pooled_point, axis=0),
                           "ci_low": np.quantile(boot, 0.025, axis=0),
                           "ci_high": np.quantile(boot, 0.975, axis=0),
                           "min_model": per_model.groupby("metric")["value"].min()[METRICS].values,
                           "max_model": per_model.groupby("metric")["value"].max()[METRICS].values})
    split_pooled = {k: np.mean([p[k] for p in split_parts], axis=0) for k in split_parts[0]}
    split = annotator_split(split_pooled, unanimous, args.n_boot, args.seed)

    out = args.out / "tables"
    out.mkdir(parents=True, exist_ok=True)
    per_model.to_csv(out / "why_answers_fail.csv", index=False)
    pooled.to_csv(out / "why_answers_fail_pooled.csv", index=False)
    split.to_csv(out / "why_answers_fail_annotator_split.csv", index=False)
    (out / "why_answers_fail.tex").write_text(latex_table(per_model, pooled))

    pct = {"rho_text", "rho_grey"}
    print(f"{len(models)} runs, {len(pair_ids)} pairs, {args.n_boot} bootstrap resamples")
    print("pooled over models (models' min-max):")
    for r in pooled.itertuples():
        f = 1 if r.metric in pct else 100
        print(f"  {r.metric:16s} {r.value * f:6.2f} [{r.ci_low * f:.2f}, {r.ci_high * f:.2f}]"
              f"   models {r.min_model * f:.2f}-{r.max_model * f:.2f}")
    print("annotator split (pooled):")
    for r in split.itertuples():
        print(f"  {r.metric:13s} {r.group:18s} {r.value * 100:6.1f} [{r.ci_low * 100:.1f},"
              f" {r.ci_high * 100:.1f}]")
    half = (per_model["ci_high"] - per_model["ci_low"]) / 2
    print("largest per-model half-interval (points):",
          (half.groupby(per_model["metric"]).max() * 100).round(1).to_dict())
    print(f"wrote {out}/why_answers_fail.csv, why_answers_fail_pooled.csv, "
          f"why_answers_fail_annotator_split.csv and why_answers_fail.tex")


if __name__ == "__main__":
    main()
