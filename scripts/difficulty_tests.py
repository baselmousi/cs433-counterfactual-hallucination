"""Are the two difficulty measures significantly linked to the models' errors?

Spearman correlations, with 95% bootstrap intervals over pairs and permutation p-values
(benchmark.difficulty.correlation_test), between:

  - the DINOv2 similarity of a pair's two photos (data/final/pair_similarity.csv) and the
    pair's outcomes, averaged over the two photos and over the full_* runs of the report models
    (configs/report_runs.yaml, read from the results archive; each run weighing the same); also
    per run, to count the models where the link is significant;
  - the annotated cues of a photo (number of cues; a text, script or logo cue; among photos with
    exactly 3 cues, the size of the smallest box) and the photo's outcomes, averaged over runs,
    on the photos whose rationale a majority of annotators accepted;
  - the two measures themselves (pair similarity against the mean number of cues of the pair),
    and each measure with the other one partialled out (Spearman of the rank residuals).

Outcomes (benchmark.difficulty): fc_err, wrong_acc, wrong_blind ("can't tell the photos
apart"), wrong_seen ("sees the difference, still says True"), and tf_pair / tf_photo.

Writes, in <out>/tables: pair_difficulty.csv (every test) and pair_difficulty.tex (Table tab:hard
of the report's Appendix C).

    uv run python scripts/difficulty_tests.py --results-root ../cs433_results_final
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
PAIR_COLS = ["fc_err", "wrong_acc", "wrong_blind", "wrong_seen", "rank_fail", "tf_pair"]
PHOTO_COLS = ["fc_err", "wrong_acc", "wrong_blind", "wrong_seen", "rank_fail", "tf_photo"]


def partial_spearman(df: pd.DataFrame, x: str, y: str, z: str) -> float:
    """Spearman correlation of x and y after removing the linear effect of rank(z) from both
    ranks."""
    r = df[[x, y, z]].dropna().rank()
    zc = np.column_stack([np.ones(len(r)), r[z].to_numpy()])

    def resid(col: str) -> np.ndarray:
        v = r[col].to_numpy()
        return v - zc @ np.linalg.lstsq(zc, v, rcond=None)[0]

    return float(np.corrcoef(resid(x), resid(y))[0, 1])


# The tests the Discussion relies on: each difficulty measure against the two kinds of wrong
# acceptance. Significance is judged after a Bonferroni correction for all of them.
FAMILY = [  # (measure, label); the table gives each one's number of pairs or photos
    ("dino", "DINOv2 similarity"),
    ("n_cues", "Number of rationales"),
    ("text_cue", "Text, script or logo"),
    ("min_box_3cues", "Smallest box, 3 rationales"),
]
OUTCOMES = ("wrong_blind", "wrong_seen")
TABLE_HEAD = r"""% Written by scripts/difficulty_tests.py (do not edit by hand).
\begin{table}[h]
  \centering
  \caption{Spearman correlation between how hard a pair is and the share of swapped statements
  accepted on photos the model does not identify in forced choice, or does (mean of <M> models,
  prompt v1), with 95\% bootstrap CIs over pairs and two-sided permutation $p$-values (<P>
  shuffles, the two photos of a pair moving together). Bold: significant after a Bonferroni
  correction for the <T> tests ($p<.05/<T>$).}
  \label{tab:hard}
  \footnotesize
  \setlength{\tabcolsep}{3pt}
  \resizebox{\columnwidth}{!}{%
  \begin{tabular}{@{}lrrrr@{}}
    \toprule
    & \multicolumn{2}{c}{Not identified} & \multicolumn{2}{c}{Identified} \\
    \cmidrule(lr){2-3}\cmidrule(l){4-5}
    Measure & $\rho$ [95\% CI] & $p$ & $\rho$ [95\% CI] & $p$ \\
    \midrule
"""
TABLE_TAIL = r"""    \bottomrule
  \end{tabular}}
\end{table}
"""


def _num(x: float) -> str:
    """0.21 -> .21, -0.15 -> $-$.15 (two decimals, no leading zero)."""
    v = f"{abs(x):.2f}".lstrip("0")
    return f"$-${v}" if x < 0 and v != ".00" else v


def latex_table(table: pd.DataFrame, n_models: int, n_perm: int) -> str:
    """Table tab:hard: per measure, rho [CI] and p for the acceptances on photos not identified
    (wrong_blind) and identified (wrong_seen) in forced choice. A rho is bold when p < .05 / the
    number of tests in FAMILY x OUTCOMES (Bonferroni correction)."""
    n_tests = len(FAMILY) * len(OUTCOMES)
    pooled = table[table["models"] == "all"]
    lines = []
    for measure, label in FAMILY:
        cells = []
        for y in OUTCOMES:
            r = pooled[(pooled["measure"] == measure) & (pooled["y"] == y)].iloc[0]
            rho = f"\\ci{{{_num(r.rho)}}}{{{_num(r.ci_low)}}}{{{_num(r.ci_high)}}}"
            if r.p < 0.05 / n_tests:
                rho = f"\\textbf{{{rho}}}"
            p = "$<$.001" if r.p < 0.001 else f"{r.p:.3f}".lstrip("0")
            cells += [rho, p]
        unit = "pairs" if measure == "dino" else "photos"
        lines.append(f"    {label} ({r.n_rows} {unit}) & " + " & ".join(cells) + r" \\")
    head = (TABLE_HEAD.replace("<M>", str(n_models))
            .replace("<P>", f"{n_perm:,}".replace(",", "\\,"))
            .replace("<T>", str(n_tests)))
    return head + "\n".join(lines) + "\n" + TABLE_TAIL


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-root", type=Path, required=True,
                    help="the unzipped results archive, with runs/<run_id>/ and derived/<run_id>/")
    ap.add_argument("--runs-file", type=Path, default=ROOT / "configs/report_runs.yaml")
    ap.add_argument("--pairs", type=Path, default=ROOT / "data/final/pairs.jsonl")
    ap.add_argument("--similarity", type=Path,
                    default=ROOT / "data/final/pair_similarity.csv")
    ap.add_argument("--key", default="sim_cls", choices=["sim_cls", "sim_patch"])
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-perm-model", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=ROOT / "report", help="tables go to <out>/tables")
    args = ap.parse_args()

    runs = [m["full"] for m in load_models(args.runs_file)]
    photos = difficulty.load_runs(args.results_root, runs)
    sim = pd.read_csv(args.similarity, dtype={"pair_id": str})[["pair_id", args.key]]
    sim = sim.rename(columns={args.key: "sim"})
    with Path(args.pairs).open() as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    feats = pd.DataFrame([difficulty.cue_features(p, x) for p in pairs for x in "AB"])
    feats = feats[feats["rationale_valid"] & (feats["n_cues"] > 0)].copy()
    feats["text_cue"] = feats["text_cue"].astype(float)
    test = lambda df, x, y, **kw: difficulty.correlation_test(  # noqa: E731
        df, x, y, n_perm=kw.pop("n_perm", args.n_perm), **kw)
    rows = []

    # DINOv2 similarity, pair level, mean of all runs
    pair_avg = difficulty.mean_over_runs(difficulty.per_pair(photos), ["pair_id"], PAIR_COLS)
    pair_avg = pair_avg.merge(sim, on="pair_id")
    for col in PAIR_COLS:
        rows.append(test(pair_avg, "sim", col) | {"measure": "dino", "models": "all"})

    # ... per run
    per_run = difficulty.per_pair(photos).merge(sim, on="pair_id")
    for run, sub in per_run.groupby("run"):
        for col in ("fc_err", "wrong_blind", "wrong_seen"):
            rows.append(test(sub, "sim", col, n_boot=200, n_perm=args.n_perm_model)
                        | {"measure": "dino", "models": run})

    # annotated cues, photo level, mean of all runs
    photo_avg = difficulty.mean_over_runs(photos, ["pair_id", "photo"], PHOTO_COLS)
    cue = photo_avg.merge(feats, on=["pair_id", "photo"])
    for col in PHOTO_COLS:
        rows.append(test(cue, "n_cues", col) | {"measure": "n_cues", "models": "all"})
        rows.append(test(cue, "text_cue", col) | {"measure": "text_cue", "models": "all"})
        rows.append(test(cue[cue["n_cues"] == 3], "min_box", col)
                    | {"measure": "min_box_3cues", "models": "all"})
    gemma = difficulty.mean_over_runs(photos[photos["run"].str.contains("gemma")],
                                      ["pair_id", "photo"], PHOTO_COLS)
    gemma = gemma.merge(feats, on=["pair_id", "photo"])
    rows.append(test(gemma[gemma["n_cues"] == 3], "min_box", "fc_err")
                | {"measure": "min_box_3cues", "models": "gemma"})

    # the two measures together
    pair_cues = feats.groupby("pair_id", as_index=False)["n_cues"].mean()
    both = pair_avg.merge(pair_cues, on="pair_id")
    rows.append(test(both, "sim", "n_cues") | {"measure": "dino_vs_cues", "models": "all"})
    table = pd.DataFrame(rows)
    partial = {f"{x} ~ {y} | {z}": partial_spearman(both, x, y, z)
               for x, z in (("sim", "n_cues"), ("n_cues", "sim"))
               for y in ("fc_err", "wrong_blind", "wrong_seen")}

    out = args.out / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "pair_difficulty.csv", index=False)
    (out / "pair_difficulty.tex").write_text(latex_table(table, len(runs), args.n_perm))

    print(f"{len(runs)} runs; {len(pair_avg)} pairs; {len(cue)} photos with accepted cues")
    show = table[table["models"] == "all"]
    for r in show.itertuples():
        print(f"{r.measure:14s} {r.y:12s} n={r.n_rows:3d}  rho={r.rho:+.3f} "
              f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]  p={r.p:.4f}")
    gem = table[table["models"] == "gemma"]
    for r in gem.itertuples():
        print(f"gemma {r.measure} {r.y}: rho={r.rho:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] "
              f"p={r.p:.4f}")
    model_rows = table[(table["measure"] == "dino") & (table["models"] != "all")]
    for col, sub in model_rows.groupby("y"):
        print(f"per model, sim vs {col}: rho {sub['rho'].min():+.2f} to {sub['rho'].max():+.2f}, "
              f"p < .05 for {(sub['p'] < .05).sum()} of {len(sub)}")
    print("partial Spearman (pair level, x with y given z):")
    for k, v in partial.items():
        print(f"  {k}: {v:+.3f}")
    print(f"wrote {out}/pair_difficulty.csv and pair_difficulty.tex")


if __name__ == "__main__":
    main()
