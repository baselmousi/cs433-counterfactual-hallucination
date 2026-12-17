"""Do the models fail more on pairs whose two photos look alike? (DINOv2 similarity)

Joins data/final/pair_similarity.csv (written by scripts/pair_similarity.py) with the yes/no
(tf_v1) and forced-choice (fc_v1) answers of the full_* run of every report model
(configs/report_runs.yaml, read from the results archive), and splits the 421 pairs into four
quartiles of similarity. Per pair (metrics of benchmark.difficulty, averaged over the pair's two
photos, then over runs, each run weighing the same):

  fc_err       photos not solved in forced choice (both option orders)
  rank_fail    the confidence does not rank each photo's own description first (1 - score
               discrimination)
  wrong_acc    counterfactual statements accepted, split into
  wrong_blind  ... with forced choice also wrong on that photo ("can't tell the photos apart")
  wrong_seen   ... with forced choice right on that photo  ("sees the difference, still says True")
  tf_pair      all four yes/no answers right

95% intervals: bootstrap over pairs. Writes <out>/tables/similarity_quartiles.csv and the
figure of the report's Appendix C as pgfplots code with the values written in,
<out>/figures/similarity_quartiles.tex (LaTeX draws it with the report's fonts; needs the
pgfplots package).

    uv run python scripts/similarity_analysis.py --results-root ../cs433_results_final
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import difficulty
from benchmark.tables import load_models

ROOT = Path(__file__).resolve().parents[1]
COLS = ["fc_err", "rank_fail", "wrong_acc", "wrong_blind", "wrong_seen", "tf_pair"]


def quartiles(sim: pd.Series) -> tuple[pd.Series, list[float]]:
    edges = np.quantile(sim, [0.25, 0.5, 0.75])
    q = pd.Series(np.searchsorted(edges, sim, side="right") + 1, index=sim.index)
    return q, [float(sim.min()), *map(float, edges), float(sim.max())]


PGF_SERIES = [  # (metric, colour name, hex, mark, direct label, label height as a share)
    ("wrong_seen", "seenblue", "257DE0", "*", "photo identified in forced choice", 0.305),
    ("wrong_blind", "blindorange", "F47230", "square*", "photo not identified in forced choice",
     0.07),
]


def pgfplots(table: pd.DataFrame, bounds: list[float]) -> str:
    """The figure as pgfplots code with the values written in: acceptances on photos identified
    and not identified in forced choice, by similarity quartile. Needs \\usepackage{pgfplots}
    in the preamble."""
    ticks = [f"Q{k}\\\\{bounds[k - 1]:.2f}--{bounds[k]:.2f}" for k in range(1, 5)]
    ticks[0], ticks[-1] = f"Q1\\\\$<{bounds[1]:.2f}$", f"Q4\\\\$>{bounds[3]:.2f}$"
    lines = [
        "% Written by scripts/similarity_analysis.py (do not edit by hand).",
        "% Needs \\usepackage{pgfplots} and \\pgfplotsset{compat=1.18} in the preamble.",
        *(f"\\definecolor{{{name}}}{{HTML}}{{{hexa}}}" for _, name, hexa, *_ in PGF_SERIES),
        "\\begin{tikzpicture}",
        "\\begin{axis}[",
        "  width=\\columnwidth, height=4.6cm, xmin=0.6, xmax=4.4, ymin=0, ymax=0.32,",
        "  xtick={1,2,3,4}, xticklabels={" + ",".join("{" + t + "}" for t in ticks) + "},",
        "  xticklabel style={align=center, font=\\scriptsize},",
        "  ytick={0,0.1,0.2,0.3}, yticklabel style={font=\\scriptsize},",
        "  xlabel={DINOv2 similarity of the two photos (quartiles)},",
        "  ylabel={Swapped statements accepted},",
        "  label style={font=\\footnotesize}, major tick length=0pt,",
        "  axis x line*=bottom, axis y line*=left, axis line style={draw=black!25},",
        "  y axis line style={draw=none},",
        "  ymajorgrids, grid style={draw=black!10, line width=0.3pt}, clip=false,",
        "]",
    ]
    for metric, name, _, mark, label, label_y in PGF_SERIES:
        r = table[table["metric"] == metric].sort_values("quartile")
        coords = " ".join(
            f"({row.quartile},{row.value:.3f}) += (0,{row.ci_high - row.value:.3f})"
            f" -= (0,{row.value - row.ci_low:.3f})" for row in r.itertuples())
        lines += [
            f"\\addplot[color={name}, line width=1.2pt, mark={mark}, mark size=1.8pt,",
            "  mark options={draw=white, line width=0.5pt},",
            "  error bars/.cd, y dir=both, y explicit, error bar style={line width=0.6pt}]",
            f"  coordinates {{{coords}}};",
            f"\\node[anchor=west, font=\\scriptsize] at (axis cs:0.75,{label_y}) {{{label}}};",
        ]
    lines += ["\\end{axis}", "\\end{tikzpicture}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-root", type=Path, required=True,
                    help="the unzipped results archive, with runs/<run_id>/ and derived/<run_id>/")
    ap.add_argument("--runs-file", type=Path, default=ROOT / "configs/report_runs.yaml")
    ap.add_argument("--similarity", type=Path,
                    default=ROOT / "data/final/pair_similarity.csv")
    ap.add_argument("--key", default="sim_cls", choices=["sim_cls", "sim_patch"])
    ap.add_argument("--out", type=Path, default=ROOT / "report",
                    help="writes <out>/tables and <out>/figures")
    args = ap.parse_args()

    runs = [m["full"] for m in load_models(args.runs_file)]
    pairs = difficulty.per_pair(difficulty.load_runs(args.results_root, runs))
    avg = difficulty.mean_over_runs(pairs, ["pair_id"], COLS)
    sim = pd.read_csv(args.similarity, dtype={"pair_id": str}).set_index("pair_id")[args.key]
    avg["quartile"], bounds = quartiles(sim.loc[avg["pair_id"]].set_axis(avg.index))
    table = difficulty.cluster_bootstrap(avg, "quartile", COLS)
    table["sim_low"] = [bounds[q - 1] for q in table["quartile"]]
    table["sim_high"] = [bounds[q] for q in table["quartile"]]

    for sub in ("tables", "figures"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "tables/similarity_quartiles.csv", index=False)
    (args.out / "figures/similarity_quartiles.tex").write_text(
        pgfplots(table, bounds), encoding="utf-8"
    )
    print(f"{len(runs)} runs, {len(avg)} pairs, similarity = {args.key}")
    for _, r in table[table["metric"].isin(["fc_err", "wrong_blind", "wrong_seen"])].iterrows():
        print(f"Q{r['quartile']} {r['metric']:12s} {r['value'] * 100:5.1f}"
              f" [{r['ci_low'] * 100:.1f}, {r['ci_high'] * 100:.1f}]")
    print(f"wrote {args.out}/tables/similarity_quartiles.csv and "
          f"{args.out}/figures/similarity_quartiles.tex")


if __name__ == "__main__":
    main()
