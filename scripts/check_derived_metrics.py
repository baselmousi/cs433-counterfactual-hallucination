"""Check the derived per-run metrics: only cells with a logged relabel may differ from the stored.

Run from the repo root, after scripts/reparse.py and make_report.py --derived for every run:
    uv run python scripts/check_derived_metrics.py --results-root ../cs433_results_final
        [--runs-file configs/report_runs.yaml]

For each run and subset (all, unanimous), reads runs/<run_id>/metrics_<subset>.csv (as stored
with the run) and derived/<run_id>/metrics_<subset>.csv, and compares every metric present in
both (value, ci_low, ci_high, status; exact). A difference is allowed only in a cell
(run, condition, prompt_id) that has a row in derived/changes.csv. Metrics present in only
one file (e.g. reject_rate, added to the code after some runs were summarized) are listed,
not compared. Exits 1 on any difference outside the allowed cells, or on a missing file.
"""

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

from benchmark.dataset import ROOT
from benchmark.reparse import load_report_runs

KEY = ["model_id", "condition", "prompt_id", "subset", "metric"]
VALUES = ["status", "value", "ci_low", "ci_high"]


def _same(a, b) -> bool:
    return (pd.isna(a) and pd.isna(b)) or a == b


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--runs-file", type=Path, default=ROOT / "configs/report_runs.yaml")
    args = ap.parse_args(argv)
    root = args.results_root

    with (root / "derived/changes.csv").open(encoding="utf-8", newline="") as f:
        changes = list(csv.DictReader(f))
    allowed = {(c["run"], c["condition"], c["item_id"].split("|")[1]) for c in changes}

    bad, n_ok = 0, 0
    for run_id in load_report_runs(args.runs_file):
        for subset in ("all", "unanimous"):
            stored_path = root / "runs" / run_id / f"metrics_{subset}.csv"
            derived_path = root / "derived" / run_id / f"metrics_{subset}.csv"
            missing = [p for p in (stored_path, derived_path) if not p.exists()]
            if missing:
                print(f"MISSING {', '.join(map(str, missing))}")
                bad += 1
                continue
            stored = pd.read_csv(stored_path, keep_default_na=True)
            derived = pd.read_csv(derived_path, keep_default_na=True)
            both = stored.merge(derived, on=KEY, how="outer", suffixes=("_s", "_d"),
                                indicator=True)
            only = both[both["_merge"] != "both"]
            for side, g in only.groupby("_merge", observed=True):
                where = "stored" if side == "left_only" else "derived"
                metrics = sorted(set(g["metric"]))
                print(f"{run_id} {subset}: {len(g)} row(s) only in {where}: metrics {metrics}")
            for _, r in both[both["_merge"] == "both"].iterrows():
                diff = [v for v in VALUES if not _same(r[f"{v}_s"], r[f"{v}_d"])]
                if not diff:
                    n_ok += 1
                    continue
                cell = (run_id, r["condition"], r["prompt_id"])
                tag = "allowed" if cell in allowed else "NOT ALLOWED"
                bad += cell not in allowed
                vals = ", ".join(f"{v} {r[f'{v}_s']} -> {r[f'{v}_d']}" for v in diff)
                print(f"{tag}: {run_id} {subset} {r['condition']}|{r['prompt_id']} "
                      f"{r['metric']}: {vals}")
    print(f"\n{n_ok} identical metric rows; {bad} difference(s) outside the relabelled cells")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
