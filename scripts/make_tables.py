"""Write the report tables (CSV + LaTeX) from the derived answers of the report runs.

Run from the repo root, after scripts/reparse.py and make_report.py --derived for every run:
    uv run python scripts/make_tables.py --results-root ../cs433_results_final --out report
        [--runs-file configs/report_runs.yaml] [--pairs data/final/pairs.jsonl]

Writes <out>/tables/{main_tf_v1,controls,forced_choice,prompt_robustness,abstain_tf}.{csv,tex},
the *_unanimous.csv files, and a copy of derived/changes.csv as derived_changes.csv. Every
cell is cross-checked against derived/<run_id>/metrics_<subset>.csv; exits 1 on any
difference (nothing is written then).
"""

import argparse
import shutil
import sys
from pathlib import Path

from benchmark.dataset import ROOT, load_pairs
from benchmark.tables import (
    N_BOOT,
    Cells,
    build_tables,
    cross_check,
    load_models,
    write_tables,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-root", type=Path, required=True,
                    help="folder with runs/<run_id>/ and derived/<run_id>/")
    ap.add_argument("--out", type=Path, default=ROOT / "report", help="tables go to <out>/tables")
    ap.add_argument("--runs-file", type=Path, default=ROOT / "configs/report_runs.yaml")
    ap.add_argument("--pairs", type=Path, default=ROOT / "data/final/pairs.jsonl")
    ap.add_argument("--n-boot", type=int, default=N_BOOT,
                    help="bootstrap resamples; must match the derived metrics (default 1000)")
    args = ap.parse_args(argv)

    models = load_models(args.runs_file)
    cells = Cells(args.results_root, load_pairs(args.pairs), n_boot=args.n_boot)
    tables = build_tables(cells, models)
    problems = cross_check(cells)
    if problems:
        print("ERROR: tables differ from the derived per-run metrics:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 1
    out = args.out / "tables"
    written = write_tables(tables, out)
    shutil.copyfile(args.results_root / "derived/changes.csv", out / "derived_changes.csv")
    print(f"{len(models)} models, {len(cells.cells)} cells cross-checked against the derived "
          f"metrics: all equal")
    for p in written + [out / "derived_changes.csv"]:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
