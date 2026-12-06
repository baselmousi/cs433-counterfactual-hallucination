"""Print the metrics table of a run (model x condition x prompt, bootstrap CIs over pairs).

Run from the repo root:
    uv run python scripts/make_report.py results/<run_id> [--subset unanimous] [--n-boot 1000]

Also writes results/<run_id>/metrics_<subset>.csv (long format).
"""

import argparse
from pathlib import Path

from benchmark.report import format_tables, summarize


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path, help="results/<run_id>")
    ap.add_argument("--subset", choices=["all", "unanimous"], default="all")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    table = summarize(args.run_dir, subset=args.subset, n_boot=args.n_boot, seed=args.seed)
    out = args.run_dir / f"metrics_{args.subset}.csv"
    table.to_csv(out, index=False)
    print(format_tables(table))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
