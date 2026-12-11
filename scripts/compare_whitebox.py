"""Compare the compare_blur_* and compare_atp_* white-box runs of every model.

    uv run --extra hf --extra whitebox python scripts/compare_whitebox.py [results/whitebox]

Writes comparison.csv and comparison.png into that directory. No model needed.
"""

import argparse
from pathlib import Path

from interpretability.compare import comparison, find_runs, plot
from interpretability.run import write_tables


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path, nargs="?", default=Path("results/whitebox"))
    ap.add_argument("--rebuild", action="store_true",
                    help="rebuild every run's summary first (they are built only if missing)")
    args = ap.parse_args()
    runs = find_runs(args.root)
    if not runs:
        ap.error(f"no compare_blur_* or compare_atp_* run in {args.root}")
    for (model, method), d in runs.items():
        if args.rebuild or not (d / "summary.csv").exists():
            print(f"summarising {model} {method} ...", flush=True)
            write_tables(d)
    table = comparison(args.root)
    table.to_csv(args.root / "comparison.csv", index=False)
    plot(table, args.root / "comparison.png")
    print(f"{len(runs)} runs -> {args.root / 'comparison.csv'}, comparison.png")


if __name__ == "__main__":
    main()
