"""Print the metrics table of a run (model x condition x prompt, bootstrap CIs over pairs).

Run from the repo root:
    uv run python scripts/make_report.py results/<run_id> [--subset unanimous] [--n-boot 1000]
        [--derived <root>]

Also writes results/<run_id>/metrics_<subset>.csv (long format). With --derived <root>, the
parsed answers come from <root>/derived/<run_id>/answers.jsonl (scripts/reparse.py) and the
CSV goes to <root>/derived/<run_id>/ instead; the run dir is never written.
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
    ap.add_argument("--derived", type=Path, default=None,
                    help="results root holding derived/<run_id>/answers.jsonl")
    args = ap.parse_args()

    out_dir, answers = args.run_dir, None
    if args.derived is not None:
        out_dir = args.derived / "derived" / args.run_dir.name
        answers = out_dir / "answers.jsonl"
        if not answers.exists():
            ap.error(f"{answers} not found; run scripts/reparse.py first")
    table = summarize(args.run_dir, subset=args.subset, n_boot=args.n_boot, seed=args.seed,
                      answers_path=answers)
    out = out_dir / f"metrics_{args.subset}.csv"
    table.to_csv(out, index=False, lineterminator="\n")
    print(format_tables(table))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
