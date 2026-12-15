"""Re-parse the report runs with the current parser into derived answers (raw files untouched).

Run from the repo root:
    uv run python scripts/reparse.py --results-root ../cs433_results_final
        [--runs-file configs/report_runs.yaml] [--out <dir>] [--pairs data/final/pairs.jsonl]

Reads <results-root>/runs/<run_id>/{plan,results}.jsonl for every run in the runs file and
writes, under <out> (default: the results root):
    derived/<run_id>/answers.jsonl   one line per planned item, in plan order:
                                     cache_key, item_id, model_id, parsed, error
    derived/changes.csv              run, item_id, condition, old, new, rule
and a copy of changes.csv at <report-tables>/derived_changes.csv (default report/tables/).
Exits 1 if any change is labelled `unexpected` (the files are still written, for inspection).
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

from benchmark.dataset import ROOT, load_pairs
from benchmark.reparse import ANSWER_FIELDS, CHANGE_FIELDS, load_report_runs, reparse_run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-root", type=Path, required=True,
                    help="folder with runs/<run_id>/")
    ap.add_argument("--runs-file", type=Path, default=ROOT / "configs/report_runs.yaml")
    ap.add_argument("--out", type=Path, default=None, help="default: the results root")
    ap.add_argument("--pairs", type=Path, default=ROOT / "data/final/pairs.jsonl")
    ap.add_argument("--report-tables", type=Path, default=ROOT / "report/tables",
                    help="where the copy derived_changes.csv goes")
    args = ap.parse_args(argv)
    out = args.out or args.results_root

    pairs = load_pairs(args.pairs)
    all_changes = []
    print(f"{'run':40} {'items':>6} {'errors':>6} {'changed':>7}")
    for run_id in load_report_runs(args.runs_file):
        answers, changes = reparse_run(args.results_root / "runs" / run_id, pairs)
        run_out = out / "derived" / run_id
        run_out.mkdir(parents=True, exist_ok=True)
        with (run_out / "answers.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for a in answers:
                f.write(json.dumps({k: a[k] for k in ANSWER_FIELDS}, ensure_ascii=False) + "\n")
        n_err = sum(a["error"] is not None for a in answers)
        print(f"{run_id:40} {len(answers):6d} {n_err:6d} {len(changes):7d}")
        all_changes += changes

    changes_path = out / "derived" / "changes.csv"
    with changes_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CHANGE_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(all_changes)
    args.report_tables.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(changes_path, args.report_tables / "derived_changes.csv")

    by_rule: dict[str, int] = {}
    for c in all_changes:
        by_rule[c["rule"]] = by_rule.get(c["rule"], 0) + 1
    print(f"\n{len(all_changes)} change(s) {by_rule}; wrote {changes_path} and "
          f"{args.report_tables / 'derived_changes.csv'}")
    if by_rule.get("unexpected"):
        print("ERROR: changes no rule explains (rule = unexpected)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
