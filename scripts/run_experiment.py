"""Run (or resume) an experiment: every model x condition x prompt over the dataset's pairs.

Run from the repo root:
    uv run python scripts/run_experiment.py configs/experiments/smoke_mock.yaml

Results go to results/<run_id>/ (results.jsonl, plan.jsonl, runs.jsonl). Re-running the same
config only calls the model for items without a non-error result.
"""

import argparse
from pathlib import Path

from benchmark.run import run_experiment


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path, help="configs/experiments/<name>.yaml")
    args = ap.parse_args()

    summary = run_experiment(args.config, log=print)
    print(f"\nrun {summary['run_id']} -> {summary['run_dir']}")
    for model_id, c in summary["counts"].items():
        print(f"  {model_id}: {c['items']} items, {c['cached']} cached, {c['new']} new calls, "
              f"{c['errors']} errors")


if __name__ == "__main__":
    main()
