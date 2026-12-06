"""Run (or resume) an experiment: every model x condition x prompt over the dataset's pairs.

Run from the repo root:
    uv run python scripts/run_experiment.py configs/experiments/smoke_mock.yaml
    uv run --extra hf --env-file .env python scripts/run_experiment.py \
        configs/experiments/pilot_qwen3b.yaml --max-pairs 10        # hf models on the Mac

Results go to results/<run_id>/ (results.jsonl, plan.jsonl, runs.jsonl). Re-running the same
config only calls the model for items without a non-error result.
"""

import argparse
from pathlib import Path

from benchmark.run import run_experiment


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path, help="configs/experiments/<name>.yaml")
    ap.add_argument("--max-pairs", type=int, default=None,
                    help="only the first N pairs (overrides max_pairs in the config)")
    args = ap.parse_args()

    summary = run_experiment(args.config, log=print, max_pairs=args.max_pairs)
    print(f"\nrun {summary['run_id']} -> {summary['run_dir']}")
    for model_id, c in summary["counts"].items():
        print(f"  {model_id}: {c['items']} items, {c['cached']} cached, {c['new']} new calls, "
              f"{c['errors']} errors")


if __name__ == "__main__":
    main()
