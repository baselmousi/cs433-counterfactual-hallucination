"""Run (or resume) a Step 3 white-box experiment: AtP + activation patching on visual tokens.

Run from the repo root:
    uv run --extra hf --extra whitebox python scripts/run_whitebox.py \
        configs/whitebox/smoke_smolvlm_cpu.yaml                       # CPU plumbing test
    uv run --extra hf --extra whitebox --env-file .env python scripts/run_whitebox.py \
        configs/whitebox/all_models_step2.yaml --model qwen3_vl_8b     # GPU, after Step 2

Redraw the figures of a finished run without the model (e.g. after copying it from the cluster):
    uv run --extra hf --extra whitebox python scripts/run_whitebox.py \
        --figures-only results/whitebox/<run_id>
Draw the figures of chosen examples (example or pair ids, or "all") from the run's tables alone:
    uv run --extra hf --extra whitebox python scripts/run_whitebox.py \
        --figures-only results/whitebox/<run_id> --examples v4-2 web-1346__descA__tf_v1

Results go to results/whitebox/<run_id>/ (see src/interpretability/README.md). An existing run
directory is never overwritten; pass --resume to continue it.
"""

import argparse
from pathlib import Path

from interpretability.run import render_figures, run_whitebox, write_tables


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path, nargs="?", help="configs/whitebox/<name>.yaml")
    ap.add_argument("--model", default=None,
                    help="configs/models name, e.g. qwen3_vl_8b (for the all_models configs)")
    ap.add_argument("--resume", action="store_true",
                    help="continue an existing run directory (finished examples are skipped)")
    ap.add_argument("--shard", default=None, metavar="I/N",
                    help="run only part I of N (one GPU each, same run directory; with --resume)")
    ap.add_argument("--max-examples", type=int, default=None,
                    help="only the first N selected examples")
    ap.add_argument("--device", default=None, help="override the device (cpu, cuda, mps)")
    ap.add_argument("--figures-only", type=Path, metavar="RUN_DIR", default=None,
                    help="redraw all figures of a finished run directory from its saved files "
                         "(no model, no config needed)")
    ap.add_argument("--examples", nargs="+", default=None, metavar="ID",
                    help="with --figures-only: only these examples (example ids, pair ids, or "
                         "all), from the run's tables")
    ap.add_argument("--summary", type=Path, metavar="RUN_DIR", default=None,
                    help="rebuild a run's tables, summary.csv, timing.json and aggregate figures "
                         "(no model; also for a run that is unfinished or was cut short)")
    args = ap.parse_args()
    if args.summary:
        paths = write_tables(args.summary)
        print(f"summary.csv, timing.json and {len(paths)} figures written under {args.summary}")
        return
    if args.figures_only:
        paths = render_figures(args.figures_only, only=args.examples)
        print(f"{len(paths)} figures written under {args.figures_only}")
        return
    if args.config is None:
        ap.error("a config is required (or --summary / --figures-only RUN_DIR)")
    s = run_whitebox(args.config, resume=args.resume, max_examples=args.max_examples,
                     device=args.device, model=args.model, shard=args.shard)
    print(f"\nwhite-box run {s['run_id']} -> {s['run_dir']} [{s['status']}] {s['counts']}")


if __name__ == "__main__":
    main()
