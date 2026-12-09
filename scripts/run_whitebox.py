"""Run (or resume) a Step 3 white-box experiment: AtP + activation patching on visual tokens.

Run from the repo root:
    uv run --extra hf --extra whitebox python scripts/run_whitebox.py \
        configs/whitebox/smoke_smolvlm_cpu.yaml                       # CPU plumbing test
    uv run --extra hf --extra whitebox --env-file .env python scripts/run_whitebox.py \
        configs/whitebox/gemma3_12b_step2.yaml                         # GPU, after Step 2

Results go to results/whitebox/<run_id>/ (see src/interpretability/README.md). An existing run
directory is never overwritten; pass --resume to continue it.
"""

import argparse
from pathlib import Path

from interpretability.run import run_whitebox


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path, help="configs/whitebox/<name>.yaml")
    ap.add_argument("--resume", action="store_true",
                    help="continue an existing run directory (finished examples are skipped)")
    ap.add_argument("--max-examples", type=int, default=None,
                    help="only the first N selected examples")
    ap.add_argument("--device", default=None, help="override the device (cpu, cuda, mps)")
    args = ap.parse_args()
    s = run_whitebox(args.config, resume=args.resume, max_examples=args.max_examples,
                     device=args.device)
    print(f"\nwhite-box run {s['run_id']} -> {s['run_dir']} [{s['status']}] {s['counts']}")


if __name__ == "__main__":
    main()
