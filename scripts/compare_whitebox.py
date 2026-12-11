"""Compare the white-box runs of every model: a table and plain-language figures. No model needed.

    uv run --extra hf --extra whitebox python scripts/compare_whitebox.py full       # every pair
    uv run --extra hf --extra whitebox python scripts/compare_whitebox.py compare    # 70 pairs

Reads results/whitebox/<set>_blur_* and <set>_atp_*, writes results/whitebox/comparison_<set>/.
"""

import argparse
from pathlib import Path

from interpretability.compare import run


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("set", nargs="?", default="full", choices=["full", "compare"])
    ap.add_argument("--root", type=Path, default=Path("results/whitebox"))
    args = ap.parse_args()
    run(args.root, args.set, Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    main()
