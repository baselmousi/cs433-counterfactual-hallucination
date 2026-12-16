"""Compare two sets of runs of the same configs, answer by answer and metric by metric.

Run from the repo root:
    uv run python scripts/compare_runs.py <reference dir...> [--results results]

Every run folder of the references (results.jsonl + plan.jsonl) is compared with the folder of the
same name in --results. Answers are matched by cache_key, so the model revision,
prompt, images and generation settings are the same by construction. Writes
<results>/reproducibility.csv.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from benchmark.report import summarize


def load(run_dir: Path) -> dict[str, dict]:
    """cache_key -> last result without an error."""
    with (run_dir / "results.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["cache_key"]: r for r in rows if not r.get("error")}


def compare(ref_dir: Path, new_dir: Path) -> dict:
    if not (new_dir / "results.jsonl").exists():
        return {"run": ref_dir.name, "status": "MISSING"}
    ref, new = load(ref_dir), load(new_dir)
    with (ref_dir / "plan.jsonl").open(encoding="utf-8") as f:
        plan = {json.loads(line)["cache_key"] for line in f if line.strip()}
    both = plan & ref.keys() & new.keys()
    gaps = [abs(ref[k][c] - new[k][c]) for k in both for c in ("logprob_true", "logprob_false")
            if ref[k].get(c) is not None and new[k].get(c) is not None]
    cell = ["model_id", "condition", "prompt_id", "metric"]
    a, b = (summarize(d, n_boot=1).dropna(subset=["value"]).set_index(cell)["value"]
            for d in (ref_dir, new_dir))
    return {
        "run": ref_dir.name,
        "status": "ok" if both == plan else "INCOMPLETE",
        "items": len(plan),
        "compared": len(both),
        "same_text_%": 100 * sum(ref[k]["raw_output"] == new[k]["raw_output"] for k in both)
        / max(len(both), 1),
        "changed_answers": sum(ref[k]["parsed"] != new[k]["parsed"] for k in both),
        "max_logprob_gap": max(gaps, default=None),
        "max_metric_gap": (a - b).abs().max(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("reference", type=Path, nargs="+")
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()
    runs = [p.parent for ref in args.reference for p in sorted(ref.glob("*/results.jsonl"))]
    if not runs:
        ap.error(f"no run in {[str(r) for r in args.reference]}")
    table = pd.DataFrame([compare(r, args.results / r.name) for r in runs])
    table.to_csv(args.results / "reproducibility.csv", index=False)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nwrote {args.results / 'reproducibility.csv'}")


if __name__ == "__main__":
    main()
