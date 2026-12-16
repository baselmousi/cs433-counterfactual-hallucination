"""Compare white-box runs across models and methods: one table and a set of plain figures.

A set of runs is results/whitebox/<set>_<method>_<model>/ with method "blur" or "atp":
"compare" (configs compare_*.yaml, 70 pairs) or "full" (full_*.yaml, every pair). Unfinished runs
are used as far as they got.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from benchmark.dataset import load_pairs
from interpretability import story
from interpretability.evidence import run_metrics

METHODS = ("blur", "atp")
EXAMPLE_PAIR = "v4-2"  # the pair that explains the test in 0_the_test.png


def find_runs(root: Path, which: str = "compare") -> dict[tuple[str, str], Path]:
    """{(model, method): run directory}."""
    out = {}
    for method in METHODS:
        for d in sorted(Path(root).glob(f"{which}_{method}_*")):
            if (d / "examples").is_dir() or (d / "examples.csv").exists():
                out[(d.name.removeprefix(f"{which}_{method}_"), method)] = d
    return out


def comparison(root: Path, which: str, pairs: list[dict], data_root: Path,
               log=lambda msg: None) -> pd.DataFrame:
    """One row per model x method x metric (evidence.run_metrics), with 95% intervals."""
    by_id = {p["pair_id"]: p for p in pairs}
    parts = []
    for (model, method), d in find_runs(root, which).items():
        log(f"reading {model} {method} ...")
        t = run_metrics(d, by_id, data_root)
        t.insert(0, "model", model)
        t.insert(1, "method", method)
        parts.append(t)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def plot_all(table: pd.DataFrame, out: Path, pairs: list[dict], data_root: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    pair = next((p for p in pairs if p["pair_id"] == EXAMPLE_PAIR), None)
    if pair and all((data_root / pair[f"image_{s}"]).exists() for s in "AB"):
        paths.append(story.plot_test(pair, data_root, out / "0_the_test.png"))
    return [*paths, story.plot_answers(table, out / "1_answers.png"),
            story.plot_true_rates(table, out / "2_what_makes_them_say_true.png"),
            story.plot_fooled(table, out / "3_one_image_two_descriptions.png"),
            story.plot_human(table, out / "4_models_vs_rationales.png"),
            story.plot_trust(table, out / "5_can_we_trust_the_heatmaps.png"),
            *([story.plot_contrastive(table, out / "6_contrastive.png")]
              if (table["metric"] == "contrastive_top").any() else [])]


def run(root: Path, which: str, data_root: Path, log=print) -> Path:
    pairs = load_pairs(data_root / "data/final/pairs.jsonl")
    table = comparison(root, which, pairs, data_root, log)
    if table.empty:
        raise SystemExit(f"no {which}_blur_* or {which}_atp_* run in {root}")
    out = Path(root) / f"comparison_{which}"
    paths = plot_all(table, out, pairs, data_root)
    table.to_csv(out / "results.csv", index=False)
    log(f"{table[['model', 'method']].drop_duplicates().shape[0]} runs -> {out}: results.csv and "
        f"{len(paths)} figures")
    return out
