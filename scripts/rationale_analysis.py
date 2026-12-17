"""Are photos harder when their annotated cues are few, small, or not text?

The rationales are the visual cues that distinguish each photo from its counterpart (written by a
language model that knew the labels, accepted or rejected by a majority of our annotators). For
every photo whose rationale was accepted, this joins its cue features (benchmark.difficulty:
number of cues, smallest box, text / script / logo cue) with the per-photo outcomes of the
full_* run of every report model (configs/report_runs.yaml, read from the results archive; tf_v1
and fc_v1), averaged over runs (each run weighing the same):

  fc_err       forced choice wrong on the photo (in either option order)
  rank_fail    confidence higher for the counterfactual statement than for the photo's own
  wrong_acc    counterfactual statement accepted, split into
  wrong_blind  ... with forced choice also wrong ("can't tell the two photos apart")
  wrong_seen   ... with forced choice right  ("sees the difference, still says True")
  tf_photo     both yes/no answers about the photo right

Groupings: number of cues (1, 2, 3, 4+); text / script / logo cue or not; and smallest-box size
(terciles) among photos with exactly 3 cues, which separates size from count. Also per model
family. 95% intervals: bootstrap over pairs (the two photos of a pair are resampled together).

Exploratory: the report keeps only the significance tests of scripts/difficulty_tests.py.
Writes <out>/rationale_groups.csv.

    uv run python scripts/rationale_analysis.py --results-root ../cs433_results_final
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import difficulty
from benchmark.tables import load_models

ROOT = Path(__file__).resolve().parents[1]
COLS = difficulty.PHOTO_METRICS
FAMILIES = ("qwen", "internvl", "gemma")


def features(pairs_path: Path) -> pd.DataFrame:
    """Cue features of every photo whose rationale was accepted and has at least one cue."""
    with pairs_path.open(encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    feats = pd.DataFrame([difficulty.cue_features(p, x) for p in pairs for x in "AB"])
    feats = feats[feats["rationale_valid"] & (feats["n_cues"] > 0)].copy()
    feats["cues"] = feats["n_cues"].clip(upper=4).map({1: "1", 2: "2", 3: "3", 4: "4+"})
    feats["text"] = np.where(feats["text_cue"], "text, script or logo", "no text cue")
    three = feats["n_cues"] == 3
    edges = np.quantile(feats.loc[three, "min_box"], [1 / 3, 2 / 3])
    feats["size_3cues"] = pd.Series(pd.NA, index=feats.index, dtype="object")
    feats.loc[three, "size_3cues"] = np.select(
        [feats.loc[three, "min_box"] < edges[0], feats.loc[three, "min_box"] < edges[1]],
        ["small", "medium"], "large")
    return feats


def grouped(photos: pd.DataFrame, feats: pd.DataFrame, models: str) -> pd.DataFrame:
    avg = difficulty.mean_over_runs(photos, ["pair_id", "photo"], COLS)
    df = avg.merge(feats, on=["pair_id", "photo"])
    tables = []
    for grouping in ("cues", "text", "size_3cues"):
        sub = df.dropna(subset=[grouping])
        t = difficulty.cluster_bootstrap(sub, grouping, COLS).rename(columns={grouping: "group"})
        tables.append(t.assign(grouping=grouping, models=models))
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-root", type=Path, required=True,
                    help="the unzipped results archive, with runs/<run_id>/ and derived/<run_id>/")
    ap.add_argument("--runs-file", type=Path, default=ROOT / "configs/report_runs.yaml")
    ap.add_argument("--pairs", type=Path, default=ROOT / "data/final/pairs.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "results/rationales")
    args = ap.parse_args()

    runs = [m["full"] for m in load_models(args.runs_file)]
    photos = difficulty.load_runs(args.results_root, runs)
    feats = features(args.pairs)
    tables = [grouped(photos, feats, "all")]
    for fam in FAMILIES:
        fam_photos = photos[photos["run"].str.contains(fam)]
        if len(fam_photos):
            tables.append(grouped(fam_photos, feats, fam))
    table = pd.concat(tables, ignore_index=True)

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "rationale_groups.csv", index=False)

    print(f"{len(runs)} runs, {len(feats)} photos with an accepted rationale")
    show = table[table["metric"].isin(["fc_err", "wrong_blind", "wrong_seen"])]
    for models in ("all", *FAMILIES):
        print(f"--- models: {models}")
        for (grouping, group), r in show[show["models"] == models].groupby(
                ["grouping", "group"], sort=False):
            cells = "  ".join(f"{m}={v * 100:4.1f} [{lo * 100:.1f},{hi * 100:.1f}]"
                              for m, v, lo, hi in r[["metric", "value", "ci_low",
                                                     "ci_high"]].itertuples(index=False))
            print(f"  {grouping:10s} {group:22s} n={int(r['n_units'].iloc[0]):3d}  {cells}")
    print(f"wrote {args.out}/rationale_groups.csv")


if __name__ == "__main__":
    main()
