"""Why do some pairs fail? Per-photo outcomes of the report runs, pair features, bootstrap.

Offline only: reads the results archive (README, "Results archive") and data/final/pairs.jsonl.
Answers come from <root>/derived/<run_id>/answers.jsonl, the ones the report tables use; the
confidence s = log P(True) - log P(False) comes from the log-probs stored in
<root>/runs/<run_id>/results.jsonl (both joined by benchmark.report.load_run).

For each pair and each of its two photos X (Y is the other photo), from one run:

  own       answer to X's own statement on X                       (role AA on A, BB on B)
  other     answer to Y's statement on X, the counterfactual one   (role AB on A, BA on B)
  fc_ok     forced choice right on X in both option orders
  rank_ok   log P(True) - log P(False) higher for X's own statement than for Y's, on X

and the per-photo values (0/1) averaged by the analyses:

  fc_err       not fc_ok
  rank_fail    not rank_ok
  wrong_acc    other == T: the counterfactual statement is accepted
  wrong_blind  wrong_acc and not fc_ok   ("can't tell the two photos apart")
  wrong_seen   wrong_acc and fc_ok       ("sees the difference, still says True")
  tf_photo     own == T and other == F   (both yes/no answers about X right)

Pair features come from the annotations: the rationales (visual cues) of each photo, whether a
majority of annotators accepted them, and whether a cue is text, a script or a logo (keyword
rule TEXT_CUE, checked by hand on a random sample of matches).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.report import load_run

PHOTO_METRICS = ["fc_err", "rank_fail", "wrong_acc", "wrong_blind", "wrong_seen", "tf_photo"]
_OWN = {"A": "AA", "B": "BB"}
_OTHER = {"A": "AB", "B": "BA"}

TEXT_CUE = re.compile(
    r"\b(text|script|sign|signage|logo|lettering|letters|inscription|label|writing|written|"
    r"characters|word|words|brand|emblem|calligraph\w*|arabic|cyrillic|chinese|hangul|kanji|"
    r"latin)\b",
    re.IGNORECASE,
)


def load_items(root: Path, run_id: str) -> pd.DataFrame:
    """Every planned item of a run in the results archive at root, with its answer (parsed) and
    its confidence s = log P(True) - log P(False) (NaN without log-probs). Items without a valid
    result are dropped."""
    root = Path(root)
    items = load_run(root / "runs" / run_id,
                     answers_path=root / "derived" / run_id / "answers.jsonl")
    items = items[items["error"].isna()].copy()
    items["s"] = items["logprob_true"].astype(float) - items["logprob_false"].astype(float)
    return items


def photo_outcomes(items: pd.DataFrame, tf_prompt: str = "tf_v1", fc_prompt: str = "fc_v1"
                   ) -> pd.DataFrame:
    """One row per (pair_id, photo) of one run (items from load_items), with own/other answers
    and PHOTO_METRICS.

    Raises KeyError if an item of the grid has no valid result (the run is incomplete).
    """
    tf_items = items[(items["condition"] == "tf") & (items["prompt_id"] == tf_prompt)]
    fc_items = items[(items["condition"] == "fc") & (items["prompt_id"] == fc_prompt)]
    tf = {(r.pair_id, r.role): (r.parsed, r.s) for r in tf_items.itertuples()}
    fc = {(r.pair_id, r.role, r.order): r.parsed == r.gold for r in fc_items.itertuples()}
    rows = []
    for pid in sorted({k[0] for k in tf}):
        for x in "AB":
            (own, s_own), (other, s_other) = tf[(pid, _OWN[x])], tf[(pid, _OTHER[x])]
            fc_ok = fc[(pid, x, "AB")] and fc[(pid, x, "BA")]
            wrong = other == "T"
            rows.append({
                "pair_id": pid, "photo": x, "own": own, "other": other,
                "fc_err": float(not fc_ok), "rank_fail": float(not s_own > s_other),
                "wrong_acc": float(wrong), "wrong_blind": float(wrong and not fc_ok),
                "wrong_seen": float(wrong and fc_ok),
                "tf_photo": float(own == "T" and other == "F"),
            })
    return pd.DataFrame(rows)


def cutoff_accuracy(min_own: np.ndarray, max_other: np.ndarray, cutoffs: Iterable[float]
                    ) -> np.ndarray:
    """Pair accuracy for each cut-off t, answering True iff s > t. A pair is right when both
    own statements are above t and both counterfactual ones are not: max_other <= t < min_own."""
    t = np.asarray(list(cutoffs), dtype=float)[:, None]
    return ((max_other[None, :] <= t) & (t < min_own[None, :])).mean(axis=1)


def cv_cutoff_correct(min_own: np.ndarray, max_other: np.ndarray, folds: int = 5,
                      seed: int = 0, n_cutoffs: int = 400) -> np.ndarray:
    """Per pair 0/1: right with ONE cut-off for the model, chosen on the other folds
    (k-fold cross-validation over pairs, candidates = quantiles of the training scores)."""
    fold = np.random.default_rng(seed).permutation(len(min_own)) % folds
    correct = np.zeros(len(min_own))
    for k in range(folds):
        train, test = fold != k, fold == k
        cands = np.unique(np.quantile(np.concatenate([min_own[train], max_other[train]]),
                                      np.linspace(0, 1, n_cutoffs)))
        best = cands[np.argmax(cutoff_accuracy(min_own[train], max_other[train], cands))]
        correct[test] = (max_other[test] <= best) & (best < min_own[test])
    return correct


def load_runs(root: Path, run_ids: Iterable[str], **kwargs) -> pd.DataFrame:
    """photo_outcomes of several runs of the results archive, with a `run` column (run id)."""
    frames = [photo_outcomes(load_items(root, r), **kwargs).assign(run=r) for r in run_ids]
    if not frames:
        raise ValueError("no runs")
    return pd.concat(frames, ignore_index=True)


def per_pair(photos: pd.DataFrame) -> pd.DataFrame:
    """Pair-level values per run: means over the two photos, except rank_fail (fails if either
    photo fails, i.e. 1 - score discrimination) and tf_pair (all four yes/no answers right)."""
    g = photos.groupby(["run", "pair_id"])
    out = g[["fc_err", "wrong_acc", "wrong_blind", "wrong_seen"]].mean()
    out["rank_fail"] = g["rank_fail"].max()
    out["tf_pair"] = g["tf_photo"].min()
    return out.reset_index()


def mean_over_runs(df: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    """Average each unit (keys) over runs, every run weighing the same."""
    return df.groupby(keys, as_index=False)[cols].mean()


def cluster_bootstrap(df: pd.DataFrame, group: str, cols: list[str], cluster: str = "pair_id",
                      n: int = 1000, seed: int = 0, alpha: float = 0.05) -> pd.DataFrame:
    """Mean of each col per group, with a percentile bootstrap CI that resamples clusters
    (pairs), so the two photos of a pair are never treated as independent.

    Returns one row per (group, col): group, metric, n_units, n_clusters, value, ci_low, ci_high.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for g, sub in df.groupby(group, sort=True):
        by_cluster = sub.groupby(cluster)[cols]
        sums, counts = by_cluster.sum().to_numpy(), by_cluster.size().to_numpy()
        draws = rng.integers(0, len(counts), size=(n, len(counts)))
        boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
        lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2], axis=0)
        means = sums.sum(axis=0) / counts.sum()
        for j, col in enumerate(cols):
            rows.append({group: g, "metric": col, "n_units": int(counts.sum()),
                         "n_clusters": len(counts), "value": float(means[j]),
                         "ci_low": float(lo[j]), "ci_high": float(hi[j])})
    return pd.DataFrame(rows)


def spearman(x, y) -> float:
    """Spearman correlation: the Pearson correlation of the average ranks (ties share a rank)."""
    rx = pd.Series(np.asarray(x, dtype=float)).rank().to_numpy()
    ry = pd.Series(np.asarray(y, dtype=float)).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def correlation_test(df: pd.DataFrame, x: str, y: str, cluster: str = "pair_id",
                     n_boot: int = 1000, n_perm: int = 10000, seed: int = 0,
                     alpha: float = 0.05) -> dict:
    """Spearman rho between columns x and y, with a percentile bootstrap CI that resamples
    clusters (pairs) and a two-sided permutation p-value.

    The permutation shuffles x between clusters of the same size, keeping each cluster's rows
    together (the two photos of a pair move as one block), so it never treats the photos of a
    pair as independent. p = (1 + #{|rho_perm| >= |rho|}) / (1 + n_perm).
    """
    rng = np.random.default_rng(seed)
    df = df[[cluster, x, y]].dropna().sort_values(cluster, kind="stable")
    rho = spearman(df[x], df[y])
    groups = [g for _, g in df.groupby(cluster, sort=False)]
    xs = [g[x].to_numpy(dtype=float) for g in groups]
    ys = [g[y].to_numpy(dtype=float) for g in groups]

    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(groups), size=len(groups))
        boot[b] = spearman(np.concatenate([xs[i] for i in idx]),
                           np.concatenate([ys[i] for i in idx]))
    lo, hi = np.nanquantile(boot, [alpha / 2, 1 - alpha / 2])

    x_all, y_all = np.concatenate(xs), np.concatenate(ys)
    ry = pd.Series(y_all).rank().to_numpy()
    pos = np.cumsum([0] + [len(v) for v in xs])
    blocks: dict[int, list[np.ndarray]] = {}  # cluster size -> row positions of each cluster
    for i, v in enumerate(xs):
        blocks.setdefault(len(v), []).append(np.arange(pos[i], pos[i + 1]))
    blocks_arr = [np.vstack(b) for b in blocks.values()]
    hits = 0
    for _ in range(n_perm):
        x_perm = np.empty(len(y_all))
        for rows in blocks_arr:
            x_perm[rows.ravel()] = x_all[rows[rng.permutation(len(rows))].ravel()]
        rx = pd.Series(x_perm).rank().to_numpy()
        hits += abs(np.corrcoef(rx, ry)[0, 1]) >= abs(rho) - 1e-12
    return {"x": x, "y": y, "n_rows": len(df), "n_clusters": len(groups), "rho": rho,
            "ci_low": float(lo), "ci_high": float(hi), "p": (1 + hits) / (1 + n_perm)}


def cue_features(pair: dict, photo: str) -> dict:
    """Annotation features of one photo: number of cues, smallest box (share of the photo;
    boxes are 0-1000 coordinates of the original image), text cue, rationale accepted."""
    cues = pair[f"rationale_{photo}"] or []
    boxes = pair[f"rationale_boxes_{photo}"] or []
    areas = [max(0, b[2] - b[0]) * max(0, b[3] - b[1]) / 1e6 for b in boxes]
    return {
        "pair_id": pair["pair_id"], "photo": photo, "n_cues": len(cues),
        "min_box": min(areas) if areas else np.nan,
        "text_cue": any(TEXT_CUE.search(c) for c in cues),
        "rationale_valid": bool(pair[f"rationale_valid_{photo}"]),
    }
