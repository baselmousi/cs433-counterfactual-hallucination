"""What the heatmaps say about a run: images passing for both cultures, agreement with
the rationale boxes, reliability, the contrastive experiment.

    both_table        is the evidence for the two cultures the same when an image passes for
                      both (the model accepts it with both descriptions)?
    human_agreement   is the evidence inside the rationale boxes? With a control
    prediction        do the heatmaps predict effects they were not built from?
    run_metrics       all of the above and the answers, one row per metric

Works on the files of a run directory (no model), finished or not.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from interpretability.adapters import VisualAdapter
from interpretability.summary import _column, estimate

CONTRASTIVE_FRAC = 0.1  # the size of the group of regions reported for the contrastive mode

# --- the rationale boxes ----------------------------------------------------------------------
# Proposed by a language model together with the rationales; the annotators judged the
# rationales, they did not draw the boxes. (The human_* metric names predate this note.)


@lru_cache(maxsize=4096)
def _frame(path: Path) -> tuple[float, float, float, float] | None:
    """(x0, y0, x1, y1), in [0, 1], of the picture inside a Batch 1 display copy: 1600x1200 with
    grey (236, 236, 236) bars on two opposite sides. None when the bars are not that clear."""
    with Image.open(path) as im:
        x = np.asarray(im.convert("RGB")).astype(int)
    content = np.abs(x - 236).max(-1) > 14
    r, c = np.flatnonzero(content.mean(1) > 0.02), np.flatnonzero(content.mean(0) > 0.02)
    if not len(r) or not len(c):
        return None
    h, w = content.shape
    x0, y0, x1, y1 = c[0] / w, r[0] / h, (c[-1] + 1) / w, (r[-1] + 1) / h
    fills = (x0 < 0.01 and x1 > 0.99) or (y0 < 0.01 and y1 > 0.99)
    centred = abs(x0 - (1 - x1)) < 0.02 and abs(y0 - (1 - y1)) < 0.02
    return (x0, y0, x1, y1) if fills and centred else None


def boxes(pair: dict, side: str, root: Path) -> list[list[float]] | None:
    """The rationale boxes of an image, in 0-1000 coordinates of the image file the
    models see. pairs.jsonl gives them for the original image: for Batch 1 they are moved into
    the display copy's frame. None when there are none or the frame is unclear."""
    raw = pair.get(f"rationale_boxes_{side}")
    source = pair.get(f"image_source_{side}")
    if not raw or source not in ("pilot_original", "labelstudio"):
        return None
    if source == "pilot_original":
        return raw
    path = root / pair[f"image_{side}"]
    frame = _frame(path) if path.exists() else None
    if frame is None:
        return None
    x0, y0, x1, y1 = frame
    return [[1000 * x0 + a * (x1 - x0), 1000 * y0 + b * (y1 - y0),
             1000 * x0 + c * (x1 - x0), 1000 * y0 + d * (y1 - y0)] for a, b, c, d in raw]


def coverage(box_list: list[list[float]], adapter: VisualAdapter, res: int = 200) -> np.ndarray:
    """Fraction of each grid cell covered by the union of boxes [x0, y0, x1, y1] (0-1000)."""
    mask = np.zeros((res, res), dtype=bool)
    for x0, y0, x1, y1 in box_list:
        c0, c1 = sorted((int(round(x0 / 1000 * res)), int(round(x1 / 1000 * res))))
        r0, r1 = sorted((int(round(y0 / 1000 * res)), int(round(y1 / 1000 * res))))
        mask[r0:r1, c0:c1] = True
    cov = np.zeros(adapter.n_tokens)
    for i in range(adapter.n_tokens):
        x0, y0, x1, y1 = adapter.cell_box(i)
        cell = mask[int(round(y0 * res)):int(round(y1 * res)),
                    int(round(x0 * res)):int(round(x1 * res))]
        cov[i] = cell.mean() if cell.size else 0.0
    return cov


# --- reading a run -----------------------------------------------------------------------------


def _tables_only(run_dir: Path) -> bool:
    """A finished run copied without (all of) its per-example files."""
    table = Path(run_dir) / "examples.csv"
    if not table.exists():
        return False
    n = sum(1 for _ in (Path(run_dir) / "examples").glob("*/summary.json"))
    return n < len(pd.read_csv(table, usecols=["example_id"]))


def load_examples(run_dir: Path) -> pd.DataFrame:
    """The analysed examples of a run: from their own files, else from the run's tables."""
    infos = []
    if _tables_only(run_dir):
        e = pd.read_csv(Path(run_dir) / "examples.csv")
        return e[e["status"] == "ok"].reset_index(drop=True)
    for p in sorted((Path(run_dir) / "examples").glob("*/summary.json")):
        info = json.loads(p.read_text(encoding="utf-8"))
        if info.get("status") == "ok":
            infos.append(info)
    return pd.DataFrame(infos)


def _load(run_dir: Path, name: str) -> pd.DataFrame:
    if _tables_only(run_dir):
        path = Path(run_dir) / name
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    parts = [pd.read_csv(p) for p in sorted((Path(run_dir) / "examples").glob(f"*/{name}"))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# --- the analyses ------------------------------------------------------------------------------


def both_table(examples: pd.DataFrame, similarity: dict[str, float]) -> pd.DataFrame:
    """One row per image the model accepts under its own statement: `both` (it also accepts the
    image under the other culture's statement: the image passes for both cultures) and
    `similarity`, the correlation between the image's heatmaps under the two statements
    (summary.same_image_maps)."""
    e = examples
    own = pd.DataFrame({"pair_id": e["pair_id"], "side": e["direction"],
                        "own": _column(e, "si_matching_m_image"),
                        "similarity": e["example_id"].map(similarity)})
    wrong = pd.DataFrame({"pair_id": e["pair_id"],
                          "side": e["direction"].map({"A": "B", "B": "A"}),
                          "wrong": _column(e, "si_other_m_image")})
    t = own.merge(wrong, on=["pair_id", "side"]).dropna()
    t = t[t["own"] > 0]
    return t.assign(both=t["wrong"] > 0)[["pair_id", "side", "both", "similarity"]]


def both_difference(t: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """Mean similarity of images passing for both cultures minus of those passing for their own
    only, with a 95% bootstrap interval over pairs."""
    g = t.groupby(["pair_id", "both"])["similarity"].agg(["sum", "count"]).unstack(
        fill_value=0)
    out = {"value": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_examples": len(t),
           "n_pairs": len(g)}
    if t["both"].nunique() < 2:
        return out
    s, n = (g[k].reindex(columns=[True, False], fill_value=0).to_numpy(float)
            for k in ("sum", "count"))
    draws = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    with np.errstate(invalid="ignore", divide="ignore"):
        means = s[draws].sum(1) / n[draws].sum(1)
    diff = means[:, 0] - means[:, 1]
    total = s.sum(0) / n.sum(0)
    out["value"] = float(total[0] - total[1])
    out["ci_low"], out["ci_high"] = (float(x) for x in np.nanpercentile(diff, [2.5, 97.5]))
    return out


def human_agreement(maps: pd.DataFrame, pairs: dict[str, dict], root: Path) -> pd.DataFrame:
    """For each matching image: the share of its evidence for "True" inside the rationale
    boxes, minus the share of the picture they cover (percentage points; 0 = chance).

    own       its own boxes
    control   the same heatmap with the boxes of the OTHER pairs' images: what any heatmap gets
              from the boxes usually being in the middle
    centre    its own boxes with a heatmap that just points at the middle"""
    items: dict[tuple[int, int], list] = {}
    for eid, g in maps[maps["image_role"] == "matching"].groupby("example_id"):
        pid, side = eid.split("__")[0], eid.split("__")[1][-1]
        b = boxes(pairs[pid], side, root) if pid in pairs else None
        g = g.sort_values("token")
        s = np.clip(g["support_score"].to_numpy(float), 0, None)
        if b and s.sum() > 0:
            grid = (int(g["row"].max()) + 1, int(g["col"].max()) + 1)
            cov = coverage(b, VisualAdapter("", "", *grid, ""))
            items.setdefault(grid, []).append((eid, pid, s / s.sum(), cov))
    rows = []
    for (r, c), group in items.items():
        total = np.sum([cov for *_, cov in group], axis=0)
        by_pair: dict[str, list] = {}
        for _, pid, _, cov in group:
            by_pair.setdefault(pid, []).append(cov)
        y, x = np.divmod(np.arange(r * c), c)
        centre = np.exp(-(((y + 0.5) / r - 0.5) ** 2 + ((x + 0.5) / c - 0.5) ** 2) / 0.125)
        centre /= centre.sum()
        for eid, pid, s, cov in group:
            n = len(group) - len(by_pair[pid])
            other = (total - np.sum(by_pair[pid], axis=0)) / n if n else np.full(r * c, np.nan)
            rows.append({"example_id": eid, "pair_id": pid,
                         "own": 100 * (s @ cov - cov.mean()),
                         "control": 100 * (s @ other - other.mean()),
                         "centre": 100 * (centre @ cov - cov.mean())})
    return pd.DataFrame(rows, columns=["example_id", "pair_id", "own", "control", "centre"])


def prediction(patch: pd.DataFrame) -> float:
    """How well the heatmaps predict the measured effect of changing RANDOM groups of regions
    (chosen without looking at the heatmap), within each image: correlation, 1 = perfectly."""
    if patch.empty:
        return float("nan")
    g = patch[patch["kind"] == "random_group"].copy()
    keys = [k for k in ("example_id", "image_role", "frac") if k in g]
    for col in ("predicted_effect", "patch_effect"):
        g[col] = g[col] - g.groupby(keys)[col].transform("mean")
    if len(g) < 3 or g["predicted_effect"].std() == 0:
        return float("nan")
    return float(g["predicted_effect"].corr(g["patch_effect"]))


def run_metrics(run_dir: Path, pairs: dict[str, dict], root: Path) -> pd.DataFrame:
    """One row per metric of a run: value, 95% interval over pairs, n_examples, n_pairs."""
    from interpretability.summary import margin_category, same_image_maps

    e = load_examples(run_dir)
    if e.empty:
        return pd.DataFrame(columns=["metric", "value", "ci_low", "ci_high", "n_examples"])
    right = _column(e, "si_matching_m_image").fillna(_column(e, "m_clean"))
    other = _column(e, "si_other_m_image").fillna(_column(e, "m_corr"))
    rows: list[dict[str, Any]] = []

    def add(metric, values, pair_ids, stat="mean"):
        rows.append({"metric": metric} | estimate(pd.Series(np.asarray(values, float)),
                                                   pd.Series(list(pair_ids)), stat))

    cats = [margin_category(a, b) for a, b in zip(right, other, strict=True)]
    for name in ("correct", "false_accept", "false_reject", "inverted"):
        add(name, [100.0 * (c == name) for c in cats], e["pair_id"])
    for name, m in (("true_no_image", _column(e, "m_text_only")),
                    ("true_grey", _column(e, "si_matching_m_grey")),
                    ("true_other", other), ("true_right", right)):
        add(name, np.where(np.isfinite(m), 100.0 * (m > 0), np.nan), e["pair_id"])
    area, score = (_column(e, f"si_matching_pad_{k}_frac") for k in ("area", "score"))
    add("padding", score / area, e["pair_id"], "median")

    maps = _load(run_dir, "single_image_tokens.csv")
    if len(maps):
        t = both_table(e, same_image_maps(maps)).dropna()
        for name, flag in (("similarity_both", True), ("similarity_own_only", False)):
            g = t[t["both"] == flag]
            add(name, g["similarity"], g["pair_id"])
        rows.append({"metric": "similarity_difference"} | both_difference(t))
        h = human_agreement(maps, pairs, root)
        for name in ("own", "control", "centre"):
            add(f"human_{name}", h[name], h["pair_id"])
        add("human_beyond_control", h["own"] - h["control"], h["pair_id"])
    p = _load(run_dir, "patching.csv")
    if len(p):  # contrastive: the other image with some regions of the matching image
        p = p.assign(pair_id=p["example_id"].str.split("__").str[0],
                     recovery=100 * pd.to_numeric(p["recovery"], errors="coerce"))
        at = p[np.isclose(pd.to_numeric(p["frac"], errors="coerce"), CONTRASTIVE_FRAC)]
        top = at[at["kind"] == "top_group"].groupby("example_id")[["recovery", "pair_id"]].first()
        rnd = at[at["kind"] == "random_group"].groupby("example_id")["recovery"].mean()
        top = top.join(rnd.rename("random"), how="inner").dropna()
        add("contrastive_top", top["recovery"], top["pair_id"], "median")
        add("contrastive_random", top["random"], top["pair_id"], "median")
        add("contrastive_top_beats_random", 100.0 * (top["recovery"] > top["random"]),
            top["pair_id"])
    rows.append({"metric": "prediction",
                 "value": prediction(_load(run_dir, "single_image_patching.csv")),
                 "n_examples": len(e)})
    return pd.DataFrame(rows)
