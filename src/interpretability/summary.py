"""Dataset-level summary of a white-box run: one number per metric, with a confidence interval.

per_example() turns the run's tables into one row per example (pair x statement); summarize()
takes the mean or median of each column over all examples, and over each dataset part and
behavioural category. 95% intervals are percentile bootstraps over PAIRS (the two statements of
a pair share their images, so they are resampled together).

Behaviour is read from the white-box margins (m > 0: the model answers True), so no Step 2 run
is needed:
    correct       True on the matching image, False on the other
    false_accept  True on both          false_reject  False on both
    inverted      False on the matching image, True on the other

Contrastive recovery metrics only use examples with |margin gap| >= min_delta (n_examples says
how many).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

N_BOOT = 1000
MODES = {"contrastive": "Contrastive", "matching": "Matching image", "other": "Other image"}


def margin_category(m_matching: float, m_other: float) -> str:
    if not (np.isfinite(m_matching) and np.isfinite(m_other)):
        return "unparsed"
    return {(True, False): "correct", (True, True): "false_accept",
            (False, False): "false_reject", (False, True): "inverted"}[
        (bool(m_matching > 0), bool(m_other > 0))]


def _column(df: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(df[name], errors="coerce") if name in df else pd.Series(
        np.nan, index=df.index)


def k_column(patch: pd.DataFrame) -> str:
    """Group interventions are keyed by their nominal token fraction (or, in runs made before
    it was recorded, by their token count)."""
    return "frac" if "frac" in patch and patch["frac"].notna().any() else "n_tokens"


def _spearman(g: pd.DataFrame) -> float:
    g = g[g["kind"] != "all"][["predicted_effect", "patch_effect"]].dropna()
    if len(g) < 3 or (g.nunique() < 2).any():
        return float("nan")
    r = g.rank()
    return float(r["predicted_effect"].corr(r["patch_effect"]))


def same_image_maps(tokens: pd.DataFrame) -> dict[str, float]:
    """{example_id: Spearman correlation between the support maps of its matching image under
    its own statement and under the other culture's statement}. Near 1: the model looks at the
    same places whichever culture is claimed (it recognises the object); low: the evidence it
    uses depends on the culture."""
    out = {}
    for _, g in tokens.groupby("image"):
        m, o = (g[g["image_role"] == r].set_index("token")["support_score"].rank()
                for r in ("matching", "other"))
        if len(m) and len(m) == len(o) and m.index.is_unique and o.index.is_unique:
            eid = g.loc[g["image_role"] == "matching", "example_id"].iloc[0]
            out[eid] = float(m.corr(o))
    return out


def per_example(examples: pd.DataFrame, patch: pd.DataFrame, si_patch: pd.DataFrame
                ) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """(one row per analysed example, the metrics: column, label, unit, stat, mode, k)."""
    ex = examples[examples["status"] == "ok"].reset_index(drop=True)
    df = ex[["example_id", "pair_id"]].copy()
    df["set"] = ex["set"] if "set" in ex else "all"
    df["m_text_only"] = _column(ex, "m_text_only")
    df["m_grey"] = _column(ex, "si_matching_m_grey")
    df["m_matching"] = _column(ex, "m_clean").fillna(_column(ex, "si_matching_m_image"))
    df["m_other"] = _column(ex, "m_corr").fillna(_column(ex, "si_other_m_image"))
    df["gap"] = df["m_matching"] - df["m_other"]
    df["category"] = [margin_category(a, b) for a, b in zip(df["m_matching"], df["m_other"],
                                                            strict=True)]
    metrics: list[dict[str, Any]] = []

    def add(col, label, unit, stat, values, mode="", k=np.nan):
        df[col] = values
        metrics.append({"metric": col, "label": label, "unit": unit, "stat": stat, "mode": mode,
                        "k": k})

    def rate(cond, *needs):
        ok = np.logical_and.reduce([np.isfinite(df[c]) for c in needs])
        return np.where(ok, 100.0 * cond, np.nan)

    for cat, label in (("correct", "both answers right"), ("false_accept", "accepts both"),
                       ("false_reject", "rejects both"), ("inverted", "both answers wrong")):
        add(cat, label, "%", "mean", rate(df["category"] == cat, "m_matching", "m_other"))
    add("prefers_matching", "matching image favoured", "%", "mean", rate(df["gap"] > 0, "gap"))
    add("large_gap", "matching image favoured by at least 1 nat", "%", "mean",
        rate(df["gap"] >= 1, "gap"))
    add("true_without_image", "answers True without any image", "%", "mean",
        rate(df["m_text_only"] > 0, "m_text_only"))
    add("true_on_grey", "answers True on a grey image", "%", "mean",
        rate(df["m_grey"] > 0, "m_grey"))
    add("gap", "margin gap, matching - other", "nats", "median", df["gap"])
    for role in ("matching", "other"):
        add(f"image_effect_{role}", f"effect of the {role} image vs reference", "nats", "median",
            _column(ex, f"si_{role}_image_effect"))

    parts = {"contrastive": (patch, "recovery")}
    for role in ("matching", "other"):
        sub = si_patch[si_patch["image_role"] == role] if len(si_patch) else si_patch
        parts[role] = (sub, "patch_effect")
    n50 = {"contrastive": "n50_frac", "matching": "si_matching_n50_frac",
           "other": "si_other_n50_frac"}
    boxes = {"contrastive": ("pos_attr_in_rationale_frac", "rationale_area_frac")} | {
        r: (f"si_{r}_evidence_in_own_boxes_frac", f"si_{r}_own_box_area_frac")
        for r in ("matching", "other")}
    none = pd.Series(dtype=float)
    for mode, (p, col) in parts.items():
        if p.empty:
            continue
        key = k_column(p)
        groups = p[p["kind"].isin(["top_group", "random_group"])]
        tab = groups.pivot_table(index="example_id", columns=["kind", key], values=col)
        for k in sorted(groups[key].dropna().unique()):
            at = f"{100 * k:.3g}% of image" if key == "frac" else f"{int(k)} regions"
            contrast = mode == "contrastive"
            top, rnd = ((100 if contrast else 1) * df["example_id"].map(
                            tab[(kind, k)] if (kind, k) in tab else none)
                        for kind in ("top_group", "random_group"))
            what = "gap recovered" if contrast else "margin change without the"
            unit = "%" if contrast else "nats"
            name = f"{mode}_{k:.4g}"
            add(f"{name}_top", f"{what} top {at}", unit, "median", top, mode, k)
            add(f"{name}_random", f"{what} random {at}", unit, "median", rnd, mode, k)
            add(f"{name}_top_beats_random", f"top beats random, {at}", "%", "mean",
                np.where(top.notna() & rnd.notna(),
                         100.0 * ((top > rnd) if contrast else (top < rnd)), np.nan), mode, k)
        add(f"{mode}_spearman", "predicted vs measured effect, Spearman", "", "median",
            df["example_id"].map({e: _spearman(g) for e, g in p.groupby("example_id")}), mode)
        add(f"{mode}_n50", "regions holding half of the score", "% of image", "median",
            100 * _column(ex, n50[mode]), mode)
        a, b = boxes[mode]
        add(f"{mode}_box_excess", "score in rationale boxes, above chance", "% points",
            "median", 100 * (_column(ex, a) - _column(ex, b)), mode)
        pre = "" if mode == "contrastive" else f"si_{mode}_"
        add(f"{mode}_padding", "score density on blank padding (1 = same as elsewhere)",
            "x chance", "median",
            _column(ex, f"{pre}pad_score_frac") / _column(ex, f"{pre}pad_area_frac"), mode)
        add(f"{mode}_completeness", "share of the margin change the scores account for",
            "", "median", _column(ex, f"{pre}completeness"), mode)
    add("same_image_map_corr", "one image, its two statements: correlation of the maps", "",
        "median", _column(ex, "same_image_map_corr"))
    return df.copy(), metrics


def estimate(values: pd.Series, pair_ids: pd.Series, stat: str, n_boot: int = N_BOOT,
             seed: int = 0) -> dict[str, float]:
    """Mean or median with a 95% percentile bootstrap interval over pairs."""
    ok = np.isfinite(values.to_numpy(float))
    v, pairs = values.to_numpy(float)[ok], pair_ids.to_numpy()[ok]
    out = {"value": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_examples": len(v),
           "n_pairs": len(set(pairs))}
    if not len(v):
        return out
    fn = {"mean": np.nanmean, "median": np.nanmedian}[stat]
    out["value"] = float(fn(v))
    if out["n_pairs"] > 1:
        codes = pd.factorize(pairs)[0]
        slot = pd.Series(codes).groupby(codes).cumcount().to_numpy()
        table = np.full((codes.max() + 1, slot.max() + 1), np.nan)  # pair x statement
        table[codes, slot] = v
        draws = np.random.default_rng(seed).integers(0, len(table), (n_boot, len(table)))
        stats = fn(table[draws].reshape(n_boot, -1), axis=1)
        out["ci_low"], out["ci_high"] = (float(q) for q in np.percentile(stats, [2.5, 97.5]))
    return out


def summarize(df: pd.DataFrame, metrics: list[dict[str, Any]], n_boot: int = N_BOOT
              ) -> pd.DataFrame:
    """One row per group x metric. Groups: all, each dataset part, each category."""
    groups = [("all", df)]
    if df["set"].nunique() > 1:
        groups += [(f"set:{s}", g) for s, g in df.groupby("set")]
    groups += [(f"category:{c}", g) for c, g in df.groupby("category")]
    return pd.DataFrame([{"group": name} | m | estimate(g[m["metric"]], g["pair_id"], m["stat"],
                                                        n_boot)
                         for name, g in groups for m in metrics])


def timing(examples: pd.DataFrame, n_interventions: int, load_seconds: float | None = None
           ) -> dict[str, Any]:
    """How long the run took, to plan other runs."""
    s = _column(examples, "seconds").dropna()
    out: dict[str, Any] = {"examples_timed": len(s), "load_seconds": load_seconds}
    if len(s):
        out |= {"seconds_per_example_median": float(s.median()),
                "seconds_per_example_mean": float(s.mean()),
                "total_hours": float(s.sum() / 3600)}
    p = _column(examples, "patch_seconds").dropna()
    if len(p) and n_interventions:
        out["seconds_per_forward_pass"] = float(p.median() / n_interventions)
    gb = _column(examples, "peak_gpu_gb").dropna()
    if len(gb):
        out["peak_gpu_gb"] = float(gb.max())
    return out


def headline(table: pd.DataFrame) -> list[str]:
    """The metrics of the whole dataset as text lines."""
    rows = table[(table["group"] == "all") & table["value"].notna()]
    out = []
    for r in rows.itertuples():
        mode = f"[{MODES[r.mode]}] " if isinstance(r.mode, str) and r.mode else ""
        unit = f" {r.unit}" if isinstance(r.unit, str) and r.unit else ""
        ci = f"  [{r.ci_low:.3g}, {r.ci_high:.3g}]" if np.isfinite(r.ci_low) else ""
        out.append(f"{mode}{r.label}: {r.value:.3g}{unit}{ci}  (n={r.n_examples})")
    return out
