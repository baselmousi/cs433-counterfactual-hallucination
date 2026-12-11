"""Compare white-box runs across models and methods: one table and one figure.

Reads results/whitebox/compare_<method>_<model>/ (configs compare_blur.yaml, compare_atp.yaml) and
writes comparison.csv and comparison.png next to them. Runs that are unfinished are used as far
as they got (their summary.csv is rebuilt with run_whitebox.py --summary).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from interpretability import viz
from interpretability.summary import estimate

METHODS = {"blur": ("Blur regions", "#2ca02c"), "atp": ("Attribution Patching", "#ff7f0e")}
# metric of summary.csv -> (panel title, axis label, reference line)
PANELS = {
    "correct": ("Both answers right", "examples  [%]", None),
    "matching_padding": ("Score wasted on blank padding", "1 = chance, 0 = ideal", 1.0),
    "matching_box_excess": ("Agreement with human evidence", "above chance  [% points]", 0.0),
    "agreement": ("Do the two methods agree?", "correlation of their maps", 0.0),
    "same_image_map_corr": ("Same evidence for both cultures?", "correlation of the two maps",
                            0.0),
    "matching_n50": ("How spread out is the evidence?", "image holding half of it  [%]", None),
}


def find_runs(root: Path) -> dict[tuple[str, str], Path]:
    """{(model, method): run directory}."""
    out = {}
    for method in METHODS:
        for d in sorted(Path(root).glob(f"compare_{method}_*")):
            if (d / "examples").is_dir():
                out[(d.name.removeprefix(f"compare_{method}_"), method)] = d
    return out


def map_agreement(a: Path, b: Path) -> pd.DataFrame:
    """Per example and image: Spearman correlation between the support maps of two runs of one
    model (same regions)."""
    rows = []
    for d in sorted((a / "examples").iterdir()):
        files = [x / "examples" / d.name / "single_image_tokens.csv" for x in (a, b)]
        if not all(f.exists() for f in files):
            continue
        maps = [pd.read_csv(f).set_index(["image_role", "token"])["support_score"]
                for f in files]
        for role in ("matching", "other"):
            x, y = (m[role] if role in m.index.get_level_values(0) else None for m in maps)
            if x is not None and y is not None and x.index.equals(y.index):
                rows.append({"example_id": d.name, "pair_id": d.name.split("__")[0],
                             "role": role, "spearman": float(x.rank().corr(y.rank()))})
    return pd.DataFrame(rows, columns=["example_id", "pair_id", "role", "spearman"])


def comparison(root: Path) -> pd.DataFrame:
    """One row per model x method x metric, with a 95% interval over pairs."""
    runs, rows = find_runs(root), []
    for (model, method), d in runs.items():
        if not (d / "summary.csv").exists():
            continue
        s = pd.read_csv(d / "summary.csv")
        for r in s[s["group"] == "all"].to_dict("records"):
            rows.append({"model": model, "method": method} | {k: r[k] for k in (
                "metric", "label", "unit", "value", "ci_low", "ci_high", "n_examples",
                "n_pairs")})
    for model in dict.fromkeys(m for m, _ in runs):
        if all((model, k) in runs for k in METHODS):
            t = map_agreement(runs[(model, "blur")], runs[(model, "atp")])
            if len(t):
                rows.append({"model": model, "method": "both", "metric": "agreement",
                             "label": "correlation of the blur and AtP maps", "unit": ""}
                            | estimate(t["spearman"], t["pair_id"], "median"))
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame, path: Path) -> Path:
    models = list(dict.fromkeys(table["model"]))
    y = {m: i for i, m in enumerate(models)}
    fig, axes = viz.plt.subplots(2, 3, figsize=(17, 2.8 + 0.9 * len(models)), sharey=True,
                                 layout="constrained")
    for ax, (metric, (title, label, ref)) in zip(axes.ravel(), PANELS.items(), strict=True):
        sub = table[(table["metric"] == metric) & table["value"].notna()]
        both = [k for k in METHODS if (sub["method"] == k).any()]
        for k, (color, rows) in enumerate(
                [(METHODS[m][1], sub[sub["method"] == m]) for m in both]
                or [("#555", sub)]):
            pos = np.array([y[m] for m in rows["model"]]) + (
                0 if len(both) < 2 else 0.18 * (2 * k - 1))
            v = rows["value"].to_numpy(float)
            lo, hi = (rows[c].fillna(rows["value"]).to_numpy(float)
                      for c in ("ci_low", "ci_high"))
            ax.errorbar(v, pos, xerr=np.clip([v - lo, hi - v], 0, None), fmt="o", color=color,
                        ms=7, capsize=3, lw=1.8)
        if sub.empty:
            ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes, color="#999")
        elif ref is not None:
            ax.axvline(ref, color="black", ls="--", lw=0.9)
        ax.grid(axis="y", color="#eee")
        ax.set_title(title)
        ax.set_xlabel(label)
        ax.set_yticks(range(len(models)), models)
        ax.set_ylim(len(models) - 0.5, -0.5)
    fig.legend(handles=[viz.Line2D([], [], marker="o", ls="", color=c, label=n)
                        for n, c in METHODS.values()], loc="outside lower center", ncol=2,
               frameon=False)
    return viz._save(fig, path)
