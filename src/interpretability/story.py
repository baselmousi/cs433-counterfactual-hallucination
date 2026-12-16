"""Figures for readers who do not know the project: one plain question each, no jargon.

Colours mean the same everywhere: blue = right, orange = wrong / the other culture, grey = a
comparison. Heatmaps: red pushes the answer towards "True", blue towards "False".
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from interpretability import viz

plt = viz.plt
RIGHT, FOOLED, GREY, DARK = "#257de0", "#f47230", "#b5b5b5", "#6f6f6f"
INK, SOFT = "#191919", "#666666"
METHOD_NAMES = {"blur": "Blurring parts of the image", "atp": "Attribution Patching"}
METHOD_COLORS = {"blur": "#00b894", "atp": "#6a4ce2"}
NAMES = {"qwen2_5_vl": "Qwen2.5-VL", "qwen3_vl": "Qwen3-VL", "gemma3": "Gemma 3",
         "internvl3_5": "InternVL3.5", "smolvlm": "SmolVLM"}
CASES = [("correct", "Right on both images", RIGHT),
         ("false_accept", "Fooled: accepts both", FOOLED),
         ("false_reject", "Rejects both", GREY), ("inverted", "Wrong on both", DARK)]
IMAGES = [("true_right", "Right image", RIGHT, "o"),
          ("true_other", "Other culture's image", FOOLED, "o"),
          ("true_grey", "Blank grey image", DARK, "s"), ("true_no_image", "No image", GREY, "D")]


def model_name(key: str) -> str:
    """qwen2_5_vl_7b -> Qwen2.5-VL 7B"""
    for prefix in sorted(NAMES, key=len, reverse=True):
        if key.startswith(prefix):
            size = key.removeprefix(prefix).strip("_").replace("_a3b", "").upper()
            return f"{NAMES[prefix]} {size}".strip()
    return key


def _titles(fig, title: str, subtitle: str = ""):
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.14 / h, title, fontsize=16, weight="bold", color=INK, ha="left",
             va="top")
    if subtitle:
        fig.text(0.01, 1 - 0.5 / h, subtitle, fontsize=11.5, color=SOFT, ha="left", va="top")
    top = 1 - (0.8 if subtitle else 0.5) / h
    if fig.get_layout_engine():
        fig.get_layout_engine().set(rect=(0, 0, 1, top))


def _clean(ax, grid: str | None = "x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, labelsize=11)
    if grid:
        ax.grid(axis=grid, color="#ececec")
        ax.set_axisbelow(True)


def _models_axis(ax, models: list[str]):
    ax.set_yticks(range(len(models)), [model_name(m) for m in models], fontsize=12)
    ax.set_ylim(len(models) - 0.4, -0.6)


def _bottom_legend(fig, handles, ncol=4):
    fig.legend(handles=handles, loc="outside lower left", ncol=ncol, frameon=False, fontsize=11)


def _get(table: pd.DataFrame, models: list[str], metric: str, method: str | None = None
         ) -> pd.DataFrame:
    t = table[table["metric"] == metric]
    if method:
        t = t[t["method"] == method]
    return t.drop_duplicates("model").set_index("model").reindex(models)


def _dots(ax, rows: pd.DataFrame, y, color, marker="o", hollow=False, size=10):
    v = rows["value"].to_numpy(float)
    if {"ci_low", "ci_high"} <= set(rows):
        lo, hi = (rows[c].fillna(rows["value"]).to_numpy(float) for c in ("ci_low", "ci_high"))
        ax.hlines(y, lo, hi, color=color, lw=2, alpha=0.45)
    ax.plot(v, y, marker, ms=size, color=color, mfc="white" if hollow else color, mew=1.8,
            ls="none", zorder=3)


def _figsize(n: int, width: float = 10.5) -> tuple[float, float]:
    return width, 2.5 + 0.5 * max(n, 3)


# --- comparing models --------------------------------------------------------------------------


def by_score(table: pd.DataFrame) -> list[str]:
    """Models, best first."""
    t = table[table["metric"] == "correct"].drop_duplicates("model")
    return t.sort_values("value", ascending=False)["model"].tolist()


def plot_answers(table: pd.DataFrame, path: Path) -> Path:
    models = by_score(table)
    fig, ax = plt.subplots(figsize=_figsize(len(models)), layout="constrained")
    left = np.zeros(len(models))
    for metric, _, color in CASES:
        v = _get(table, models, metric)["value"].fillna(0).to_numpy()
        ax.barh(range(len(models)), v, left=left, height=0.66, color=color, edgecolor="white",
                linewidth=2)
        for i, x in enumerate(v):
            if x >= 5:
                ax.text(left[i] + x / 2, i, f"{x:.0f}%", ha="center", va="center", fontsize=11,
                        color="white" if color in (RIGHT, DARK) else INK)
        left += v
    _models_axis(ax, models)
    _clean(ax, None)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    ax.set_xlim(0, 100)
    _titles(fig, "Can the models tell the two cultures apart?",
            "Each description is checked against the right image and the other culture's image")
    _bottom_legend(fig, [Patch(color=c, label=lab) for _, lab, c in CASES])
    return viz._save(fig, path)


def plot_true_rates(table: pd.DataFrame, path: Path) -> Path:
    models = by_score(table)
    fig, ax = plt.subplots(figsize=_figsize(len(models)), layout="constrained")
    for metric, _, color, marker in IMAGES:
        r = _get(table, models, metric)
        shift = {"true_grey": -0.14, "true_no_image": 0.14}.get(metric, 0)  # they often coincide
        ax.plot(r["value"], np.arange(len(models)) + shift, marker, ms=11, color=color,
                ls="none", zorder=3, mec="white", mew=1.2)
    _models_axis(ax, models)
    _clean(ax)
    ax.grid(axis="y", color="#f3f3f3")
    ax.set_xlim(-3, 103)
    ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
    ax.set_xlabel("how often the model answers “True”", fontsize=12)
    _titles(fig, "What makes the models answer “True”?",
            "Ideally: always for the right image (blue), never for the others")
    _bottom_legend(fig, [Line2D([], [], marker=m, ls="none", ms=10, color=c, label=lab)
                         for _, lab, c, m in IMAGES])
    return viz._save(fig, path)


SIMILARITY_LABEL = ("correlation between the two evidence maps\n"
                    "(−1 = opposite, 0 = unrelated, 1 = identical)")


def plot_fooled(table: pd.DataFrame, path: Path) -> Path:
    models = by_score(table)
    methods = [m for m in METHOD_NAMES if ((table["method"] == m) & (
        table["metric"] == "similarity_both")).any()]
    fig, axes = plt.subplots(1, max(len(methods), 1), squeeze=False, sharey=True, sharex=True,
                             figsize=_figsize(len(models), 12), layout="constrained")
    for ax, method in zip(axes[0], methods, strict=False):
        a, b = (_get(table, models, f"similarity_{k}", method) for k in ("own_only", "both"))
        y = np.arange(len(models))
        ax.hlines(y, a["value"], b["value"], color="#dddddd", lw=5, zorder=1)
        _dots(ax, a, y, RIGHT)
        _dots(ax, b, y, FOOLED)
        ax.set_title(METHOD_NAMES[method], fontsize=13, color=INK)
        _models_axis(ax, models)
        _clean(ax)
        ax.axvline(0, color=SOFT, lw=1)
        ax.set_xlabel(SIMILARITY_LABEL,
                      fontsize=11.5)
    _titles(fig, "An image that passes for both cultures gets similar evidence for both",
            "One image, tested with both descriptions: does the model rely on the same parts?")
    _bottom_legend(fig, [Line2D([], [], marker="o", ls="none", ms=10, color=c, label=lab)
                         for c, lab in ((RIGHT, "Image accepted only with its own description"),
                                        (FOOLED, "Image accepted with both descriptions"))])
    return viz._save(fig, path)


def plot_human(table: pd.DataFrame, path: Path) -> Path:
    models = by_score(table)
    methods = [m for m in METHOD_NAMES if ((table["method"] == m) & (
        table["metric"] == "human_own")).any()]
    fig, axes = plt.subplots(1, max(len(methods), 1), squeeze=False, sharey=True, sharex=True,
                             figsize=_figsize(len(models), 12), layout="constrained")
    for ax, method in zip(axes[0], methods, strict=False):
        own, control, centre = (_get(table, models, f"human_{k}", method)
                                for k in ("own", "control", "centre"))
        y = np.arange(len(models))
        ax.hlines(y, control["value"], own["value"], color="#dddddd", lw=5, zorder=1)
        ax.plot(control["value"], y, "o", ms=10, mfc="white", mec=DARK, mew=1.8, ls="none",
                zorder=3)
        _dots(ax, own, y, RIGHT)
        ax.axvline(centre["value"].mean(), color=DARK, ls="--", lw=1.3)
        ax.axvline(0, color=SOFT, lw=1)
        ax.set_title(METHOD_NAMES[method], fontsize=13, color=INK)
        _models_axis(ax, models)
        _clean(ax)
        ax.set_xlabel("evidence inside the boxes, above chance  [% points]",
                      fontsize=11.5)
    _titles(fig, "Do the models rely on the features that identify the culture?",
            "Boxes: where a language model located each feature; annotators checked the features")
    _bottom_legend(fig, [
        Line2D([], [], marker="o", ls="none", ms=10, color=RIGHT, label="Model"),
        Line2D([], [], marker="o", ls="none", ms=10, mfc="white", mec=DARK, mew=1.8,
               label="Same model, boxes from other images"),
        Line2D([], [], ls="--", color=DARK, label="Always pointing at the centre")], 3)
    return viz._save(fig, path)


def plot_contrastive(table: pd.DataFrame, path: Path) -> Path:
    models = by_score(table)
    t = table[table["method"] == "atp"]
    fig, ax = plt.subplots(figsize=_figsize(len(models)), layout="constrained")
    y = np.arange(len(models))
    top, rnd = (_get(t, models, f"contrastive_{k}") for k in ("top", "random"))
    ax.hlines(y, rnd["value"], top["value"], color="#dddddd", lw=5, zorder=1)
    _dots(ax, rnd, y, DARK, hollow=True)
    _dots(ax, top, y, RIGHT)
    ax.axvline(0, color=SOFT, lw=1)
    ax.axvline(100, color=SOFT, lw=1, ls=":")
    _models_axis(ax, models)
    _clean(ax)
    ax.set_xlabel("share of the difference between the two images that 10% of the regions "
                  "carry  [%]", fontsize=11.5)
    _titles(fig, "Which parts of the right image make the difference?",
            "The other culture's image, with 10% of its regions taken from the right image "
            "(Attribution Patching)")
    _bottom_legend(fig, [
        Line2D([], [], marker="o", ls="none", ms=10, color=RIGHT,
               label="The 10% that Attribution Patching ranks first"),
        Line2D([], [], marker="o", ls="none", ms=10, mfc="white", mec=DARK, mew=1.8,
               label="10% chosen at random")], 2)
    return viz._save(fig, path)


def plot_trust(table: pd.DataFrame, path: Path) -> Path:
    models = by_score(table)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=_figsize(len(models), 12),
                             layout="constrained")
    for ax, (metric, title, label) in zip(axes, (
            ("prediction", "Do they predict what changes the answer?",
             "0 = not at all, 1 = perfectly"),
            ("padding", "Do they ignore blank areas?",
             "0 = ignores them, 1 = treats them like the picture")), strict=True):
        for method, color in METHOD_COLORS.items():
            r = _get(table, models, metric, method)
            shift = -0.12 if method == "blur" else 0.12
            ax.plot(r["value"], np.arange(len(models)) + shift, "o", ms=11, color=color,
                    ls="none", zorder=3, mec="white", mew=1.2)
        _models_axis(ax, models)
        _clean(ax)
        ax.grid(axis="y", color="#f3f3f3")
        ax.set_title(title, fontsize=13, color=INK)
        ax.set_xlabel(label, fontsize=11.5)
        ax.set_xlim(-0.05, 1.05)
    _titles(fig, "Can the heatmaps be trusted?",
            "Left: further right is better. Right: further left is better")
    _bottom_legend(fig, [Line2D([], [], marker="o", ls="none", ms=10, color=c,
                                label=METHOD_NAMES[m]) for m, c in METHOD_COLORS.items()])
    return viz._save(fig, path)


def plot_test(pair: dict, root: Path, path: Path) -> Path:
    """The experiment itself, on one pair."""
    from PIL import Image

    fig = plt.figure(figsize=(11, 6.1))
    for left, side in ((0.01, "A"), (0.51, "B")):
        ax = fig.add_axes((left, 0.17, 0.48, 0.67))
        with Image.open(root / pair[f"image_{side}"]) as im:
            ax.imshow(np.asarray(im.convert("RGB").resize((600, 450))))
        ax.axis("off")
        for k, s in enumerate("AB"):
            good = s == side
            ax.text(0, -0.07 - 0.09 * k, f"“{pair[f'statement_{s}']}”", transform=ax.transAxes,
                    fontsize=11.5, color=INK, va="center", clip_on=False)
            ax.text(1, -0.07 - 0.09 * k, "True" if good else "False", transform=ax.transAxes,
                    fontsize=12.5, weight="bold", color=RIGHT if good else SOFT, ha="right",
                    va="center", clip_on=False)
    _titles(fig, "The test: does the model know which culture it is looking at?",
            "It sees one image and one description at a time. These are the right answers")
    return viz._save(fig, path)


# --- one model ---------------------------------------------------------------------------------


def run_title(name: str) -> str:
    """full_blur_qwen3_vl_8b -> Qwen3-VL 8B: blurring parts of the image"""
    for method, text in METHOD_NAMES.items():
        if f"_{method}_" in name:
            return f"{model_name(name.split(f'_{method}_', 1)[1])}  ({text.lower()})"
    return name


def plot_run(metrics: pd.DataFrame, name: str, n: int, path: Path) -> Path:
    """One model's results on one page."""
    m = metrics.set_index("metric").reindex(
        [k for k, *_ in CASES] + [k for k, *_ in IMAGES]
        + ["similarity_own_only", "similarity_both", "human_own", "human_control"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")

    def bars(ax, keys, labels, colors, fmt, title, xlabel, limits=None):
        r = m.loc[keys]
        v = r["value"].to_numpy(float)
        y = np.arange(len(keys))
        ax.barh(y, np.nan_to_num(v), height=0.55, color=colors)
        lo, hi = (r[c].fillna(r["value"]).to_numpy(float) for c in ("ci_low", "ci_high"))
        ax.hlines(y, lo, hi, color=INK, lw=1.4)
        for i, x in enumerate(v):
            if np.isfinite(x):
                ax.annotate(fmt.format(x), (max(hi[i], x, 0), i), xytext=(8, 0), va="center",
                            textcoords="offset points", fontsize=12)
            else:
                ax.annotate("no data", (0, i), xytext=(8, 0), va="center", color=SOFT,
                            textcoords="offset points", fontsize=11)
        ax.set_yticks(y, labels, fontsize=12)
        ax.set_ylim(len(keys) - 0.4, -0.6)
        _clean(ax)
        ax.axvline(0, color=SOFT, lw=1)
        ax.set_xlim(*(limits or (min(0, np.nanmin([0, *lo]) * 1.15),
                                 max(1e-3, np.nanmax([0, *hi])) * 1.25)))
        ax.set_title(title, fontsize=14, loc="left", color=INK)
        ax.set_xlabel(xlabel, fontsize=11.5)

    bars(axes[0][0], [k for k, *_ in CASES], [lab for _, lab, _ in CASES],
         [c for *_, c in CASES], "{:.0f}%", "Can it tell the two cultures apart?",
         "share of the descriptions  [%]", (0, 112))
    bars(axes[0][1], [k for k, *_ in IMAGES], [lab for _, lab, *_ in IMAGES],
         [c for *_, c, _ in IMAGES], "{:.0f}%", "What makes it answer “True”?",
         "how often it answers “True”  [%]", (0, 112))
    bars(axes[1][0], ["similarity_own_only", "similarity_both"],
         ["Image accepted only with\nits own description",
          "Image accepted with\nboth descriptions"],
         [RIGHT, FOOLED],
         "{:.2f}", "One image, two descriptions: same evidence?",
         SIMILARITY_LABEL)
    bars(axes[1][1], ["human_own", "human_control"],
         ["This image's\nboxes", "Boxes from\nother images"], [RIGHT, GREY],
         "{:+.1f}", "Does it rely on the culture's features?",
         "evidence inside the boxes, above chance  [% points]")
    _titles(fig, run_title(name), f"{n} descriptions tested")
    return viz._save(fig, path)


# --- one example -------------------------------------------------------------------------------


def verdict(m: float, truth: bool) -> tuple[str, str]:
    """('The model says “True” (98% sure): wrong', colour)"""
    p = 1 / (1 + np.exp(-np.clip(m, -50, 50)))
    said, sure = (True, p) if m > 0 else (False, 1 - p)
    text = "over 99%" if sure > 0.99 else f"{100 * sure:.0f}%"
    ok = said == truth
    return (f"The model says “{said}” ({text} sure): {'right' if ok else 'WRONG'}",
            RIGHT if ok else FOOLED)


def _picture(path: Path, width: int = 640) -> np.ndarray:
    """The image in its own proportions (heatmap cells are fractions of it, so they fit)."""
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((width, round(width * im.height / im.width))))


def plot_example(path: Path, root: Path, info: dict[str, Any], pair: dict, maps: dict[str, dict],
                 model: str) -> Path:
    """One statement, its two images, and which parts of each push the answer.
    maps: role -> {values, adapter, side, m, boxes}."""
    roles = [r for r in ("matching", "other") if r in maps]
    vmax = viz._map_vmax(*[maps[r]["values"] for r in roles])
    imgs = {r: _picture(root / pair[f"image_{maps[r]['side']}"]) for r in roles}
    ratios = [min(i.shape[0] / i.shape[1], 1.0) for i in imgs.values()]  # 5.3 in wide, at most
    fig, axes = plt.subplots(len(roles), 2, squeeze=False, layout="constrained",
                             gridspec_kw={"height_ratios": [5.3 * x + 0.75 for x in ratios]},
                             figsize=(11.5, 5.3 * sum(ratios) + 0.75 * len(roles) + 2.3))
    any_box = False
    for row, role in zip(axes, roles, strict=True):
        s = maps[role]
        img = imgs[role]
        title = "The right image" if role == "matching" else "The other culture's image"
        text, color = verdict(s["m"], role == "matching")
        viz._image_panel(row[0], img, "", s["boxes"], "lime")
        any_box |= bool(s["boxes"])
        row[0].set_title(title, fontsize=13.5, weight="bold", loc="left", pad=26)
        row[0].text(0, 1.02, text, transform=row[0].transAxes, fontsize=11.5, color=INK,
                    va="bottom", bbox={"fc": "none", "ec": "none", "pad": 0})
        for sp in row[0].spines.values():
            sp.set_color(color)
            sp.set_linewidth(4)
        viz._map_panel(row[1], img, s["values"], s["adapter"], vmax, [], "")
        row[1].set_title("What pushes the answer", fontsize=13.5, weight="bold", loc="left", pad=26)
    sm = plt.cm.ScalarMappable(norm=viz.TwoSlopeNorm(0, -vmax, vmax), cmap=viz.CMAP)
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", shrink=0.6, aspect=40,
                      extend="both")
    cb.set_ticks([-vmax, 0, vmax], labels=["pushes towards “False”", "no effect",
                                           "pushes towards “True”"])
    cb.ax.tick_params(labelsize=12, length=0)
    _titles(fig, f"“{info['statement']}”",
            model_name(model))
    handles = [Patch(fc="none", ec=RIGHT, lw=3, label="Model is right"),
               Patch(fc="none", ec=FOOLED, lw=3, label="Model is wrong")]
    if any_box:
        handles.append(Patch(fc="none", ec="lime", ls="--", lw=2,
                             label="Feature that identifies the culture"))
    _bottom_legend(fig, handles, 3)
    return viz._save(fig, path)
