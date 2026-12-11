"""Figures for the white-box run (matplotlib, Agg backend: no display needed).

Conventions used in every figure:

* margin m = LSE(logits of "True" spellings) - LSE(logits of "False" spellings) at the answer
  position, i.e. the log-odds of answering True vs False, in nats. m > 0: the model answers True.
* token maps use ONE colour meaning everywhere: red = this token pushes m up (towards "True"),
  blue = pushes m down (towards "False"), white = no effect. Scales are symmetric around 0 and
  shared by all maps of one figure, in nats of m.
* maps are drawn on the image as the model sees it: squashed to a square (Gemma, SmolVLM) or with
  its aspect ratio (Qwen). A token's cell is a fixed normalised region of the image, so rationale
  boxes (0-1000 coordinates of the original image) can be drawn at the same scale.
  Batch 1 images are framed display copies while their boxes refer to the original image, so
  boxes are drawn (and box statistics computed) for pilot images only.
* black outlined cells: the five tokens ranked highest for the quantity explained
  (contrastive: towards the matching image's margin; single image: in the direction in which
  the image moves m away from the grey image).
* AtP / gradient maps are first-order ESTIMATES; only the patching / ablation panels are causal
  measurements (and only about this hook point).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from interpretability.adapters import VisualAdapter  # noqa: E402
from interpretability.summary import MODES  # noqa: E402
from interpretability.summary import k_column as _k_column  # noqa: E402

DISPLAY = 448
CMAP = "RdBu_r"
M_LABEL = "margin m  [nats]"
DPI = 140
MANY = 40  # more examples than this: individual points and labels give way to distributions
KIND_COLORS = {"top_single": "#d62728", "neg_single": "#1f77b4", "top_group": "#ff7f0e",
               "random_group": "#7f7f7f", "random_single": "#bcbd22", "low_single": "#17becf",
               "all": "#2ca02c"}
KIND_LABELS = {"top_single": "top region", "neg_single": "opposing region",
               "top_group": "top group", "random_group": "random group",
               "random_single": "random region", "low_single": "low-score region",
               "all": "whole image"}
CAT_COLORS = {"correct": "#2ca02c", "false_accept": "#d62728", "false_reject": "#9467bd",
              "inverted": "#8c564b", "unparsed": "#7f7f7f", "unknown": "#1f77b4"}
ROLE_COLORS = {"matching": "#2ca02c", "other": "#d62728"}

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
                     "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.constrained_layout.w_pad": 0.12,
                     "figure.constrained_layout.h_pad": 0.12})


# --- geometry helpers -------------------------------------------------------------------------


def boxes_usable(pair: dict, side: str) -> bool:
    return pair.get(f"image_source_{side}") == "pilot_original" and bool(
        pair.get(f"rationale_boxes_{side}"))


def rationale_coverage(boxes: list[list[float]], adapter: VisualAdapter, res: int = 200
                       ) -> np.ndarray:
    """Fraction of each token cell covered by the union of boxes [x0, y0, x1, y1] (0-1000)."""
    mask = np.zeros((res, res), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        c0, c1 = sorted((int(round(x0 / 1000 * res)), int(round(x1 / 1000 * res))))
        r0, r1 = sorted((int(round(y0 / 1000 * res)), int(round(y1 / 1000 * res))))
        mask[r0:r1, c0:c1] = True
    cov = np.zeros(adapter.n_tokens)
    for i in range(adapter.n_tokens):
        x0, y0, x1, y1 = adapter.cell_box(i)
        r0, r1 = int(round(y0 * res)), int(round(y1 * res))
        c0, c1 = int(round(x0 * res)), int(round(x1 * res))
        cell = mask[r0:r1, c0:c1]
        cov[i] = cell.mean() if cell.size else 0.0
    return cov


def _load(path: Path, adapter: VisualAdapter) -> np.ndarray:
    """The image as the model sees it (a square, or the token grid's aspect ratio)."""
    h = round(DISPLAY * adapter.rows / adapter.cols) if adapter.keep_aspect else DISPLAY
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((DISPLAY, h), Image.BICUBIC))


def _vmax(*arrays) -> float:
    vals = np.concatenate([np.abs(np.asarray(a, dtype=float)).ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    return float(vals.max()) if vals.size and vals.max() > 0 else 1.0


def _map_vmax(*arrays, q: float = 98.0) -> float:
    """Symmetric colour limit for token maps: the q-th percentile of |values|, so one extreme
    token (often a border / 'attention sink' token) does not wash out the rest; values beyond
    it saturate (the colorbar shows arrows)."""
    vals = np.concatenate([np.abs(np.asarray(a, dtype=float)).ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    v = float(np.percentile(vals, q)) if vals.size else 0.0
    return v if v > 0 else _vmax(*arrays)


def _fmt(x: Any, nd: int = 2) -> str:
    try:
        return f"{float(x):+.{nd}f}"
    except (TypeError, ValueError):
        return "n/a"


# --- panels -----------------------------------------------------------------------------------


def _save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def _legend_below(ax, handles=None, ncol=2):
    kw = {"handles": handles} if handles is not None else {}
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=ncol, frameon=False, **kw)


def _frame(ax, title):
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)


def _extent(img) -> tuple[int, int, int, int]:
    return 0, img.shape[1], img.shape[0], 0


def _draw_boxes(ax, img, boxes, color):
    sy, sx = img.shape[0] / 1000, img.shape[1] / 1000
    for x0, y0, x1, y1 in boxes or []:
        ax.add_patch(Rectangle((x0 * sx, y0 * sy), (x1 - x0) * sx, (y1 - y0) * sy, fill=False,
                               edgecolor=color, linewidth=1.8, linestyle="--"))


def _image_panel(ax, img, title, boxes=None, box_color="lime"):
    ax.imshow(img, extent=_extent(img))
    _draw_boxes(ax, img, boxes, box_color)
    _frame(ax, title)


def _map_panel(ax, img, values, adapter: VisualAdapter, vmax, top, title):
    ax.imshow(img, extent=_extent(img))
    ax.imshow(np.zeros((1, 1, 4)) + [1, 1, 1, 0.25], extent=_extent(img))  # dim
    ax.imshow(adapter.grid(np.asarray(values)), cmap=CMAP, norm=TwoSlopeNorm(0, -vmax, vmax),
              alpha=0.7, extent=_extent(img), interpolation="nearest")
    cw, ch = img.shape[1] / adapter.cols, img.shape[0] / adapter.rows
    for t in top:
        r, c = adapter.token_cell(t)
        ax.add_patch(Rectangle((c * cw, r * ch), cw, ch, fill=False, edgecolor="black", lw=1.6))
    _frame(ax, title)


def _colorbar(fig, axes, vmax, label):
    sm = plt.cm.ScalarMappable(norm=TwoSlopeNorm(0, -vmax, vmax), cmap=CMAP)
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", aspect=45, shrink=0.8,
                      extend="both")
    cb.set_label(label)


def _margin_panel(ax, entries: list[tuple[str, float, str]]):
    """Horizontal lollipops of margins, with the True/False decision regions shaded."""
    entries = [e for e in entries if e[1] is not None and np.isfinite(e[1])][::-1]
    n = len(entries)
    lim = max([1.0, *(abs(v) for _, v, _ in entries)]) * 1.45
    ax.axvspan(0, lim, color="#eaf6e6", zorder=0)
    ax.axvspan(-lim, 0, color="#fdeae8", zorder=0)
    ax.text(lim / 2, n - 0.35, "answers True", ha="center", va="center", color="#238b45")
    ax.text(-lim / 2, n - 0.35, "answers False", ha="center", va="center", color="#cb181d")
    for y, (_, v, color) in enumerate(entries):
        ax.plot([0, v], [y, y], color=color, lw=2.5)
        ax.plot(v, y, "o", color=color, ms=8)
        ax.annotate(f"{v:+.2f}", (v, y), xytext=(9 if v >= 0 else -9, 0), va="center",
                    textcoords="offset points", ha="left" if v >= 0 else "right")
    ax.set_yticks(range(n), [lab for lab, _, _ in entries])
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.5, n - 0.05)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(M_LABEL)
    ax.set_title("Decision margin")


def _k_label(k: float, key: str) -> str:
    return f"{100 * k:.3g}" if key == "frac" else f"{int(k)}"


def _k_axis_label(key: str) -> str:
    return "image replaced  [%]" if key == "frac" else "regions replaced"


def _k_curve(ax, patch: pd.DataFrame, m_base: float, col: str, color: str, name: str = ""):
    """Measured margin after replacing the top-k / random-k tokens (categorical k axis; random:
    mean over the draws)."""
    key = _k_column(patch)
    top = patch[patch["kind"] == "top_group"].groupby(key)[col].mean()
    rnd = patch[patch["kind"] == "random_group"].groupby(key)[col].mean().reindex(top.index)
    full = patch.loc[patch["kind"] == "all", col].tolist()
    n = len(top) + 1
    ax.plot(range(n + len(full)), [m_base, *top, *full], "o-", color=color, lw=2,
            label=f"{name}top regions")
    ax.plot(range(n), [m_base, *rnd], "s:", color=color, alpha=0.5, lw=1.8,
            label=f"{name}random regions")
    ax.set_xticks(range(n + len(full)), ["0", *(_k_label(k, key) for k in top.index),
                                         *["all"] * len(full)])
    ax.set_xlabel(_k_axis_label(key))
    ax.set_ylabel(M_LABEL)
    ax.margins(y=0.15)


def _corr(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(d) < 3:
        return float("nan"), float("nan")
    # Spearman = Pearson on ranks (pandas' method="spearman" needs scipy, not a dependency)
    return float(d["x"].corr(d["y"])), float(d["x"].rank().corr(d["y"].rank()))


def _pred_vs_actual(ax, patch: pd.DataFrame, title: str):
    kinds = [k for k in KIND_COLORS if k in set(patch["kind"])]
    for kind in kinds:
        g = patch[patch["kind"] == kind]
        many = len(patch) > 40 * MANY
        ax.scatter(g["predicted_effect"], g["patch_effect"], s=6 if many else 34,
                   alpha=0.3 if many else 0.85, color=KIND_COLORS[kind], edgecolor="white",
                   lw=0 if many else 0.5, zorder=3)
    lim = _vmax(patch[["predicted_effect", "patch_effect"]].to_numpy(dtype=float)) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
    ax.axhline(0, color="#bbb", lw=0.6)
    ax.axvline(0, color="#bbb", lw=0.6)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_box_aspect(1)
    ax.locator_params(nbins=5)
    sub = patch[patch["kind"] != "all"]
    r, rho = _corr(sub["predicted_effect"], sub["patch_effect"])
    ax.set_title(f"{title}\nPearson r = {r:.2f}, Spearman ρ = {rho:.2f}")
    ax.set_xlabel("predicted change of m  [nats]")
    ax.set_ylabel("measured change of m  [nats]")
    return [Line2D([], [], marker="o", ls="", color=KIND_COLORS[k], label=KIND_LABELS[k])
            for k in kinds] + [Line2D([], [], ls="--", color="k", label="y = x")]


def _ranked_bars(ax, adapter, scores, title, xlabel, n=8):
    pos = [int(i) for i in np.argsort(-scores)[:n] if scores[i] > 0]
    neg = [int(i) for i in np.argsort(scores)[:n] if scores[i] < 0][::-1]
    idx = pos + neg
    vals = scores[idx]
    ax.barh(range(len(idx)), vals, color=np.where(vals >= 0, "#d6604d", "#4393c3"))
    ax.set_yticks(range(len(idx)), ["row {}, col {}".format(*adapter.token_cell(i))
                                    for i in idx], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.locator_params(axis="x", nbins=5)
    ax.set_xlabel(xlabel)
    ax.set_title(title)


def _concentration_curve(ax, scores: np.ndarray, color: str, title: str):
    a = np.sort(np.abs(scores))[::-1]
    n = len(a)
    cum = np.cumsum(a) / a.sum() if a.sum() > 0 else np.zeros_like(a)
    k50 = int(np.searchsorted(cum, 0.5) + 1)
    ax.plot(np.arange(1, n + 1), 100 * cum, color=color, lw=2)
    ax.plot([0, n], [0, 100], color="grey", ls="--", lw=1)
    ax.set_xlim(0, n)
    ax.set_ylim(0, 102)
    ax.set_xlabel("number of regions (largest first)")
    ax.set_ylabel("share of total |score|  [%]")
    ax.set_title(f"{title}\n50% in {k50} of {n} regions")


# --- per-example: contrastive -----------------------------------------------------------------


def _answer(v) -> str:
    return f", Step 2 answer {v}" if isinstance(v, str) and v else ""


def _header(info: dict, name: str) -> str:
    cat = info.get("category")
    cat = f" · {cat}" if cat and cat != "unknown" else ""
    return f"{name} · {info['pair_id']} {info['direction']}{cat}\n\"{info['statement']}\""


def plot_contrastive(out: Path, root: Path, info: dict[str, Any], pair: dict,
                     adapter: VisualAdapter, scores: np.ndarray, order: np.ndarray,
                     patch: pd.DataFrame) -> list[Path]:
    c, x = info["direction"], ("B" if info["direction"] == "A" else "A")
    img_c, img_x = (_load(root / pair[f"image_{s}"], adapter) for s in (c, x))
    vmax = _map_vmax(scores)
    top = [int(t) for t in order[:5]]
    box_c = pair[f"rationale_boxes_{c}"] if boxes_usable(pair, c) else None
    box_x = pair[f"rationale_boxes_{x}"] if boxes_usable(pair, x) else None

    fig = plt.figure(figsize=(15, 9.5), layout="constrained")
    fig.suptitle(_header(info, "Contrastive"), weight="bold")
    left, right = fig.subfigures(1, 2, width_ratios=[1.6, 1], wspace=0.04)
    ax = left.subplots(2, 2)
    _image_panel(ax[0][0], img_c, f"Matching image ({c})"
                 f"{_answer(info.get('step2_clean_parsed'))}", box_c, "lime")
    _image_panel(ax[0][1], img_x, f"Other image ({x})"
                 f"{_answer(info.get('step2_corrupted_parsed'))}", box_x, "orange")
    _map_panel(ax[1][0], img_c, scores, adapter, vmax, top, "AtP on matching image")
    _map_panel(ax[1][1], img_x, scores, adapter, vmax, top, "AtP on other image")
    _colorbar(left, ax[1], vmax, "AtP score  [nats]")

    ax_m, ax_k = right.subplots(2, 1)
    _margin_panel(ax_m, [("no image", info.get("m_text_only"), "#555"),
                         ("grey image", info.get("si_matching_m_grey"), "#999"),
                         ("matching image", info.get("m_clean"), ROLE_COLORS["matching"]),
                         ("other image", info.get("m_corr"), ROLE_COLORS["other"])])
    _k_curve(ax_k, patch, info["m_corr"], "m_patched", "#ff7f0e")
    ax_k.axhline(info["m_clean"], color=ROLE_COLORS["matching"], ls="--", lw=1.2,
                 label="matching image")
    ax_k.axhline(info["m_corr"], color=ROLE_COLORS["other"], ls="--", lw=1.2,
                 label="other image")
    ax_k.set_title("Margin after patching")
    _legend_below(ax_k)
    p1 = _save(fig, out / "contrastive_map.png")

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), layout="constrained")
    fig.suptitle(_header(info, "Contrastive, validation"), weight="bold")
    handles = _pred_vs_actual(axes[0], patch, "Predicted vs measured")
    _ranked_bars(axes[1], adapter, scores, "Strongest regions", "AtP score  [nats]")
    _concentration_curve(axes[2], scores, "#ff7f0e", "Concentration")
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    p2 = _save(fig, out / "contrastive_validation.png")
    return [p1, p2]


# --- per-example: single image ----------------------------------------------------------------


def plot_single_image(out: Path, root: Path, info: dict[str, Any], pair: dict,
                      adapter: VisualAdapter, single: dict[str, dict]) -> list[Path]:
    roles = [r for r in ("matching", "other") if r in single]
    vmax = _map_vmax(*[single[r]["support"] for r in roles])
    fig = plt.figure(figsize=(15, 4.3 * len(roles) + 1.2), layout="constrained")
    fig.suptitle(_header(info, "Single image"), weight="bold")
    left, right = fig.subfigures(1, 2, width_ratios=[1.6, 1], wspace=0.04)
    ax = left.subplots(len(roles), 2, squeeze=False)
    for i, role in enumerate(roles):
        s = single[role]
        grid = s.get("adapter", adapter)
        img = _load(root / pair[f"image_{s['side']}"], grid)
        boxes = pair[f"rationale_boxes_{s['side']}"] if boxes_usable(pair, s["side"]) else None
        _image_panel(ax[i][0], img, f"{role.capitalize()} image ({s['side']})", boxes,
                     "lime" if role == "matching" else "orange")
        _map_panel(ax[i][1], img, s["support"], grid, vmax,
                   [int(t) for t in s["order"][:5]],
                   f"Support for \"True\", image effect {_fmt(s['effect'])} nats")
    _colorbar(left, ax[:, :], vmax, "support score  [nats]")

    m_grey = single[roles[0]]["m_grey"]
    ax_m, ax_k = right.subplots(2, 1)
    _margin_panel(ax_m, [("no image", info.get("m_text_only"), "#555"),
                         ("grey image", m_grey, "#999"),
                         *[(f"{r} image", single[r]["m_image"], ROLE_COLORS[r])
                           for r in roles]])
    for role in roles:
        s = single[role]
        _k_curve(ax_k, s["patch"], s["m_image"], "m_ablated", ROLE_COLORS[role], f"{role}: ")
    ax_k.set_title("Margin after " + {"blur": "blurring"}.get(
        info.get(f"si_{roles[0]}_reference"), "greying out"))
    _legend_below(ax_k)
    p1 = _save(fig, out / "single_image_map.png")

    fig, axes = plt.subplots(len(roles), 3, figsize=(15, 5.2 * len(roles) + 1),
                             layout="constrained", squeeze=False)
    fig.suptitle(_header(info, "Single image, validation"), weight="bold")
    for row, role in zip(axes, roles, strict=True):
        s = single[role]
        name = f"{role.capitalize()} image"
        handles = _pred_vs_actual(row[0], s["patch"], f"{name}: predicted vs measured")
        _ranked_bars(row[1], s.get("adapter", adapter), s["support"], f"{name}: strongest regions",
                     "support score  [nats]")
        _concentration_curve(row[2], s["support"], ROLE_COLORS[role], f"{name}: concentration")
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    p2 = _save(fig, out / "single_image_validation.png")
    return [p1, p2]


# --- aggregate --------------------------------------------------------------------------------


def _by_k(patch: pd.DataFrame, kind: str, col: str) -> pd.DataFrame:
    """example x k table (random groups: mean over the draws)."""
    g = patch[patch["kind"] == kind]
    return g.pivot_table(index="example_id", columns=_k_column(patch), values=col)


def _recovery_panel(ax, patch, col, title, ylabel, color, scale=100.0) -> None:
    top, rnd = _by_k(patch, "top_group", col), _by_k(patch, "random_group", col)
    ax.set_title(f"{title} (n = {len(top)})")
    key = _k_column(patch)
    ax.set_xlabel(_k_axis_label(key))
    ax.set_ylabel(ylabel)
    if top.empty:
        ax.text(0.5, 0.5, "no example with enough separation", ha="center",
                transform=ax.transAxes)
        return
    ks = list(top.columns)
    rnd = rnd.reindex(columns=ks)
    xs = range(len(ks) + 1)
    for tab, col_, mk, lab in ((rnd, "#7f7f7f", "s", "random k"), (top, color, "o", "top-k")):
        if len(tab) <= MANY:
            for _, row in tab.iterrows():
                ax.plot(xs, [0, *(scale * row.to_numpy())], color=col_, alpha=0.25, lw=1)
        else:  # the middle half of the examples
            lo, hi = (scale * tab.quantile(q).to_numpy() for q in (0.25, 0.75))
            ax.fill_between(xs, [0, *lo], [0, *hi], color=col_, alpha=0.2, lw=0)
        ax.plot(xs, [0, *(scale * tab.median().to_numpy())], marker=mk, color=col_, lw=2.5,
                label=f"{lab} (median)")
    if scale == 100:
        ax.axhline(100, color="black", ls="--", lw=0.8)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(list(xs), ["0", *(_k_label(k, key) for k in ks)])
    _legend_below(ax)


def _strip(ax, groups: dict[str, np.ndarray], colors: dict[str, str], horizontal=False):
    """Jittered points and a median bar per group; n in the tick label."""
    labels = []
    rng = np.random.default_rng(0)
    for i, (key, vals) in enumerate(groups.items()):
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        pos = i + rng.uniform(-0.15, 0.15, len(vals))
        xy = (vals, pos) if horizontal else (pos, vals)
        many = len(vals) > MANY
        ax.scatter(*xy, color=colors.get(key, "#1f77b4"), s=10 if many else 34,
                   alpha=0.3 if many else 0.8, edgecolor="white", lw=0 if many else 0.5,
                   zorder=1 if many else 3)
        if len(vals):
            med, span = [np.median(vals)] * 2, [i - 0.25, i + 0.25]
            ax.plot(*((med, span) if horizontal else (span, med)), color="black", lw=2,
                    zorder=2)
        labels.append(f"{KIND_LABELS.get(key, key.replace('_', ' '))} (n={len(vals)})"
                      if horizontal else f"{key.replace('_', ' ')}\n(n={len(vals)})")
    if horizontal:
        ax.set_yticks(range(len(groups)), labels)
        ax.set_ylim(len(groups) - 0.5, -0.5)
    else:
        ax.set_xticks(range(len(groups)), labels)
        ax.set_xlim(-0.6, len(groups) - 0.4)


def plot_aggregate(out: Path, examples: pd.DataFrame, patch: pd.DataFrame,
                   si_patch: pd.DataFrame | None = None) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    ok = examples[examples["status"] == "ok"].copy()
    if ok.empty:
        return paths
    si_patch = si_patch if si_patch is not None else pd.DataFrame()
    for col, si in (("m_clean", "si_matching_m_image"), ("m_corr", "si_other_m_image")):
        if si in ok:  # pairs analysed in single-image mode only
            ok[col] = ok[col].fillna(ok[si]) if col in ok else ok[si]
    has_c = "m_clean" in ok and ok["m_clean"].notna().any()
    cats = [c for c in CAT_COLORS if c in set(ok["category"])]

    # 1. baseline margins
    fig, axes = plt.subplots(1, 2, figsize=(14, 7 if len(ok) > MANY else max(
        6.0, 2.5 + 0.3 * len(ok))), layout="constrained")
    ax = axes[0]
    if has_c:
        lim = _vmax(ok[["m_clean", "m_corr"]].to_numpy(float)) * 1.15
        ax.add_patch(Rectangle((-lim, 0), lim, lim, color="#eaf6e6", zorder=0))
        ax.text(-lim / 2, lim * 0.93, "both correct", ha="center", va="center",
                color="#238b45")
        for cat in cats:
            g = ok[ok["category"] == cat]
            ax.scatter(g["m_corr"], g["m_clean"], label=f"{cat.replace('_', ' ')} (n={len(g)})",
                       color=CAT_COLORS[cat], s=45, edgecolor="white", zorder=3)
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
        ax.axhline(0, color="#bbb", lw=0.6)
        ax.axvline(0, color="#bbb", lw=0.6)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_box_aspect(1)
        ax.set_xlabel("m, other image  [nats]")
        ax.set_ylabel("m, matching image  [nats]")
        _legend_below(ax, ncol=3)
    ax.set_title("Matching vs other image")
    ax = axes[1]
    inputs = [(c, lab, color, mk) for c, lab, color, mk in (
        ("m_text_only", "no image", "#555", "x"),
        ("si_matching_m_grey", "grey image", "#999", "s"),
        ("m_clean", "matching image", ROLE_COLORS["matching"], "o"),
        ("m_corr", "other image", ROLE_COLORS["other"], "^"))
        if c in ok and ok[c].notna().any()]
    if len(ok) > MANY:
        _boxes(ax, [ok[c].dropna() for c, *_ in inputs], [color for _, _, color, _ in inputs],
               [lab for _, lab, *_ in inputs])
        ax.set_ylabel(M_LABEL)
        ax.set_title("Margin by image shown")
    else:
        rows = ok.sort_values("m_clean" if has_c else "example_id").reset_index(drop=True)
        for col, lab, color, mk in inputs:
            ax.scatter(rows[col], range(len(rows)), color=color, marker=mk, s=45, label=lab,
                       zorder=3)
        ax.grid(axis="y", color="#eee")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(rows)), [f"{p} {d}" for p, d in zip(
            rows["pair_id"], rows["direction"], strict=True)])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlabel(M_LABEL)
        ax.set_title("Margin per example")
        _legend_below(ax, ncol=4)
    paths.append(_save(fig, out / "baseline_margins.png"))

    # 2. AtP vs patching (contrastive)
    if not patch.empty:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
        handles = _pred_vs_actual(axes[0], patch, "Predicted vs measured")
        _legend_below(axes[0], handles, ncol=3)
        kinds = [k for k in KIND_COLORS if k in set(patch["kind"])]
        _strip(axes[1], {k: 100 * patch.loc[patch["kind"] == k, "recovery"] for k in kinds},
               KIND_COLORS, horizontal=True)
        axes[1].axvline(100, color="black", ls="--", lw=0.8)
        axes[1].axvline(0, color="black", lw=0.6)
        axes[1].set_xlabel("margin gap recovered  [%]")
        axes[1].set_title("Recovery by intervention")
        paths.append(_save(fig, out / "atp_vs_patching.png"))

    # 3. recovery vs k: does the ranking beat chance?
    panels = [("c", patch)] if not patch.empty else []
    if not si_patch.empty:
        panels += [(r, si_patch[si_patch["image_role"] == r])
                   for r in ("matching", "other") if (si_patch["image_role"] == r).any()]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5),
                                 squeeze=False, layout="constrained")
        for ax, (tag, p) in zip(axes[0], panels, strict=True):
            if tag == "c":
                _recovery_panel(ax, p, "recovery", "Contrastive", "margin gap recovered  [%]",
                                "#ff7f0e")
            else:
                _recovery_panel(ax, p, "patch_effect", f"{tag.capitalize()} image, regions removed",
                                "change of margin m  [nats]", ROLE_COLORS[tag], scale=1.0)
        paths.append(_save(fig, out / "recovery_vs_k.png"))

    # 4. concentration of the scores by behavioural category
    cols = [(c, t) for c, t in (("n50_frac", "Contrastive"),
                                ("si_matching_n50_frac", "Matching image"),
                                ("si_other_n50_frac", "Other image"))
            if c in ok and ok[c].notna().any()]
    if cols:
        width = max(4.0, 1.5 * len(cats))
        fig, axes = plt.subplots(1, len(cols), figsize=(width * len(cols), 4.5), squeeze=False,
                                 sharey=True, layout="constrained")
        for ax, (c, t) in zip(axes[0], cols, strict=True):
            _strip(ax, {k: 100 * ok.loc[ok["category"] == k, c] for k in cats}, CAT_COLORS)
            ax.set_title(t)
        axes[0][0].set_ylim(bottom=0)
        axes[0][0].set_ylabel("regions holding 50% of score  [%]")
        paths.append(_save(fig, out / "evidence_concentration.png"))

    # 5. rationale boxes
    box_cols = [(a, b, t) for a, b, t in (
        ("pos_attr_in_rationale_frac", "rationale_area_frac", "Contrastive"),
        ("si_matching_evidence_in_own_boxes_frac", "si_matching_own_box_area_frac",
         "Matching image"),
        ("si_other_evidence_in_own_boxes_frac", "si_other_own_box_area_frac",
         "Other image")) if a in ok and ok[a].notna().any()]
    if box_cols:
        fig, axes = plt.subplots(1, len(box_cols), figsize=(4.2 * len(box_cols), 4.5),
                                 squeeze=False, sharey=True, layout="constrained")
        for ax, (a, b, t) in zip(axes[0], box_cols, strict=True):
            for r in ok[ok[a].notna()].to_dict("records"):
                ax.plot([0, 1], [100 * r[b], 100 * r[a]], "o-",
                        alpha=0.8 if len(ok) <= MANY else 0.25,
                        color=CAT_COLORS.get(r["category"], "k"))
            ax.set_xticks([0, 1], ["box area", "score in boxes"])
            ax.set_xlim(-0.4, 1.4)
            ax.set_title(t)
        axes[0][0].set_ylim(0, 100)
        axes[0][0].set_ylabel("share  [%]")
        if len(cats) > 1:
            fig.legend(handles=[Line2D([], [], color=CAT_COLORS[c], label=c.replace("_", " "))
                                for c in cats], loc="outside lower center", ncol=3, frameon=False)
        paths.append(_save(fig, out / "rationale_box_mass.png"))
    return paths


# --- whole dataset on one page ----------------------------------------------------------------


def _no_data(ax):
    ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes, color="#999")


def _summary_curve(ax, rows: pd.DataFrame, mode: str, color: str, name: str) -> bool:
    """Median top-k and random-k curves of a mode, with 95% bands. False when there are none."""
    sub = rows[(rows["mode"] == mode) & rows["k"].notna()
               & ~rows["metric"].str.contains("beats")]
    drawn = False
    for kind, ls, alpha in (("top", "-", 1.0), ("random", ":", 0.6)):
        r = sub[sub["metric"].str.endswith(f"_{kind}") & sub["value"].notna()].sort_values("k")
        if r.empty:
            continue
        frac = r["k"].max() <= 1
        x = [0, *(r["k"] * (100 if frac else 1))]
        ax.plot(x, [0, *r["value"]], marker="o", ls=ls, color=color, alpha=alpha, lw=2,
                label=f"{name}{'top-scoring' if kind == 'top' else 'random'} regions")
        ax.fill_between(x, [0, *r["ci_low"]], [0, *r["ci_high"]], color=color, alpha=0.15, lw=0)
        ax.set_xticks(x, [f"{v:.3g}" for v in x])
        ax.set_xlabel("image replaced  [%]" if frac else "regions replaced")
        drawn = True
    ax.axhline(0, color="black", lw=0.6)
    return drawn


def _boxes(ax, data: list, colors: list[str], labels: list[str]):
    box = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False,
                     medianprops={"color": "black"})
    for patch_, color in zip(box["boxes"], colors, strict=True):
        patch_.set_facecolor(color)
        patch_.set_alpha(0.6)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.axhline(0, color="black", lw=0.6)


def plot_summary(out: Path, df: pd.DataFrame, table: pd.DataFrame, title: str) -> Path:
    """summary.png: the dataset-level results of one run (df, table: summary.per_example and
    summarize). Error bars and bands: 95% bootstrap intervals over pairs. Boxes: quartiles."""
    out.mkdir(parents=True, exist_ok=True)
    rows = table[table["group"] == "all"]
    by = rows.set_index("metric")
    fig, axes = plt.subplots(2, 4, figsize=(22, 10), layout="constrained")
    fig.suptitle(f"{title} · {len(df)} examples, {df['pair_id'].nunique()} pairs", weight="bold")

    ax = axes[0][0]
    cats = ["correct", "false_accept", "false_reject", "inverted"]
    r = by.loc[cats]
    hi = r["ci_high"].fillna(r["value"])
    err = np.vstack([r["value"] - r["ci_low"].fillna(r["value"]), hi - r["value"]]).clip(min=0)
    ax.bar(range(4), r["value"], color=[CAT_COLORS[c] for c in cats], alpha=0.8, yerr=err,
           capsize=4)
    for i, (v, top) in enumerate(zip(r["value"], hi, strict=True)):
        ax.annotate(f"{v:.0f}%", (i, max(v, top)), xytext=(0, 6), ha="center",
                    textcoords="offset points")
    ax.set_xticks(range(4), ["both\nright", "accepts\nboth", "rejects\nboth", "both\nwrong"])
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("examples  [%]")
    ax.set_title("Answers on the two images")

    ax = axes[0][1]
    inputs = [("m_text_only", "no image", "#555"), ("m_grey", "grey", "#999"),
              ("m_matching", "matching", ROLE_COLORS["matching"]),
              ("m_other", "other", ROLE_COLORS["other"])]
    _boxes(ax, [df[c].dropna() for c, _, _ in inputs], [c for _, _, c in inputs],
           [lab for _, lab, _ in inputs])
    ax.set_xlabel("image shown")
    ax.set_ylabel(M_LABEL)
    ax.set_title("Margin by image shown")

    ax = axes[0][2]
    gap = df["gap"].dropna()
    if len(gap):
        lim = max(1.0, float(np.percentile(gap.abs(), 99)))
        ax.hist(gap.clip(-lim, lim), bins=np.linspace(-lim, lim, 31), color="#6baed6")
        ax.axvline(0, color="black", lw=0.8)
        ax.axvline(gap.median(), color="black", ls="--", lw=1.2)
        ax.set_title(f"Gap: median {gap.median():+.2f} nats, positive in "
                     f"{by.loc['prefers_matching', 'value']:.0f}%")
    else:
        _no_data(ax)
    ax.set_xlabel("margin gap, matching − other  [nats]")
    ax.set_ylabel("examples")

    ax = axes[1][0]
    same = df["same_image_map_corr"].dropna() if "same_image_map_corr" in df else df[[]]
    if (rows["mode"] == "contrastive").any():
        _summary_curve(ax, rows, "contrastive", "#ff7f0e", "")
        _legend_below(ax)
        ax.set_ylabel("margin gap recovered  [%]")
        ax.set_title("Patching in the matching image")
    elif len(same):
        ax.hist(same, bins=np.linspace(-1, 1, 21), color="#6baed6")
        ax.axvline(same.median(), color="black", ls="--", lw=1.2)
        ax.set_xlabel("correlation of an image's maps under its two statements")
        ax.set_ylabel("images")
        ax.set_title(f"Same evidence for both cultures? median {same.median():.2f}")
    else:
        _no_data(ax)

    ax = axes[1][1]
    if any([_summary_curve(ax, rows, role, ROLE_COLORS[role], f"{role}: ")
            for role in ("matching", "other")]):
        _legend_below(ax)
    else:
        _no_data(ax)
    ax.set_ylabel("change of margin m  [nats]")
    ax.set_title("Removing parts of one image")

    ax = axes[1][2]
    colors = {"contrastive": "#ff7f0e", **ROLE_COLORS}
    modes = [m for m in MODES if f"{m}_spearman" in df and df[f"{m}_spearman"].notna().any()]
    if modes:
        _boxes(ax, [df[f"{m}_spearman"].dropna() for m in modes], [colors[m] for m in modes],
               [MODES[m] for m in modes])
    else:
        _no_data(ax)
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Spearman ρ, sum of parts vs whole")
    ax.set_title("Do region effects add up?")

    # do the heatmaps point at the right places? blank padding: 0 is ideal, 1 is chance
    ax = axes[0][3]
    modes = [m for m in MODES if f"{m}_padding" in df and df[f"{m}_padding"].notna().any()]
    if modes:
        _boxes(ax, [df[f"{m}_padding"].dropna() for m in modes], [colors[m] for m in modes],
               [MODES[m] for m in modes])
        ax.axhline(1, color="black", ls="--", lw=1)
        ax.set_ylim(bottom=0)
    else:
        _no_data(ax)
    ax.set_ylabel("score on padding  [1 = chance, 0 = ideal]")
    ax.set_title("Score wasted on blank padding")

    ax = axes[1][3]
    modes = [m for m in MODES if f"{m}_box_excess" in df and df[f"{m}_box_excess"].notna().any()]
    if modes:
        _boxes(ax, [df[f"{m}_box_excess"].dropna() for m in modes], [colors[m] for m in modes],
               [MODES[m] for m in modes])
    else:
        _no_data(ax)
    ax.set_ylabel("score in rationale boxes, above chance  [% points]")
    ax.set_title("Agreement with human evidence")
    return _save(fig, out / "summary.png")
