"""Figures for the white-box run (matplotlib, Agg backend: no display needed).

Spatial maps are drawn on the image *as the model sees it*: the whole image squashed to a square
(both supported adapters resize the full image to a square, aspect ratio not kept). A token's
cell is therefore the same normalised region of the original image, and rationale boxes (0-1000
coordinates of the original image) can be drawn after the same squash. Batch 1 images are display
copies with a grey frame while their boxes refer to the original image, so boxes are drawn and
box statistics computed for pilot images (image_source "pilot_original") only.

AtP maps are estimates, not causal results; overlays are observational. Colour scales are
symmetric around 0 (red: patching the token is predicted to move the margin towards the clean
value, blue: away from it), shared by the panels of one figure.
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
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from interpretability.adapters import VisualAdapter  # noqa: E402

DISPLAY = 448
KIND_COLORS = {"top_single": "#d62728", "neg_single": "#1f77b4", "top_group": "#ff7f0e",
               "random_group": "#7f7f7f", "random_single": "#bcbd22", "low_single": "#17becf",
               "all": "#2ca02c"}
CAT_COLORS = {"correct": "#2ca02c", "false_accept": "#d62728", "false_reject": "#9467bd",
              "inverted": "#8c564b", "unparsed": "#7f7f7f", "unknown": "#1f77b4"}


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


def _squashed(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((DISPLAY, DISPLAY), Image.BICUBIC))


def _draw_boxes(ax, boxes, color="lime"):
    for x0, y0, x1, y1 in boxes:
        s = DISPLAY / 1000
        ax.add_patch(Rectangle((x0 * s, y0 * s), (x1 - x0) * s, (y1 - y0) * s, fill=False,
                               edgecolor=color, linewidth=1.5, linestyle="--"))


def _overlay(ax, img, grid, vmax, adapter, top, title):
    ax.imshow(img)
    ax.imshow(grid, cmap="RdBu_r", norm=TwoSlopeNorm(0, -vmax, vmax), alpha=0.65,
              extent=(0, DISPLAY, DISPLAY, 0), interpolation="nearest")
    cw, ch = DISPLAY / adapter.cols, DISPLAY / adapter.rows
    for rank, t in enumerate(top, 1):
        r, c = adapter.token_cell(t)
        ax.add_patch(Rectangle((c * cw, r * ch), cw, ch, fill=False, edgecolor="black", lw=1.2))
        ax.text(c * cw + cw / 2, r * ch + ch / 2, str(rank), ha="center", va="center",
                fontsize=7, color="black", weight="bold")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def plot_example(out: Path, root: Path, info: dict[str, Any], pair: dict, adapter: VisualAdapter,
                 scores: np.ndarray, order: np.ndarray, diff_norm: np.ndarray) -> Path:
    """Clean / corrupted images, AtP map on both, and the |V_clean - V_corr| map."""
    c, x = info["direction"], ("B" if info["direction"] == "A" else "A")
    img_c, img_x = _squashed(root / pair[f"image_{c}"]), _squashed(root / pair[f"image_{x}"])
    grid = adapter.grid(scores)
    vmax = float(np.abs(scores).max()) or 1.0
    top = [int(t) for t in order[:5]]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), constrained_layout=True)
    axes[0].imshow(img_c)
    axes[0].set_title(f"CLEAN image {c} (matches)\nm_clean = {info['m_clean']:+.2f}", fontsize=9)
    axes[1].imshow(img_x)
    axes[1].set_title(f"CORRUPTED image {x} (other)\nm_corr = {info['m_corr']:+.2f}", fontsize=9)
    for ax in axes[:2]:
        ax.axis("off")
    if boxes_usable(pair, c):
        _draw_boxes(axes[0], pair[f"rationale_boxes_{c}"])
    if boxes_usable(pair, x):
        _draw_boxes(axes[1], pair[f"rationale_boxes_{x}"], color="orange")
    _overlay(axes[2], img_x, grid, vmax, adapter, top, "AtP score A_i on corrupted image\n"
             "(boxes: top-5 tokens)")
    im = axes[3].imshow(adapter.grid(diff_norm), cmap="viridis", interpolation="nearest")
    axes[3].set_title("||V_clean,i - V_corr,i|| per token", fontsize=9)
    axes[3].axis("off")
    fig.colorbar(plt.cm.ScalarMappable(norm=TwoSlopeNorm(0, -vmax, vmax), cmap="RdBu_r"),
                 ax=axes[2], fraction=0.046, label="A_i (predicted margin change)")
    fig.colorbar(im, ax=axes[3], fraction=0.046)
    stmt = info["statement"]
    fig.suptitle(f"{info['example_id']}  [{info['category']}]   statement: \"{stmt}\"\n"
                 f"delta_m = {info['delta_m']:+.2f}   (AtP estimate, not a causal result)",
                 fontsize=10)
    path = out / "atp_map.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_ranked_tokens(out: Path, info: dict, adapter: VisualAdapter, scores: np.ndarray,
                       n: int = 15) -> Path:
    idx_pos = np.argsort(-scores)[:n]
    idx_neg = np.argsort(scores)[:n]
    idx = list(dict.fromkeys([*idx_pos.tolist(), *idx_neg[::-1].tolist()]))
    idx.sort(key=lambda i: -scores[i])
    fig, ax = plt.subplots(figsize=(7, 0.22 * len(idx) + 1.2), constrained_layout=True)
    vals = scores[idx]
    ax.barh(range(len(idx)), vals, color=np.where(vals >= 0, "#d62728", "#1f77b4"))
    ax.set_yticks(range(len(idx)),
                  [f"tok {i} (r{adapter.token_cell(i)[0]},c{adapter.token_cell(i)[1]})"
                   for i in idx], fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("AtP score A_i (predicted change of m when patched clean)")
    ax.set_title(f"{info['example_id']}: top {n} positive and negative tokens", fontsize=9)
    path = out / "atp_ranked_tokens.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_patching(out: Path, info: dict, patch: pd.DataFrame) -> Path:
    """Predicted (AtP) vs actual patching effect for one example, plus margins per intervention."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    ax = axes[0]
    for kind, g in patch.groupby("kind"):
        ax.scatter(g["predicted_effect"], g["patch_effect"], label=kind, s=28,
                   color=KIND_COLORS.get(kind, "black"))
    lim = np.nanmax(np.abs(patch[["predicted_effect", "patch_effect"]].to_numpy())) * 1.1 or 1
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8, label="y = x")
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(0, color="grey", lw=0.5)
    ax.set_xlabel("AtP predicted effect (sum of A_i)")
    ax.set_ylabel("actual patch effect m_patched - m_corr")
    ax.legend(fontsize=7)
    ax.set_title("AtP estimate vs activation patching", fontsize=9)
    ax = axes[1]
    p = patch.reset_index(drop=True)
    ax.barh(range(len(p)), p["m_patched"] - info["m_corr"], left=info["m_corr"],
            color=[KIND_COLORS.get(k, "k") for k in p["kind"]])
    ax.set_yticks(range(len(p)), p["intervention"], fontsize=7)
    ax.invert_yaxis()
    ax.axvline(info["m_corr"], color="black", ls=":", label=f"m_corr {info['m_corr']:+.2f}")
    ax.axvline(info["m_clean"], color="green", ls="--", label=f"m_clean {info['m_clean']:+.2f}")
    ax.axvline(0, color="grey", lw=0.5, label="0 (True = False)")
    ax.set_xlabel("margin m = LSE(True) - LSE(False) after patching (bar: from m_corr)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    ax.set_title("margin after each intervention", fontsize=9)
    fig.suptitle(f"{info['example_id']} [{info['category']}]", fontsize=10)
    path = out / "patching.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# --- aggregate --------------------------------------------------------------------------------


def plot_aggregate(out: Path, examples: pd.DataFrame, patch: pd.DataFrame) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    ok = examples[examples["status"] == "ok"]
    if ok.empty:
        return paths

    fig, ax = plt.subplots(figsize=(5.5, 5), constrained_layout=True)
    for cat, g in ok.groupby("category"):
        ax.scatter(g["m_corr"], g["m_clean"], label=f"{cat} (n={len(g)})",
                   color=CAT_COLORS.get(cat, "black"), s=30)
    lim = np.nanmax(np.abs(ok[["m_corr", "m_clean"]].to_numpy())) * 1.1 or 1
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(0, color="grey", lw=0.5)
    ax.set_xlabel("m_corrupted (other image)")
    ax.set_ylabel("m_clean (matching image)")
    ax.set_title("Baseline True-vs-False margins\n(above the diagonal: clean favoured)", fontsize=9)
    ax.legend(fontsize=7)
    paths.append(out / "baseline_margins.png")
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)

    if not patch.empty:
        p = patch.merge(ok[["example_id", "category"]], on="example_id")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
        ax = axes[0]
        for kind, g in p.groupby("kind"):
            ax.scatter(g["predicted_effect"], g["patch_effect"], s=14, alpha=0.7, label=kind,
                       color=KIND_COLORS.get(kind, "black"))
        vals = p[["predicted_effect", "patch_effect"]].to_numpy()
        lim = np.nanmax(np.abs(vals)) * 1.1 if np.isfinite(vals).any() else 1
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
        ax.set_xlabel("AtP predicted effect")
        ax.set_ylabel("actual patch effect")
        ax.set_title("AtP vs activation patching, all examples", fontsize=9)
        ax.legend(fontsize=7)
        ax = axes[1]
        kinds = [k for k in KIND_COLORS if k in set(p["kind"])]
        data = [p.loc[p["kind"] == k, "recovery"].dropna().to_numpy() for k in kinds]
        ax.boxplot(data, tick_labels=kinds, showfliers=True)
        for i, d in enumerate(data, 1):
            ax.scatter(np.full(len(d), i) + np.random.default_rng(0).uniform(-0.15, 0.15, len(d)),
                       d, s=8, alpha=0.6, color=KIND_COLORS[kinds[i - 1]])
        ax.axhline(0, color="grey", lw=0.5)
        ax.axhline(1, color="green", ls="--", lw=0.8)
        ax.set_ylabel("recovery (m_patched - m_corr) / (m_clean - m_corr)")
        ax.tick_params(axis="x", rotation=30, labelsize=7)
        ax.set_title("Recovered fraction by intervention (examples with enough separation)",
                     fontsize=9)
        paths.append(out / "atp_vs_patching.png")
        fig.savefig(paths[-1], dpi=130)
        plt.close(fig)

    col = "pos_attr_in_rationale_frac"
    if col in ok and ok[col].notna().any():
        g = ok[ok[col].notna()]
        fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
        cats = sorted(g["category"].unique())
        for i, cat in enumerate(cats):
            d = g[g["category"] == cat]
            ax.scatter(np.full(len(d), i) - 0.1, d[col], color=CAT_COLORS.get(cat), s=25,
                       label="positive AtP mass in boxes" if i == 0 else None)
            ax.scatter(np.full(len(d), i) + 0.1, d["rationale_area_frac"], color="grey",
                       marker="x", s=25, label="box area fraction (chance)" if i == 0 else None)
        ax.set_xticks(range(len(cats)), cats)
        ax.set_ylabel("fraction")
        ax.set_title("Positive AtP mass inside the clean image's rationale boxes\n"
                     "(pilot images only; descriptive, not causal)", fontsize=9)
        ax.legend(fontsize=7)
        paths.append(out / "rationale_box_mass.png")
        fig.savefig(paths[-1], dpi=130)
        plt.close(fig)
    return paths
