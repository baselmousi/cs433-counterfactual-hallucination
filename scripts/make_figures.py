"""Draw the report figures from the report tables and the pairs file.

Run from the repo root (needs the `report` extra; example_pair.pdf also needs data/images/):
    uv run --extra report python scripts/make_figures.py --tables report/tables --out report/figures
        [--pairs data/final/pairs.jsonl] [--example-pair web-328]

Writes:
    formats.pdf        per model: pair accuracy with true/false prompt v1 and with forced
                       choice, 95% CIs (main_tf_v1.csv, forced_choice.csv)
    example_pair.pdf   one pair's two images with its rationale boxes (pairs file + images)
PDFs carry no creation date, so the same inputs give the same bytes on the same machine.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from benchmark.dataset import ROOT  # noqa: E402

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
COLORS = ["#257de0", "#f47230", "#00b894"]
PDF_META = {"CreationDate": None, "ModDate": None}
ALL_FOUR_BY_CHANCE = 0.5 ** 4  # four independent right answers at random (T/F or A/B)


def _save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02, metadata=PDF_META)
    plt.close(fig)
    print(f"wrote {path}")


def _crop_frame(path: Path) -> Image.Image:
    """Crop the uniform frame around a display copy (its colour = the top-left pixel)."""
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    mask = np.abs(a - a[0, 0]).sum(2) > 12
    ys, xs = np.where(mask)
    return Image.fromarray(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype("uint8"))


def example_pair(pair: dict, out: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.25), gridspec_kw={"wspace": 0.06})
    for ax, s in zip(axs, "AB", strict=True):
        im = _crop_frame(ROOT / pair[f"image_{s}"])
        w, h = im.size
        ax.imshow(im)
        ax.set_axis_off()
        ax.set_title(f"Image {s}", fontsize=9, color=INK, pad=3)
        for i, (text, box) in enumerate(zip(pair[f"rationale_{s}"] or [],
                                            pair[f"rationale_boxes_{s}"] or [], strict=True)):
            x0, y0, x1, y1 = (v / 1000 for v in box)
            ax.add_patch(Rectangle((x0 * w, y0 * h), (x1 - x0) * w, (y1 - y0) * h, fill=False,
                                   lw=1.4, ec=COLORS[i % len(COLORS)]))
            ax.add_patch(Rectangle((0.0, -0.10 - 0.085 * i), 0.045, 0.06,
                                   transform=ax.transAxes, clip_on=False,
                                   fc=COLORS[i % len(COLORS)], ec="none"))
            ax.text(0.07, -0.07 - 0.085 * i, text, transform=ax.transAxes, fontsize=7,
                    color=INK, va="center")
    _save(fig, out)


def formats(main: pd.DataFrame, fc: pd.DataFrame, out: Path) -> None:
    if list(main["model"]) != list(fc["model"]):
        raise ValueError("main_tf_v1.csv and forced_choice.csv list different models")
    series = [("All four true/false answers right (prompt v1)", main, "D", COLORS[0]),
              ("All four forced choices right", fc, "s", COLORS[1])]
    ypos, y, family = [], 0.0, None
    for fam in main["family"]:
        if family is not None and fam != family:
            y += 0.5
        family = fam
        ypos.append(y)
        y += 1
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    for j, (label, df, marker, color) in enumerate(series):
        off = (j - 0.5) * 0.3
        for yy, (_, r) in zip(ypos, df.iterrows(), strict=True):
            ax.plot([r["pair_accuracy_ci_low"], r["pair_accuracy_ci_high"]], [yy + off] * 2,
                    color=color, lw=1.0, solid_capstyle="round", zorder=2)
            ax.plot(r["pair_accuracy"], yy + off, marker=marker, ms=4.2, color=color,
                    mec="white", mew=0.6, zorder=3, ls="none")
        ax.plot([], [], marker=marker, ms=4.5, color=color, ls="none", label=label)
    ax.axvline(ALL_FOUR_BY_CHANCE, color=INK2, ls=":", lw=0.8, zorder=1)
    ax.text(ALL_FOUR_BY_CHANCE + 0.01, -0.85, "chance, all four right", fontsize=6.5,
            color=INK2, va="center")
    ax.set_yticks(ypos)
    ax.set_yticklabels(list(main["model"]), color=INK)
    ax.set_ylim(ypos[-1] + 0.7, -1.3)
    ticks = np.arange(0, 1.01, 0.2)
    ax.set_xlim(0, 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.1f}" for t in ticks])
    n = int(main["n_pairs"].iloc[0])
    ax.set_xlabel(f"Pair accuracy on the {n} pairs (bars: 95% CI)", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK2, length=2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.38, 1.0), frameon=False, fontsize=7,
              handletextpad=0.3, borderaxespad=0.2)
    _save(fig, out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", type=Path, default=ROOT / "report/tables")
    ap.add_argument("--out", type=Path, default=ROOT / "report/figures")
    ap.add_argument("--pairs", type=Path, default=ROOT / "data/final/pairs.jsonl")
    ap.add_argument("--example-pair", default="web-328")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    main_t = pd.read_csv(args.tables / "main_tf_v1.csv")
    fc_t = pd.read_csv(args.tables / "forced_choice.csv")
    formats(main_t, fc_t, args.out / "formats.pdf")

    with args.pairs.open(encoding="utf-8") as f:
        pair = next((p for p in map(json.loads, f) if p["pair_id"] == args.example_pair), None)
    if pair is None:
        raise SystemExit(f"pair {args.example_pair} not in {args.pairs}")
    example_pair(pair, args.out / "example_pair.pdf")


if __name__ == "__main__":
    main()
