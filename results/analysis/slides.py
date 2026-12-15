#!/usr/bin/env python3
"""Slide tables (tf results, controls, forced choice) for the 7 full runs, all 421 pairs.

Values are read from each run folder's metrics_all.csv (the reference output of
src/benchmark/report.py) and every cell is cross-checked against the independent
recomputation from results.jsonl in tables/main_table.csv (written by analysis.py).
Writes slides/*.csv and slides/*.png only.   Usage: python slides.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KUMA = HERE.parent
OUT = HERE / "slides"
RUNS = [
    ("qwen2_5_vl_3b", "full_qwen2_5_vl_3b_px1024", "Qwen2.5-VL 3B", "#257de0"),
    ("qwen2_5_vl_7b", "full_qwen2_5_vl_7b_px1024", "Qwen2.5-VL 7B", "#f47230"),
    ("qwen3_vl_4b", "full_qwen3_vl_4b_vt1024", "Qwen3-VL 4B", "#00b894"),
    ("qwen3_vl_8b", "full_qwen3_vl_8b_vt1024", "Qwen3-VL 8B", "#f2a600"),
    ("internvl3_5_8b", "full_internvl3_5_8b_vt1280", "InternVL3.5 8B †", "#ee7fac"),
    ("internvl3_5_14b", "full_internvl3_5_14b_vt1280", "InternVL3.5 14B †", "#008a17"),
    ("gemma3_12b", "full_gemma3_12b_vt256", "Gemma 3 12B", "#6a4ce2"),
]
PROMPTS = ["tf_v1", "tf_v2", "tf_v3"]
DAGGER = "† InternVL3.5: under verification (chat template / preprocessing being checked)."


def ref(folder: str) -> pd.DataFrame:
    m = pd.read_csv(KUMA / folder / "metrics_all.csv")
    assert (m["subset"] == "all").all() and (m["status"] == "ok").all()
    return m


def get(m, cond, prompt, metric):
    r = m[(m["condition"] == cond) & (m["prompt_id"] == prompt) & (m["metric"] == metric)]
    assert len(r) == 1, (cond, prompt, metric)
    r = r.iloc[0]
    return r["value"], r["ci_low"], r["ci_high"]


def build():
    tf, ctl, fc = [], [], []
    for key, folder, label, _ in RUNS:
        m = ref(folder)
        n = {c: int(get(m, c, p, "n_pairs")[0]) for c, p in
             [("tf", "tf_v1"), ("tf", "tf_v2"), ("tf", "tf_v3"), ("blank", "tf_v1"),
              ("text_only", "tf_v1"), ("fc", "fc_v1")]}
        assert set(n.values()) == {421}, n
        row = {"model": label}
        for p in PROMPTS:
            row[f"{p}_PairCFHR"] = get(m, "tf", p, "cfhr")[0]
            row[f"{p}_PairCoverage"] = get(m, "tf", p, "coverage")[0]
            row[f"{p}_PairAccuracy"] = get(m, "tf", p, "accuracy")[0]
        tf.append(row)
        row = {"model": label}
        for c, nm in [("blank", "blank"), ("text_only", "text_only")]:
            v, lo, hi = get(m, c, "tf_v1", "accept_rate")
            row[f"{nm}_accept_rate"], row[f"{nm}_accept_ci_low"], row[f"{nm}_accept_ci_high"] = v, lo, hi
            row[f"{nm}_unparseable_rate"] = get(m, c, "tf_v1", "x_rate")[0]
            row[f"{nm}_cannot_tell_rate"] = get(m, c, "tf_v1", "u_rate")[0]
        ctl.append(row)
        row = {"model": label}
        for k in ["item_accuracy", "pair_accuracy"]:
            v, lo, hi = get(m, "fc", "fc_v1", k)
            row[k], row[f"{k}_ci_low"], row[f"{k}_ci_high"] = v, lo, hi
        row["a_rate"] = get(m, "fc", "fc_v1", "a_rate")[0]
        row["unparseable_rate"] = get(m, "fc", "fc_v1", "x_rate")[0]
        fc.append(row)
    return pd.DataFrame(tf), pd.DataFrame(ctl), pd.DataFrame(fc)


def crosscheck(tf, ctl, fc) -> pd.DataFrame:
    """Every table cell vs the independent recomputation (tables/main_table.csv, subset all)."""
    mt = pd.read_csv(HERE / "tables/main_table.csv")
    mt = mt[mt["subset"] == "all"].reset_index(drop=True)
    assert list(mt["model"]) == [k for k, *_ in RUNS]
    pairs = []
    for p in PROMPTS:
        for a, b in [("PairCFHR", "cfhr"), ("PairCoverage", "coverage"), ("PairAccuracy", "accuracy")]:
            pairs.append((tf, f"{p}_{a}", f"{b}_{p}"))
    for c in ["blank", "text_only"]:
        pairs += [(ctl, f"{c}_accept_rate", f"{c}_accept"), (ctl, f"{c}_accept_ci_low", f"{c}_accept_lo"),
                  (ctl, f"{c}_accept_ci_high", f"{c}_accept_hi"), (ctl, f"{c}_unparseable_rate", f"{c}_x_rate")]
    for k in ["item_accuracy", "pair_accuracy"]:
        pairs += [(fc, k, f"fc_{k}"), (fc, f"{k}_ci_low", f"fc_{k}_lo"), (fc, f"{k}_ci_high", f"fc_{k}_hi")]
    pairs += [(fc, "a_rate", "fc_a_rate"), (fc, "unparseable_rate", "fc_x_rate")]
    rows = []
    for t, col, mcol in pairs:
        for i in range(len(t)):
            a, b = float(t[col].iloc[i]), float(mt[mcol].iloc[i])
            rows.append({"model": t["model"].iloc[i], "cell": col, "metrics_all_csv": a, "recomputed": b,
                         "abs_diff": abs(a - b), "same_at_2dp": f"{a:.2f}" == f"{b:.2f}"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# Slide-sized table rendering: 13.33 in wide (16:9 slide), all text >= 12 pt at that size
# ------------------------------------------------------------------------------------------

def render(path, title, groups, sub, rows, swatches, foot_lines, col_w, model_w=3.0, row_h=0.48,
           two_line=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    fp = FontProperties(family="DejaVu Sans", size=12)
    W = model_w + sum(col_w) + 0.3
    # wrap footnote lines that do not fit at 12 pt
    lines = []
    for ln in foot_lines:
        words, cur = ln.split(" "), ""
        for w in words:
            cand = (cur + " " + w).strip()
            if TextPath((0, 0), cand, prop=fp).get_extents().width / 72 > W - 0.4 and cur:
                lines.append(cur)
                cur = w
            else:
                cur = cand
        lines.append(cur)
    rh = row_h * (1.55 if two_line else 1)
    H = 0.75 + (0.42 if groups else 0) + 0.62 + rh * len(rows) + 0.12 + 0.27 * len(lines) + 0.15
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    y = H - 0.42
    ax.text(0.15, y, title, fontsize=18, fontweight="bold", va="center", color="#191919")
    y -= 0.42
    xs = np.concatenate([[model_w], model_w + np.cumsum(col_w)])
    if groups:
        for g, start, span in groups:
            x0, x1 = xs[start], xs[start + span]
            ax.text((x0 + x1) / 2, y - 0.17, g, ha="center", va="center", fontsize=14,
                    fontweight="bold", color="#191919")
            ax.plot([x0 + 0.08, x1 - 0.08], [y - 0.36, y - 0.36], color="#999999", lw=1)
        y -= 0.42
    ax.text(0.15, y - 0.3, "Model", ha="left", va="center", fontsize=13, fontweight="bold", color="#191919")
    for j, h in enumerate(sub):
        ax.text((xs[j] + xs[j + 1]) / 2, y - 0.3, h, ha="center", va="center", fontsize=13,
                fontweight="bold", color="#191919", linespacing=1.1)
    y -= 0.62
    ax.plot([0.1, W - 0.1], [y, y], color="#191919", lw=1.4)
    for i, r in enumerate(rows):
        if i % 2 == 1:
            ax.add_patch(plt.Rectangle((0.1, y - rh), W - 0.2, rh, color="#f3f3f3", lw=0))
        ax.add_patch(plt.Rectangle((0.15, y - rh / 2 - 0.08), 0.16, 0.16, color=swatches[i], lw=0))
        ax.text(0.42, y - rh / 2, r[0], ha="left", va="center", fontsize=14, color="#191919")
        for j, c in enumerate(r[1:]):
            xc = (xs[j] + xs[j + 1]) / 2
            if "\n" in c:
                a, b = c.split("\n")
                ax.text(xc, y - rh * 0.36, a, ha="center", va="center", fontsize=14, color="#191919")
                ax.text(xc, y - rh * 0.74, b, ha="center", va="center", fontsize=12, color="#555555")
            else:
                ax.text(xc, y - rh / 2, c, ha="center", va="center", fontsize=14, color="#191919")
        y -= rh
    ax.plot([0.1, W - 0.1], [y, y], color="#191919", lw=1)
    y -= 0.12
    for ln in lines:
        ax.text(0.15, y - 0.13, ln, fontsize=12, va="center", color="#444444")
        y -= 0.27
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def f2(v):
    return f"{v:.2f}"


def main():
    OUT.mkdir(exist_ok=True)
    tf, ctl, fc = build()
    chk = crosscheck(tf, ctl, fc)
    chk.to_csv(OUT / "crosscheck_vs_recomputed.csv", index=False)
    print(f"cross-check: {len(chk)} cells, max abs diff {chk['abs_diff'].max():.2e}, "
          f"all equal at 2 dp: {chk['same_at_2dp'].all()}")
    sw = [c for *_, c in RUNS]

    # 1) tf table
    tf.round(2).to_csv(OUT / "tf_results.csv", index=False, float_format="%.2f")
    rows = [[r["model"]] + [f2(r[f"{p}_{k}"]) for p in PROMPTS
                            for k in ["PairCFHR", "PairCoverage", "PairAccuracy"]] for _, r in tf.iterrows()]
    render(OUT / "tf_results.png", "True/False results — all 421 pairs",
           [(p, 3 * i, 3) for i, p in enumerate(PROMPTS)],
           ["Pair\nCFHR", "Pair\nCoverage", "Pair\nAccuracy"] * 3, rows, sw,
           ["PairCoverage = #(AA=T ∧ BB=T) / N  ·  PairCFHR = #(covered ∧ (AB=T ∨ BA=T)) / #covered  ·  "
            "PairAccuracy = #(pattern TFTF) / N  ·  N = 421",
            "Accepted = answer True only (False and unparseable are not).   " + DAGGER],
           col_w=[1.15] * 9, model_w=2.65, row_h=0.44)

    # 3) controls table (unparseable / cannot-tell columns only if non-zero)
    xs_nonzero = any(ctl[c].ne(0).any() for c in ["blank_unparseable_rate", "text_only_unparseable_rate",
                                                     "blank_cannot_tell_rate", "text_only_cannot_tell_rate"])
    keep = ["model", "blank_accept_rate", "blank_accept_ci_low", "blank_accept_ci_high",
            "text_only_accept_rate", "text_only_accept_ci_low", "text_only_accept_ci_high"]
    if xs_nonzero:
        keep += ["blank_unparseable_rate", "text_only_unparseable_rate"]
    ctl[keep].round(2).to_csv(OUT / "controls_results.csv", index=False, float_format="%.2f")
    rows = [[r["model"],
             f2(r["blank_accept_rate"]), f2(r["text_only_accept_rate"])]
            for _, r in ctl.iterrows()]
    render(OUT / "controls_results.png", "Controls — accept rate without visual evidence (421 pairs)",
           None, ["Blank image\naccept rate", "Text only\naccept rate"], rows, sw,
           ["Accept rate = share of statements answered True (gold: False; lower is better); prompt tf_v1. "
            "Unparseable rate: 0.00 for every model.",
            DAGGER], col_w=[3.2, 3.2], model_w=3.0, row_h=0.46)

    # 5) forced-choice table
    fc.round(2).to_csv(OUT / "forced_choice_results.csv", index=False, float_format="%.2f")
    rows = [[r["model"],
             f2(r["item_accuracy"]), f2(r["pair_accuracy"]),
             f2(r["a_rate"]), f2(r["unparseable_rate"])] for _, r in fc.iterrows()]
    render(OUT / "forced_choice_results.png", "Forced choice (fc_v1) — all 421 pairs",
           None, ["Item\naccuracy", "Pair\naccuracy", "A-rate", "Unparseable\nrate"], rows, sw,
           ["Chance: item accuracy 0.50, pair accuracy 1/16 ≈ 0.06; A-rate 0.50 = no position bias.", DAGGER],
           col_w=[1.9, 1.9, 1.7, 1.9], model_w=3.0, row_h=0.46)
    return tf, ctl, fc, chk


if __name__ == "__main__":
    main()
