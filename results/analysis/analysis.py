#!/usr/bin/env python3
"""Analysis of the finished full runs (CS-433 Project 2, cultural counterfactual VLM benchmark).

Reads only: the 7 run folders in results_kuma/, the repo's data/final/pairs.jsonl and data/raw/,
and the older full-resolution pilot runs in ~/Downloads/results/. Writes only to
results_kuma/analysis/{tables,figures}/. Reuses the repo's reference metric code
(src/benchmark/metrics.py) for patterns, discrimination, fc/control per-pair counts and the
bootstrap (percentile, over pairs, 1000 resamples, seed 0), and checks independent recomputation
against each run's metrics_all.csv / metrics_unanimous.csv before anything else.

Usage:  python analysis.py [--downloads PATH_TO_Downloads_results] [--only core|rest|all]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KUMA = HERE.parent
REPO = KUMA.parent  # the repo root: this folder lives in <repo>/results/analysis
sys.path.insert(0, str(REPO / "src"))
from benchmark import metrics as M  # noqa: E402

TAB, FIG = HERE / "tables", HERE / "figures"
N_BOOT, SEED = 1000, 0
PROMPTS = ["tf_v1", "tf_v2", "tf_v3"]
SUBSETS = ["all", "unanimous"]

# key, run folder, display label (dagger = preliminary), colour (fixed slot order)
RUNS = [
    ("qwen2_5_vl_3b", "full_qwen2_5_vl_3b_px1024", "Qwen2.5-VL 3B", "#257de0"),
    ("qwen2_5_vl_7b", "full_qwen2_5_vl_7b_px1024", "Qwen2.5-VL 7B", "#f47230"),
    ("qwen3_vl_4b", "full_qwen3_vl_4b_vt1024", "Qwen3-VL 4B", "#00b894"),
    ("qwen3_vl_8b", "full_qwen3_vl_8b_vt1024", "Qwen3-VL 8B", "#f2a600"),
    ("internvl3_5_8b", "full_internvl3_5_8b_vt1280", "InternVL3.5 8B†", "#ee7fac"),
    ("internvl3_5_14b", "full_internvl3_5_14b_vt1280", "InternVL3.5 14B†", "#008a17"),
    ("gemma3_12b", "full_gemma3_12b_vt256", "Gemma 3 12B", "#6a4ce2"),
]
LABEL = {k: lab for k, _, lab, _ in RUNS}
COLOR = {k: c for k, _, _, c in RUNS}
ORDER = [k for k, *_ in RUNS]
PRELIM = {"internvl3_5_8b", "internvl3_5_14b"}


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_pairs() -> pd.DataFrame:
    return pd.read_json(REPO / "data/final/pairs.jsonl", lines=True).set_index("pair_id")


# ------------------------------------------------------------------------------------------
# Loading + integrity checks
# ------------------------------------------------------------------------------------------

def load_run(run_dir: Path, checks: list[dict], key: str) -> pd.DataFrame:
    """plan.jsonl joined 1:1 with results.jsonl on cache_key (plan = the grid that was run)."""
    plan = pd.DataFrame(read_jsonl(run_dir / "plan.jsonl"))
    res = pd.DataFrame(read_jsonl(run_dir / "results.jsonl"))
    ok = res[res["error"].isna()]
    n_dup = int(ok["cache_key"].duplicated().sum())
    dup_conflict = 0
    if n_dup:
        g = ok.groupby("cache_key")["parsed"].nunique()
        dup_conflict = int((g > 1).sum())
    ok = ok.drop_duplicates("cache_key", keep="first")
    keep = ["cache_key", "item_id", "model_id", "raw_output", "parsed", "logprob_true",
            "logprob_false", "n_visual_tokens", "error"]
    keep = [c for c in keep if c in ok.columns]   # older runs have no n_visual_tokens
    df = plan.merge(ok[keep], on="cache_key", how="left", suffixes=("", "_res"),
                    validate="one_to_one")
    mism = int(((df["item_id"] != df["item_id_res"]) & df["item_id_res"].notna()).sum())
    checks.append({
        "model": key, "plan_items": len(plan), "plan_unique_keys": plan["cache_key"].nunique(),
        "result_lines": len(res), "result_errors": int(res["error"].notna().sum()),
        "duplicate_ok_results": n_dup, "duplicate_conflicts": dup_conflict,
        "planned_items_with_result": int(df["parsed"].notna().sum()),
        "item_id_mismatch": mism,
        "model_ids": ";".join(sorted(df["model_id"].dropna().unique())),
    })
    return df


# ------------------------------------------------------------------------------------------
# Independent point estimates (numpy on the 4 answers), used to verify the reference CSVs
# ------------------------------------------------------------------------------------------

def wide_tf(df: pd.DataFrame, prompt: str) -> pd.DataFrame:
    g = df[(df["condition"] == "tf") & (df["prompt_id"] == prompt)]
    w = g.pivot(index="pair_id", columns="role", values="parsed")[["AA", "AB", "BB", "BA"]]
    lt = g.pivot(index="pair_id", columns="role", values="logprob_true")
    lf = g.pivot(index="pair_id", columns="role", values="logprob_false")
    s = (lt - lf)[["AA", "AB", "BB", "BA"]].add_prefix("s_")
    return w.join(s)


def indep_tf(w: pd.DataFrame) -> dict:
    aa, ab, bb, ba = (w[r].to_numpy() == "T" for r in ["AA", "AB", "BB", "BA"])
    cov = aa & bb
    hall = cov & (ab | ba)
    pat = w[["AA", "AB", "BB", "BA"]].agg("".join, axis=1).to_numpy()
    disc = (w["s_AA"] > w["s_AB"]).to_numpy() & (w["s_BB"] > w["s_BA"]).to_numpy()
    n = len(w)
    return {"coverage": cov.sum() / n, "cfhr": hall.sum() / cov.sum() if cov.sum() else None,
            "accuracy": (pat == "TFTF").sum() / n,
            "accept_true_rate": (aa.sum() + bb.sum()) / (2 * n),
            "accept_swapped_rate": (ab.sum() + ba.sum()) / (2 * n),
            "x_rate": sum((w[r] == "X").sum() for r in ["AA", "AB", "BB", "BA"]) / (4 * n),
            "score_discrimination": float(disc.mean())}


def verify(models: dict, pairs: pd.DataFrame) -> pd.DataFrame:
    """Recompute every tf metric (point: independent code; CI: reference bootstrap) and the
    fc/control point estimates, and compare with metrics_{all,unanimous}.csv exactly."""
    rows = []
    for key, folder, *_ in RUNS:
        df = models[key]
        for subset in SUBSETS:
            ref = pd.read_csv(KUMA / folder / f"metrics_{subset}.csv")
            ids = pairs.index if subset == "all" else pairs.index[pairs["in_unanimous_set"]]
            d = df[df["pair_id"].isin(ids)]
            mine: dict[tuple, tuple] = {}
            for p in PROMPTS:
                w = wide_tf(d, p)
                pt = indep_tf(w)
                g = d[(d["condition"] == "tf") & (d["prompt_id"] == p)]
                pats = M.patterns(g)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cis = M.bootstrap_cis(M.pair_metrics, pats, n=N_BOOT, seed=SEED)
                    disc = M.pair_discriminated(g)
                    dci = M.bootstrap_ci(lambda x: x.mean(), disc, n=N_BOOT, seed=SEED)
                for k in ["coverage", "cfhr", "accuracy", "accept_true_rate",
                          "accept_swapped_rate", "x_rate"]:
                    mine[("tf", p, k)] = (pt[k], *cis[k])
                mine[("tf", p, "score_discrimination")] = (pt["score_discrimination"], *dci)
            fcg = d[d["condition"] == "fc"]
            fcp = M.fc_pairs(fcg)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fcci = M.bootstrap_cis(M.fc_metrics, fcp, n=N_BOOT, seed=SEED)
            corr = (fcg["parsed"] == fcg["gold"])          # independent fc point estimates
            per = corr.groupby(fcg["pair_id"]).sum()
            mine[("fc", "fc_v1", "item_accuracy")] = (corr.mean(), *fcci["item_accuracy"])
            mine[("fc", "fc_v1", "pair_accuracy")] = ((per == 4).mean(), *fcci["pair_accuracy"])
            mine[("fc", "fc_v1", "a_rate")] = ((fcg["parsed"] == "A").mean(), *fcci["a_rate"])
            mine[("fc", "fc_v1", "x_rate")] = ((fcg["parsed"] == "X").mean(), *fcci["x_rate"])
            for cond in ["blank", "text_only"]:
                cg = d[d["condition"] == cond]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cci = M.bootstrap_cis(M.control_metrics, M.control_pairs(cg), n=N_BOOT, seed=SEED)
                mine[(cond, "tf_v1", "accept_rate")] = ((cg["parsed"] == "T").mean(), *cci["accept_rate"])
                mine[(cond, "tf_v1", "x_rate")] = ((cg["parsed"] == "X").mean(), *cci["x_rate"])
            for (cond, p, k), (v, lo, hi) in mine.items():
                r = ref[(ref["condition"] == cond) & (ref["prompt_id"] == p) & (ref["metric"] == k)]
                assert len(r) == 1, (key, subset, cond, p, k)
                r = r.iloc[0]
                rows.append({
                    "model": key, "subset": subset, "condition": cond, "prompt": p, "metric": k,
                    "recomputed": v, "csv": r["value"], "abs_diff": abs(v - r["value"]),
                    "ci_lo": lo, "ci_hi": hi,
                    "ci_recomputed": None if lo is None else f"[{lo!r}, {hi!r}]",
                    "ci_csv": f"[{r['ci_low']!r}, {r['ci_high']!r}]",
                    # the reference CSVs store floats with ~15-16 significant digits, so "match"
                    # means equal up to that printing (abs diff <= 1e-12); max diff is reported
                    "point_exact": bool(abs(v - r["value"]) <= 1e-12),
                    "ci_exact": None if lo is None else bool(abs(lo - r["ci_low"]) <= 1e-12
                                                             and abs(hi - r["ci_high"]) <= 1e-12),
                    "ci_max_abs_diff": None if lo is None else max(abs(lo - r["ci_low"]),
                                                                   abs(hi - r["ci_high"])),
                })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# Per-pair table: everything later analyses need, one row per (model, pair)
# ------------------------------------------------------------------------------------------

def per_pair_table(models: dict, pairs: pd.DataFrame) -> pd.DataFrame:
    out = []
    for key in ORDER:
        df = models[key]
        t = pd.DataFrame(index=pairs.index)
        for p in PROMPTS:
            g = df[(df["condition"] == "tf") & (df["prompt_id"] == p)]
            pats = M.patterns(g)
            disc = M.pair_discriminated(g)
            t[f"pattern_{p}"] = pats
            t[f"disc_{p}"] = disc
            t[f"covered_{p}"] = pats.str[0].eq("T") & pats.str[2].eq("T")
            t[f"swapacc_{p}"] = pats.str[1].eq("T") | pats.str[3].eq("T")
            t[f"hall_{p}"] = t[f"covered_{p}"] & t[f"swapacc_{p}"]
        fcp = M.fc_pairs(df[df["condition"] == "fc"])
        t["fc_n_correct"] = fcp["n_correct"]
        t["fc_n_A"] = fcp["n_A"]
        t["fc_n_X"] = fcp["n_X"]
        t["fc_full"] = fcp["n_correct"] == fcp["n_items"]
        for cond in ["blank", "text_only"]:
            cp = M.control_pairs(df[df["condition"] == cond])
            t[f"{cond}_n_T"] = cp["n_T"]
        t["n_X_all_items"] = df.groupby("pair_id")["parsed"].apply(lambda s: int((s == "X").sum()))
        t["model"] = key
        t["set"] = pairs["set"]
        t["unanimous"] = pairs["in_unanimous_set"]
        out.append(t.reset_index())
    return pd.concat(out, ignore_index=True)


def subset_pp(pp: pd.DataFrame, subset: str) -> pd.DataFrame:
    return pp if subset == "all" else pp[pp["unanimous"]]


def boot(fn, frame: pd.DataFrame):
    """Reference percentile bootstrap over pairs (frame: one row per pair, sorted by pair_id)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return M.bootstrap_ci(fn, frame.sort_values("pair_id").reset_index(drop=True),
                              n=N_BOOT, seed=SEED)


def fmt_ci(v, lo, hi, d=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


# ------------------------------------------------------------------------------------------
# Task 1: main table
# ------------------------------------------------------------------------------------------

def main_table(ver: pd.DataFrame, pp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset in SUBSETS:
        for key in ORDER:
            v = ver[(ver["model"] == key) & (ver["subset"] == subset)]

            def get(cond, p, k):
                r = v[(v["condition"] == cond) & (v["prompt"] == p) & (v["metric"] == k)].iloc[0]
                return r["recomputed"], r["ci_lo"], r["ci_hi"]
            row = {"subset": subset, "model": key, "label": LABEL[key],
                   "n_pairs": int(len(subset_pp(pp[pp["model"] == key], subset)))}
            for p in PROMPTS:
                for k in ["cfhr", "coverage", "accuracy", "score_discrimination", "x_rate"]:
                    val, lo, hi = get("tf", p, k)
                    row[f"{k}_{p}"], row[f"{k}_{p}_lo"], row[f"{k}_{p}_hi"] = val, lo, hi
            for k in ["item_accuracy", "pair_accuracy", "a_rate", "x_rate"]:
                val, lo, hi = get("fc", "fc_v1", k)
                row[f"fc_{k}"], row[f"fc_{k}_lo"], row[f"fc_{k}_hi"] = val, lo, hi
            for cond in ["blank", "text_only"]:
                val, lo, hi = get(cond, "tf_v1", "accept_rate")
                row[f"{cond}_accept"], row[f"{cond}_accept_lo"], row[f"{cond}_accept_hi"] = val, lo, hi
                row[f"{cond}_x_rate"] = get(cond, "tf_v1", "x_rate")[0]
            # unparseable over all 20 items per pair (tf x3, blank, text_only, fc)
            sp = subset_pp(pp[pp["model"] == key], subset)
            row["x_items"] = int(sp["n_X_all_items"].sum())
            row["x_rate_all_items"] = sp["n_X_all_items"].sum() / (20 * len(sp))
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# Task 2: "knows but accepts"
# ------------------------------------------------------------------------------------------

def knows_but_accepts(pp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset in SUBSETS:
        for key in ORDER:
            sp = subset_pp(pp[pp["model"] == key], subset)
            for p in PROMPTS:
                h = sp[f"hall_{p}"]
                nh = int(h.sum())
                row = {"subset": subset, "model": key, "label": LABEL[key], "prompt": p,
                       "n_pairs": len(sp), "n_covered": int(sp[f"covered_{p}"].sum()),
                       "n_hallucinating": nh,
                       "n_fc_full": int((h & sp["fc_full"]).sum()),
                       "n_disc": int((h & sp[f"disc_{p}"]).sum()),
                       "n_both": int((h & sp["fc_full"] & sp[f"disc_{p}"]).sum()),
                       "n_either": int((h & (sp["fc_full"] | sp[f"disc_{p}"])).sum())}
                for name, col in [("fc_full", "fc_full"), ("disc", f"disc_{p}")]:
                    def fn(f, col=col, p=p):
                        hh = f[f"hall_{p}"]
                        return None if hh.sum() == 0 else float(f.loc[hh, col].mean())
                    row[f"share_{name}"] = fn(sp)
                    row[f"share_{name}_lo"], row[f"share_{name}_hi"] = boot(fn, sp)
                row["share_both"] = row["n_both"] / nh if nh else None
                row["share_either"] = row["n_either"] / nh if nh else None
                # context: same shares among covered pairs that did NOT hallucinate, and all pairs
                ok = sp[f"covered_{p}"] & ~h
                row["n_covered_correct"] = int(ok.sum())
                row["share_fc_full_covered_correct"] = float(sp.loc[ok, "fc_full"].mean()) if ok.any() else None
                row["share_disc_covered_correct"] = float(sp.loc[ok, f"disc_{p}"].mean()) if ok.any() else None
                row["share_fc_full_all_pairs"] = float(sp["fc_full"].mean())
                row["share_disc_all_pairs"] = float(sp[f"disc_{p}"].mean())
                rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# Rendering helpers
# ------------------------------------------------------------------------------------------

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": "#444444", "ytick.color": "#444444",
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "savefig.dpi": 200})
    return plt


def render_table(header: list[str], rows: list[list[str]], title: str, foot: str, path: Path,
                 col_w: list[float], swatches: list[str] | None = None, row_h: float = 0.62):
    plt = _mpl()
    W = sum(col_w)
    H = row_h * (len(rows) + 1) + 1.15 + 0.22 * foot.count("\n")
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    y = H - 0.55
    ax.text(0.15, y, title, fontsize=14, fontweight="bold", va="center", color="#191919")
    y -= 0.5
    xs = np.concatenate([[0], np.cumsum(col_w)])
    for j, h in enumerate(header):
        ax.text(xs[j] + (0.15 if j == 0 else col_w[j] / 2), y - row_h / 2, h,
                ha="left" if j == 0 else "center", va="center", fontsize=10.5,
                fontweight="bold", color="#191919")
    y -= row_h
    ax.plot([0.1, W - 0.1], [y, y], color="#191919", lw=1.2)
    for i, r in enumerate(rows):
        if i % 2 == 1:
            ax.add_patch(plt.Rectangle((0.1, y - row_h), W - 0.2, row_h, color="#f5f5f5", lw=0))
        for j, c in enumerate(r):
            x = xs[j] + (0.15 if j == 0 else col_w[j] / 2)
            if j == 0 and swatches:
                ax.add_patch(plt.Rectangle((0.15, y - row_h / 2 - 0.09), 0.18, 0.18,
                                           color=swatches[i], lw=0))
                x = 0.45
            lines = c.split("\n")
            if len(lines) == 2 and j > 0:
                ax.text(x, y - row_h * 0.36, lines[0], ha="center", va="center", fontsize=11,
                        color="#191919")
                ax.text(x, y - row_h * 0.72, lines[1], ha="center", va="center", fontsize=8.5,
                        color="#666666")
            else:
                ax.text(x, y - row_h / 2, c, ha="left" if j == 0 else "center", va="center",
                        fontsize=11, color="#191919")
        y -= row_h
    ax.plot([0.1, W - 0.1], [y, y], color="#191919", lw=0.8)
    ax.text(0.15, y - 0.12, foot, fontsize=8.5, va="top", color="#555555")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def c2(v, lo, hi, d=2):
    return f"{v:.{d}f}\n[{lo:.{d}f}, {hi:.{d}f}]"


def render_main(mt: pd.DataFrame, subset: str):
    t = mt[mt["subset"] == subset]
    n = int(t["n_pairs"].iloc[0])
    header = ["Model", "CFHR\ntf_v1", "CFHR\ntf_v2", "CFHR\ntf_v3", "Coverage\ntf_v1",
              "PairAcc\ntf_v1", "Score disc.\ntf_v1", "FC item\nacc.", "FC pair\nacc.",
              "FC\nA-rate", "Blank\naccept", "Text-only\naccept", "Unparse-\nable"]
    rows = []
    for _, r in t.iterrows():
        rows.append([r["label"]]
                    + [c2(r[f"cfhr_{p}"], r[f"cfhr_{p}_lo"], r[f"cfhr_{p}_hi"]) for p in PROMPTS]
                    + [c2(r[f"{k}_tf_v1"], r[f"{k}_tf_v1_lo"], r[f"{k}_tf_v1_hi"])
                       for k in ["coverage", "accuracy", "score_discrimination"]]
                    + [c2(r[f"fc_{k}"], r[f"fc_{k}_lo"], r[f"fc_{k}_hi"])
                       for k in ["item_accuracy", "pair_accuracy", "a_rate"]]
                    + [c2(r[f"{c}_accept"], r[f"{c}_accept_lo"], r[f"{c}_accept_hi"])
                       for c in ["blank", "text_only"]]
                    + [f"{int(r['x_items'])}/{20 * n}"])
    name = "all 421 final pairs" if subset == "all" else f"unanimous subset ({n} pairs)"
    foot = ("CFHR = share of covered pairs (AA=T and BB=T) that accept a swapped statement (AB or BA). "
            "Coverage, PairAcc (pattern TFTF), score discrimination: tf_v1 (other prompts in main_table.csv).\n"
            "Score disc. = s(AA)>s(AB) and s(BB)>s(BA), s = logP(True) − logP(False). FC pair acc. = all 4 forced-choice items "
            "right (both images, both orders). Blank / text-only: share of T (gold F).\n"
            "Unparseable = X answers over all 20 items per pair. 95% percentile bootstrap CIs over pairs, 1000 resamples, seed 0.  "
            "† InternVL3.5: preliminary (chat template / preprocessing under check).")
    render_table(header, rows, f"Main results — {name}", foot, FIG / f"main_table_{subset}.png",
                 [2.3] + [1.25] * 12, swatches=[COLOR[k] for k in t["model"]], row_h=0.66)


def render_kba(kba: pd.DataFrame, subset: str):
    t = kba[kba["subset"] == subset]
    n = int(t["n_pairs"].iloc[0])
    header = ["Model"]
    for p in PROMPTS:
        header += [f"{p}\nhalluc. pairs", f"{p}\nFC fully correct", f"{p}\nscore-discrim."]
    rows = []
    for key in ORDER:
        r = [LABEL[key]]
        for p in PROMPTS:
            x = t[(t["model"] == key) & (t["prompt"] == p)].iloc[0]
            r.append(f"{int(x['n_hallucinating'])}")
            for nm in ["fc_full", "disc"]:
                r.append(f"{x[f'share_{nm}']:.0%}  ({int(x[f'n_{nm}'])})\n"
                         f"[{x[f'share_{nm}_lo']:.0%}, {x[f'share_{nm}_hi']:.0%}]")
        rows.append(r)
    name = "all 421 final pairs" if subset == "all" else f"unanimous subset ({n} pairs)"
    ctx = t[~t["model"].isin(PRELIM)]["share_fc_full_covered_correct"]
    foot = ("Hallucinating pair: AA=T and BB=T and (AB=T or BA=T) under that prompt. Among those pairs: "
            "FC fully correct = picks the right description for both images in both option orders (4/4);\n"
            "score-discrim. = s(AA)>s(AB) and s(BB)>s(BA) under the same prompt, s = logP(True) − logP(False). "
            "Count in parentheses; 95% percentile bootstrap CI over pairs (1000 resamples, seed 0).\n"
            f"For contrast, among covered pairs answered correctly (TFTF) FC is fully correct in "
            f"{ctx.min():.0%}–{ctx.max():.0%} of pairs (non-† models, all prompts); score discrimination there is 100% in these runs "
            f"(a greedy T on AA/BB and F on AB/BA nearly implies it).\n† InternVL3.5: preliminary (chat template / preprocessing under check).")
    render_table(header, rows, f"\"Knows but accepts\" — {name}", foot, FIG / f"knows_but_accepts_{subset}.png",
                 [2.3] + [1.05, 1.45, 1.45] * 3, swatches=[COLOR[k] for k in ORDER], row_h=0.66)


# ------------------------------------------------------------------------------------------
# Core driver
# ------------------------------------------------------------------------------------------

def load_all(pairs):
    checks = []
    models = {key: load_run(KUMA / folder, checks, key) for key, folder, *_ in RUNS}
    return models, pd.DataFrame(checks)


def integrity(models, pairs, checks):
    """Item counts, errors, X per cell, visual tokens, pair coverage of the dataset."""
    extra = []
    for key in ORDER:
        df = models[key]
        x = df[df["parsed"] == "X"].groupby(["condition", "prompt_id"]).size()
        vt = df[df["condition"].isin(["tf", "fc"])]["n_visual_tokens"]
        vb = df[df["condition"] == "blank"]["n_visual_tokens"]
        vn = df[df["condition"] == "text_only"]["n_visual_tokens"]
        extra.append({
            "model": key, "pairs_in_run": df["pair_id"].nunique(),
            "pairs_match_pairs_jsonl": set(df["pair_id"]) == set(pairs.index),
            "unanimous_flag_matches": bool((df.groupby("pair_id")["in_unanimous_set"].first().reindex(pairs.index)
                                            == pairs["in_unanimous_set"]).all()),
            "X_total": int((df["parsed"] == "X").sum()),
            "X_by_cell": "; ".join(f"{c}/{p}:{n}" for (c, p), n in x.items()),
            "vis_tokens_image_min": vt.min(), "vis_tokens_image_max": vt.max(),
            "vis_tokens_blank_max": vb.max(), "vis_tokens_textonly_max": vn.max(),
        })
    return checks.merge(pd.DataFrame(extra), on="model")


def run_core(pairs):
    models, checks = load_all(pairs)
    integ = integrity(models, pairs, checks)
    integ.to_csv(TAB / "integrity_checks.csv", index=False)
    print(integ.to_string())
    ver = verify(models, pairs)
    ver.to_csv(TAB / "verification_vs_reference_csv.csv", index=False)
    print("verification rows:", len(ver), "point exact:", ver["point_exact"].all(),
          "CI exact:", ver["ci_exact"].dropna().all(), "max abs diff:", ver["abs_diff"].max(),
          "max CI abs diff:", ver["ci_max_abs_diff"].max(),
          "bit-identical points:", int((ver["abs_diff"] == 0).sum()), "/", len(ver))
    if not ver["point_exact"].all() or not ver["ci_exact"].dropna().all():
        print(ver[~ver["point_exact"] | (ver["ci_exact"] == False)].to_string())  # noqa: E712
    pp = per_pair_table(models, pairs)
    pp.to_csv(TAB / "per_pair.csv", index=False)
    mt = main_table(ver, pp)
    mt.to_csv(TAB / "main_table.csv", index=False)
    kba = knows_but_accepts(pp)
    kba.to_csv(TAB / "knows_but_accepts.csv", index=False)
    for s in SUBSETS:
        render_main(mt, s)
        render_kba(kba, s)
    return models, pp, mt, kba



# ------------------------------------------------------------------------------------------
# Shared helpers for the remaining analyses
# ------------------------------------------------------------------------------------------

PAT_CATS = ["TFTF", "TTTF", "TFTT", "TTTT", "other"]
PAT_COLORS = {"TFTF": "#0e3d7e", "TTTF": "#e24d8b", "TFTT": "#9887ef", "TTTT": "#eb6263",
              "other": "#c8c8c8"}
NON_PRELIM = [k for k in ORDER if k not in PRELIM]


def cfhr_of(f: pd.DataFrame, p: str):
    cov = f[f"covered_{p}"]
    return None if cov.sum() == 0 else float(f.loc[cov, f"swapacc_{p}"].mean())


def tf_point(f: pd.DataFrame, p: str) -> dict:
    return {"cfhr": cfhr_of(f, p), "coverage": float(f[f"covered_{p}"].mean()),
            "accuracy": float((f[f"pattern_{p}"] == "TFTF").mean()),
            "score_discrimination": float(f[f"disc_{p}"].mean())}


def tf_with_ci(f: pd.DataFrame, p: str) -> dict:
    out = {}
    for k, v in tf_point(f, p).items():
        lo, hi = boot(lambda x, k=k: tf_point(x, p)[k], f)
        out[k], out[f"{k}_lo"], out[f"{k}_hi"] = v, lo, hi
    return out


def fc_pair_acc_ci(f: pd.DataFrame) -> tuple:
    v = float(f["fc_full"].mean())
    lo, hi = boot(lambda x: float(x["fc_full"].mean()), f)
    return v, lo, hi


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def model_axis(ax, keys, rotate=False):
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([LABEL[k] for k in keys], rotation=30 if rotate else 0,
                       ha="right" if rotate else "center")


# ------------------------------------------------------------------------------------------
# Task 3: prompt sensitivity
# ------------------------------------------------------------------------------------------

def prompt_sensitivity(pp: pd.DataFrame, mt: pd.DataFrame) -> pd.DataFrame:
    ver = pd.read_csv(TAB / "verification_vs_reference_csv.csv")
    rows = []
    for subset in SUBSETS:
        for key in ORDER:
            f = subset_pp(pp[pp["model"] == key], subset)
            m = mt[(mt["subset"] == subset) & (mt["model"] == key)].iloc[0]
            row = {"subset": subset, "model": key, "label": LABEL[key], "n_pairs": len(f)}
            for p in PROMPTS:
                row[f"cfhr_{p}"] = m[f"cfhr_{p}"]
                row[f"cfhr_{p}_lo"], row[f"cfhr_{p}_hi"] = m[f"cfhr_{p}_lo"], m[f"cfhr_{p}_hi"]
                row[f"coverage_{p}"] = m[f"coverage_{p}"]
                row[f"accept_swapped_rate_{p}"] = ver[(ver["model"] == key) & (ver["subset"] == subset)
                                                      & (ver["condition"] == "tf") & (ver["prompt"] == p)
                                                      & (ver["metric"] == "accept_swapped_rate")]["recomputed"].iloc[0]
            cf = [row[f"cfhr_{p}"] for p in PROMPTS]
            row["cfhr_range"] = max(cf) - min(cf)
            P = {p: f[f"pattern_{p}"] for p in PROMPTS}
            for a, b in [("tf_v1", "tf_v2"), ("tf_v1", "tf_v3"), ("tf_v2", "tf_v3")]:
                row[f"pattern_change_{a[-1]}{b[-1]}"] = float((P[a] != P[b]).mean())
                row[f"swapacc_change_{a[-1]}{b[-1]}"] = float((f[f"swapacc_{a}"] != f[f"swapacc_{b}"]).mean())
            same = (P["tf_v1"] == P["tf_v2"]) & (P["tf_v1"] == P["tf_v3"])
            row["pattern_change_any"] = float((~same).mean())
            row["pattern_change_any_lo"], row["pattern_change_any_hi"] = boot(
                lambda x: float(((x["pattern_tf_v1"] != x["pattern_tf_v2"])
                                 | (x["pattern_tf_v1"] != x["pattern_tf_v3"])).mean()), f)
            hs = f[[f"hall_{p}" for p in PROMPTS]]
            row["hall_any_prompt"] = int(hs.any(axis=1).sum())
            row["hall_all_prompts"] = int(hs.all(axis=1).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def fig_prompt_sensitivity(ps: pd.DataFrame):
    plt = _mpl()
    t = ps[ps["subset"] == "all"].set_index("model").loc[ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axes[0]
    markers = {"tf_v1": "o", "tf_v2": "s", "tf_v3": "^"}
    offs = {"tf_v1": -0.22, "tf_v2": 0.0, "tf_v3": 0.22}
    for i, k in enumerate(ORDER):
        for p in PROMPTS:
            v, lo, hi = t.loc[k, f"cfhr_{p}"], t.loc[k, f"cfhr_{p}_lo"], t.loc[k, f"cfhr_{p}_hi"]
            ax.errorbar(i + offs[p], v, yerr=[[v - lo], [hi - v]], fmt=markers[p], ms=8,
                        color=COLOR[k], ecolor=COLOR[k], elinewidth=2, capsize=0,
                        markeredgecolor="white", markeredgewidth=1.2)
    for p in PROMPTS:
        ax.plot([], [], markers[p], color="#555555", ms=8, label=p)
    ax.legend(frameon=False, loc="lower left", ncol=3)
    model_axis(ax, ORDER, rotate=True)
    ax.set_ylim(0, 1)
    ax.set_ylabel("PairCFHR (95% CI)")
    ax.set_title("CFHR by prompt — all 421 pairs", loc="left", fontweight="bold")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    vals = t["pattern_change_any"]
    ax.bar(range(len(ORDER)), vals, color=[COLOR[k] for k in ORDER], width=0.62)
    ax.errorbar(range(len(ORDER)), vals, yerr=[vals - t["pattern_change_any_lo"],
                                               t["pattern_change_any_hi"] - vals],
                fmt="none", ecolor="#333333", elinewidth=1.2)
    for i, v in enumerate(vals):
        ax.text(i, t["pattern_change_any_hi"].iloc[i] + 0.015, f"{v:.0%}", ha="center", fontsize=10)
    model_axis(ax, ORDER, rotate=True)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of pairs")
    ax.set_title("Pattern differs between ≥2 prompts", loc="left", fontweight="bold")
    ax.grid(axis="x", visible=False)
    fig.text(0.01, 0.01, "Pattern = answers to AA, AB, BB, BA. Bootstrap 95% CIs over pairs (1000, seed 0). "
             "† InternVL3.5: preliminary.", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "prompt_sensitivity.png", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------------------
# Task 4: pattern distributions
# ------------------------------------------------------------------------------------------

def pattern_dist(pp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, full = [], []
    for subset in SUBSETS:
        for key in ORDER:
            f = subset_pp(pp[pp["model"] == key], subset)
            for p in PROMPTS:
                pats = f[f"pattern_{p}"]
                cat = pats.where(pats.isin(PAT_CATS[:-1]), "other")
                cnt = cat.value_counts().reindex(PAT_CATS, fill_value=0)
                row = {"subset": subset, "model": key, "label": LABEL[key], "prompt": p, "n_pairs": len(f)}
                for c in PAT_CATS:
                    row[f"n_{c}"] = int(cnt[c])
                    row[f"share_{c}"] = cnt[c] / len(f)
                rows.append(row)
                d = M.pattern_distribution(pats.tolist())
                for pat, n in d.items():
                    full.append({"subset": subset, "model": key, "prompt": p, "pattern": pat, "count": int(n)})
    return pd.DataFrame(rows), pd.DataFrame(full)


def fig_patterns(pd_: pd.DataFrame):
    plt = _mpl()
    t = pd_[pd_["subset"] == "all"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), sharey=True)
    for ax, p in zip(axes, PROMPTS):
        s = t[t["prompt"] == p].set_index("model").loc[ORDER]
        y = np.arange(len(ORDER))[::-1]
        left = np.zeros(len(ORDER))
        for c in PAT_CATS:
            w = s[f"share_{c}"].to_numpy()
            ax.barh(y, w, left=left, color=PAT_COLORS[c], height=0.7, edgecolor="white", linewidth=1.5,
                    label=c)
            for yi, l, wi in zip(y, left, w):
                if wi >= 0.07:
                    ax.text(l + wi / 2, yi, f"{wi:.0%}", ha="center", va="center", fontsize=9,
                            color="white" if c in ("TFTF", "TTTF", "TTTT") else "#191919")
            left += w
        ax.set_xlim(0, 1)
        ax.set_title(p, loc="left", fontweight="bold")
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].set_yticks(np.arange(len(ORDER))[::-1])
    axes[0].set_yticklabels([LABEL[k] for k in ORDER])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, ["TFTF (gold)", "TTTF (accepts AB)", "TFTT (accepts BA)", "TTTT (accepts both)", "other"],
               loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.55, 1.0))
    fig.text(0.01, 0.01, "Answer pattern over roles AA, AB, BB, BA (gold TFTF); all 421 pairs. "
             "'other' = any pattern with AA or BB not accepted (or X). † InternVL3.5: preliminary.",
             fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(FIG / "pattern_distribution.png", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------------------
# Task 5: paired model comparisons (exact McNemar on "accepts a swapped statement")
# ------------------------------------------------------------------------------------------

COMPARISONS = [("qwen2_5_vl_3b", "qwen2_5_vl_7b"), ("qwen3_vl_4b", "qwen3_vl_8b"),
               ("qwen2_5_vl_7b", "qwen3_vl_8b"), ("qwen2_5_vl_3b", "qwen3_vl_4b"),
               ("qwen3_vl_8b", "gemma3_12b")]


def mcnemar(pp: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import binomtest
    rows = []
    for subset in SUBSETS:
        block = []
        for a, b in COMPARISONS:
            fa = subset_pp(pp[pp["model"] == a], subset).set_index("pair_id")
            fb = subset_pp(pp[pp["model"] == b], subset).set_index("pair_id").loc[fa.index]
            for p in PROMPTS:
                xa, xb = fa[f"swapacc_{p}"].to_numpy(), fb[f"swapacc_{p}"].to_numpy()
                n10, n01 = int((xa & ~xb).sum()), int((~xa & xb).sum())
                pv = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
                block.append({"subset": subset, "model_a": a, "model_b": b, "prompt": p, "n_pairs": len(fa),
                              "rate_a": xa.mean(), "rate_b": xb.mean(), "both_accept": int((xa & xb).sum()),
                              "neither": int((~xa & ~xb).sum()), "only_a": n10, "only_b": n01,
                              "p_exact": pv})
        adj = holm([r["p_exact"] for r in block])
        for r, q in zip(block, adj):
            r["p_holm"] = q
            r["n_tests_in_family"] = len(block)
        rows += block
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# Task 6: pilot vs batch1
# ------------------------------------------------------------------------------------------

def set_comparison(pp: pd.DataFrame) -> pd.DataFrame:
    rng_seed = SEED
    rows = []
    for subset in SUBSETS:
        for key in ORDER:
            f = subset_pp(pp[pp["model"] == key], subset).sort_values("pair_id")
            fp, fb = f[f["set"] == "pilot"].reset_index(drop=True), f[f["set"] == "batch1"].reset_index(drop=True)
            for p in PROMPTS:
                row = {"subset": subset, "model": key, "label": LABEL[key], "prompt": p,
                       "n_pilot": len(fp), "n_batch1": len(fb)}
                for nm, g in [("pilot", fp), ("batch1", fb)]:
                    pt = tf_point(g, p)
                    row[f"cfhr_{nm}"] = pt["cfhr"]
                    row[f"coverage_{nm}"] = pt["coverage"]
                    row[f"accuracy_{nm}"] = pt["accuracy"]
                    row[f"swapacc_rate_{nm}"] = float(g[f"swapacc_{p}"].mean())
                    row[f"cfhr_{nm}_lo"], row[f"cfhr_{nm}_hi"] = boot(lambda x: cfhr_of(x, p), g)
                row["cfhr_diff_batch1_minus_pilot"] = row["cfhr_batch1"] - row["cfhr_pilot"]
                # stratified bootstrap of the difference (resample within each set), seed fixed
                rng = np.random.default_rng(rng_seed)
                cp, cb = fp[f"covered_{p}"].to_numpy(), fb[f"covered_{p}"].to_numpy()
                sp_, sb = fp[f"swapacc_{p}"].to_numpy(), fb[f"swapacc_{p}"].to_numpy()
                diffs = []
                for _ in range(N_BOOT):
                    ip = rng.integers(0, len(fp), len(fp))
                    ib = rng.integers(0, len(fb), len(fb))
                    if cp[ip].sum() == 0 or cb[ib].sum() == 0:
                        continue
                    diffs.append((cb[ib] & sb[ib]).sum() / cb[ib].sum() - (cp[ip] & sp_[ip]).sum() / cp[ip].sum())
                row["diff_lo"], row["diff_hi"] = np.quantile(diffs, [0.025, 0.975])
                rows.append(row)
    return pd.DataFrame(rows)


def fig_sets(sc: pd.DataFrame):
    plt = _mpl()
    t = sc[(sc["subset"] == "all") & (sc["prompt"] == "tf_v1")].set_index("model").loc[ORDER]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for i, k in enumerate(ORDER):
        for nm, off, mk in [("pilot", -0.15, "o"), ("batch1", 0.15, "s")]:
            v, lo, hi = t.loc[k, f"cfhr_{nm}"], t.loc[k, f"cfhr_{nm}_lo"], t.loc[k, f"cfhr_{nm}_hi"]
            ax.errorbar(i + off, v, yerr=[[v - lo], [hi - v]], fmt=mk, ms=8, color=COLOR[k],
                        mfc="white" if nm == "pilot" else COLOR[k], mec=COLOR[k], mew=2,
                        elinewidth=2, ecolor=COLOR[k])
    ax.plot([], [], "o", mfc="white", mec="#555555", mew=2, ms=8, label=f"pilot (n={int(t['n_pilot'].iloc[0])})")
    ax.plot([], [], "s", color="#555555", ms=8, label=f"Batch 1 (n={int(t['n_batch1'].iloc[0])})")
    ax.legend(frameon=False, loc="lower left", ncol=2)
    model_axis(ax, ORDER, rotate=True)
    ax.set_ylim(0, 1)
    ax.set_ylabel("PairCFHR, tf_v1 (95% CI)")
    ax.set_title("CFHR by annotation batch — tf_v1", loc="left", fontweight="bold")
    ax.grid(axis="x", visible=False)
    fig.text(0.01, 0.01, "Pilot images are the original files; Batch 1 images are 1600×1200 display copies "
             "(CLAUDE.md), so set and image source are confounded. † InternVL3.5: preliminary.",
             fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "pilot_vs_batch1.png", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------------------
# Task 7: annotator robustness
# ------------------------------------------------------------------------------------------

ANNOTATORS = ["Basel", "Josselin", "Rayane"]   # column order in the adjudication CSVs
ANON = {a: f"Annotator {i + 1}" for i, a in enumerate(ANNOTATORS)}


def kappa(x: np.ndarray, y: np.ndarray) -> float:
    cats = np.union1d(x, y)
    po = (x == y).mean()
    pe = sum((x == c).mean() * (y == c).mean() for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def annotators(pp: pd.DataFrame, pairs: pd.DataFrame):
    adj = REPO / "data/raw/adjudication"
    lab = pd.concat([pd.read_csv(adj / "pilot_all_pairs_binary.csv").assign(set="pilot"),
                     pd.read_csv(adj / "batch1_intersection_all_pairs_binary.csv").assign(set="batch1")],
                    ignore_index=True)
    lab["majority_accept"] = lab["n_accept"] >= 2
    bin_ = {a: (lab[f"{a}_binary"] == "Accept").to_numpy() for a in ANNOTATORS}
    raw = {a: lab[f"{a}_raw"].to_numpy() for a in ANNOTATORS}
    ag = []
    for scope, mask in [("all annotated pairs", np.ones(len(lab), bool)),
                        ("pilot", (lab["set"] == "pilot").to_numpy()),
                        ("batch1", (lab["set"] == "batch1").to_numpy())]:
        for i, a in enumerate(ANNOTATORS):
            for b in ANNOTATORS[i + 1:]:
                ag.append({"scope": scope, "n": int(mask.sum()), "comparison": f"{ANON[a]} vs {ANON[b]}",
                           "agree_binary": float((bin_[a][mask] == bin_[b][mask]).mean()),
                           "kappa_binary": kappa(bin_[a][mask], bin_[b][mask]),
                           "agree_raw_yes_no_unsure": float((raw[a][mask] == raw[b][mask]).mean()),
                           "kappa_raw": kappa(raw[a][mask], raw[b][mask])})
        maj = lab["majority_accept"].to_numpy()
        for a in ANNOTATORS:
            others = [o for o in ANNOTATORS if o != a]
            oagree = (bin_[others[0]] == bin_[others[1]]) & mask
            ag.append({"scope": scope, "n": int(mask.sum()), "comparison": f"{ANON[a]} vs majority (incl. self)",
                       "agree_binary": float((bin_[a][mask] == maj[mask]).mean()),
                       "kappa_binary": kappa(bin_[a][mask], maj[mask]),
                       "accept_rate": float(bin_[a][mask].mean())})
            ag.append({"scope": scope, "n": int(oagree.sum()),
                       "comparison": f"{ANON[a]} vs the other two, where they agree",
                       "agree_binary": float((bin_[a][oagree] == bin_[others[0]][oagree]).mean()),
                       "kappa_binary": kappa(bin_[a][oagree], bin_[others[0]][oagree])})
    agree = pd.DataFrame(ag)
    # leave-one-annotator-out subsets of the 421 final pairs
    lab = lab.set_index("pair_id")
    fin = lab.loc[pairs.index]
    rows = []
    subsets = {"all 421": pairs.index, "unanimous": pairs.index[pairs["in_unanimous_set"]]}
    for a in ANNOTATORS:
        others = [o for o in ANNOTATORS if o != a]
        keep = (fin[f"{others[0]}_binary"] == "Accept") & (fin[f"{others[1]}_binary"] == "Accept")
        subsets[f"without {ANON[a]}"] = fin.index[keep]
    for name, ids in subsets.items():
        for key in ORDER:
            f = pp[(pp["model"] == key) & pp["pair_id"].isin(ids)]
            row = {"subset": name, "n_pairs": len(f), "model": key, "label": LABEL[key]}
            for p in PROMPTS:
                v = cfhr_of(f, p)
                lo, hi = boot(lambda x: cfhr_of(x, p), f)
                row[f"cfhr_{p}"], row[f"cfhr_{p}_lo"], row[f"cfhr_{p}_hi"] = v, lo, hi
            x = tf_with_ci(f, "tf_v1")
            for k in ["coverage", "accuracy", "score_discrimination"]:
                row[f"{k}_tf_v1"], row[f"{k}_tf_v1_lo"], row[f"{k}_tf_v1_hi"] = x[k], x[f"{k}_lo"], x[f"{k}_hi"]
            row["fc_pair_accuracy"], row["fc_pair_accuracy_lo"], row["fc_pair_accuracy_hi"] = fc_pair_acc_ci(f)
            rows.append(row)
    loao = pd.DataFrame(rows)
    base = loao[loao["subset"] == "all 421"].set_index("model")
    metric_cols = [f"cfhr_{p}" for p in PROMPTS] + ["coverage_tf_v1", "accuracy_tf_v1",
                                                    "score_discrimination_tf_v1", "fc_pair_accuracy"]
    loao["max_abs_diff_vs_421"] = [max(abs(r[c] - base.loc[r["model"], c]) for c in metric_cols)
                                   for _, r in loao.iterrows()]
    idmap = pd.DataFrame({"annotator_id": [ANON[a] for a in ANNOTATORS], "name_in_data": ANNOTATORS})
    return agree, loao, idmap


def fig_loao(loao: pd.DataFrame):
    plt = _mpl()
    names = list(dict.fromkeys(loao["subset"]))
    fig, ax = plt.subplots(figsize=(12, 5.4))
    mk = ["o", "D", "v", "^", "s"]
    w = 0.13
    for i, k in enumerate(ORDER):
        for j, nm in enumerate(names):
            r = loao[(loao["model"] == k) & (loao["subset"] == nm)].iloc[0]
            x = i + (j - (len(names) - 1) / 2) * w
            ax.errorbar(x, r["cfhr_tf_v1"], yerr=[[r["cfhr_tf_v1"] - r["cfhr_tf_v1_lo"]],
                                                  [r["cfhr_tf_v1_hi"] - r["cfhr_tf_v1"]]],
                        fmt=mk[j], ms=6.5, color=COLOR[k], elinewidth=1.5, mec="white", mew=0.8)
    for j, nm in enumerate(names):
        n = int(loao[loao["subset"] == nm]["n_pairs"].iloc[0])
        ax.plot([], [], mk[j], color="#555555", ms=7, label=f"{nm} (n={n})")
    ax.legend(frameon=False, loc="lower left", ncol=3, fontsize=9.5)
    model_axis(ax, ORDER, rotate=True)
    ax.set_ylim(0, 1)
    ax.set_ylabel("PairCFHR, tf_v1 (95% CI)")
    ax.set_title("CFHR is stable across annotator-based subsets", loc="left", fontweight="bold")
    ax.grid(axis="x", visible=False)
    fig.text(0.01, 0.01, "'without Annotator k' = final pairs that the other two annotators both accepted. "
             "† InternVL3.5: preliminary.", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "annotator_robustness_cfhr.png", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------------------
# Task 8: item difficulty
# ------------------------------------------------------------------------------------------

def difficulty(pp: pd.DataFrame, pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.DataFrame(index=pairs.index)
    for p in PROMPTS:
        h = pp.pivot(index="pair_id", columns="model", values=f"hall_{p}").reindex(pairs.index)
        d[f"n_models_hall_{p}_non_prelim"] = h[NON_PRELIM].sum(axis=1)
        d[f"n_models_hall_{p}_all7"] = h[ORDER].sum(axis=1)
        if p == "tf_v1":
            d["models_hall_tf_v1_non_prelim"] = h[NON_PRELIM].apply(
                lambda r: ", ".join(LABEL[k] for k in NON_PRELIM if r[k]), axis=1)
    d["n_hall_cells_non_prelim"] = sum(d[f"n_models_hall_{p}_non_prelim"] for p in PROMPTS)
    fc = pp.pivot(index="pair_id", columns="model", values="fc_full").reindex(pairs.index)
    d["n_models_fc_full_non_prelim"] = fc[NON_PRELIM].sum(axis=1)
    d = d.join(pairs[["set", "in_unanimous_set", "topic", "description_A", "description_B"]])
    # rank: hallucinating (model x prompt) cells among the 5 non-dagger models (0-15), then tf_v1
    # count, then all-7 count; remaining ties broken by pair_id so the order is reproducible.
    # NB: topic is unique per pair in pairs.jsonl (421 topics), so there is no topic grouping.
    d = d.reset_index().sort_values(
        ["n_hall_cells_non_prelim", "n_models_hall_tf_v1_non_prelim", "n_models_hall_tf_v1_all7", "pair_id"],
        ascending=[False, False, False, True])
    dist = d["n_models_hall_tf_v1_non_prelim"].value_counts().sort_index().rename("n_pairs").reset_index()
    return d, dist


# ------------------------------------------------------------------------------------------
# Task 9: resolution ablation (full-resolution pilot vs px1024)
# ------------------------------------------------------------------------------------------

def resolution(downloads: Path, pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    from scipy.stats import binomtest, spearmanr
    comps = []
    items = []
    pilot_ids = pairs.index[pairs["set"] == "pilot"]
    for key, size in [("qwen2_5_vl_3b", "3b"), ("qwen2_5_vl_7b", "7b")]:
        chk = []
        full = load_run(downloads / f"pilot_full_qwen2_5_vl_{size}", chk, "fullres")
        px = load_run(KUMA / f"pilot_full_qwen2_5_vl_{size}_px1024", chk, "px1024_pilot")
        big = load_run(KUMA / f"full_qwen2_5_vl_{size}_px1024", chk, "px1024_fullrun")
        big = big[big["pair_id"].isin(set(full["pair_id"]))]
        for nm, base, other in [("px1024 pilot run (Kuma)", full, px),
                                ("px1024 full run, pilot pairs (Kuma)", full, big),
                                ("NOISE FLOOR: px1024 pilot run vs px1024 full run (same settings)", px, big)]:
            j = base.merge(other, on="item_id", suffixes=("_full", "_px"), validate="one_to_one")
            for cond, g in j.groupby("condition_full"):
                row = {"model": key, "reference": ("px1024 pilot run" if nm.startswith("NOISE")
                                                   else f"full-res pilot_full_qwen2_5_vl_{size}"),
                       "compared_with": nm,
                       "condition": cond, "n_items": len(g),
                       "same_cache_key": float((g["cache_key_full"] == g["cache_key_px"]).mean()),
                       "same_parsed": float((g["parsed_full"] == g["parsed_px"]).mean())}
                if cond != "fc":
                    sf = g["logprob_true_full"] - g["logprob_false_full"]
                    sx = g["logprob_true_px"] - g["logprob_false_px"]
                    row["score_spearman"] = float(spearmanr(sf, sx).statistic)
                    row["mean_abs_score_diff"] = float((sf - sx).abs().mean())
                    row["accept_rate_full"] = float((g["parsed_full"] == "T").mean())
                    row["accept_rate_px"] = float((g["parsed_px"] == "T").mean())
                items.append(row)
            if nm.startswith("px1024 pilot run"):
                for p in PROMPTS:
                    pf = M.patterns(full[(full["condition"] == "tf") & (full["prompt_id"] == p)])
                    px_ = M.patterns(px[(px["condition"] == "tf") & (px["prompt_id"] == p)]).loc[pf.index]
                    r = {"model": key, "prompt": p, "n_pairs": len(pf)}
                    for tag, pats in [("fullres", pf), ("px1024", px_)]:
                        m = M.pair_metrics(pats)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            ci = M.bootstrap_cis(M.pair_metrics, pats, n=N_BOOT, seed=SEED)
                        for k in ["cfhr", "coverage", "accuracy"]:
                            r[f"{k}_{tag}"] = m[k]
                            r[f"{k}_{tag}_lo"], r[f"{k}_{tag}_hi"] = ci[k]
                    sa = (pf.str[1] == "T") | (pf.str[3] == "T")
                    sb = (px_.str[1] == "T") | (px_.str[3] == "T")
                    n10, n01 = int((sa & ~sb).sum()), int((~sa & sb).sum())
                    r["swapacc_only_fullres"], r["swapacc_only_px1024"] = n10, n01
                    r["p_exact_mcnemar"] = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
                    r["pattern_identical_share"] = float((pf == px_).mean())
                    comps.append(r)
    return pd.DataFrame(items), pd.DataFrame(comps)


# ------------------------------------------------------------------------------------------
# Driver for tasks 3-9
# ------------------------------------------------------------------------------------------

def run_rest(pairs, downloads):
    pp = pd.read_csv(TAB / "per_pair.csv", dtype={"pair_id": str})
    mt = pd.read_csv(TAB / "main_table.csv")
    ps = prompt_sensitivity(pp, mt)
    ps.to_csv(TAB / "prompt_sensitivity.csv", index=False)
    fig_prompt_sensitivity(ps)
    pdist, pfull = pattern_dist(pp)
    pdist.to_csv(TAB / "pattern_distribution.csv", index=False)
    pfull.to_csv(TAB / "pattern_distribution_full16.csv", index=False)
    fig_patterns(pdist)
    mc = mcnemar(pp)
    mc.to_csv(TAB / "paired_comparisons_mcnemar.csv", index=False)
    sc = set_comparison(pp)
    sc.to_csv(TAB / "pilot_vs_batch1.csv", index=False)
    fig_sets(sc)
    agree, loao, idmap = annotators(pp, pairs)
    agree.to_csv(TAB / "annotator_agreement.csv", index=False)
    loao.to_csv(TAB / "annotator_leave_one_out.csv", index=False)
    idmap.to_csv(TAB / "annotator_id_map.csv", index=False)
    fig_loao(loao)
    diff, dist = difficulty(pp, pairs)
    diff.to_csv(TAB / "item_difficulty_all_pairs.csv", index=False)
    diff.head(15).to_csv(TAB / "item_difficulty_top15.csv", index=False)
    dist.to_csv(TAB / "item_difficulty_distribution.csv", index=False)
    diff[diff["n_hall_cells_non_prelim"] == 15].to_csv(TAB / "item_difficulty_all_15_of_15.csv", index=False)
    if downloads.exists():
        items, comps = resolution(downloads, pairs)
        items.to_csv(TAB / "resolution_item_agreement.csv", index=False)
        comps.to_csv(TAB / "resolution_metrics.csv", index=False)
    else:
        print(f"skipping resolution ablation: {downloads} not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--downloads", type=Path, default=Path.home() / "Downloads/results")
    ap.add_argument("--only", choices=["core", "rest", "all"], default="all")
    args = ap.parse_args()
    TAB.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    pairs = load_pairs()
    if args.only in ("core", "all"):
        run_core(pairs)
    if args.only in ("rest", "all"):
        run_rest(pairs, args.downloads)


if __name__ == "__main__":
    main()
