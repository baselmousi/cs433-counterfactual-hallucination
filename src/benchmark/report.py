"""Tables from a run directory (offline; reads only results/<run_id>/, and optionally the
derived answers.jsonl written by scripts/reparse.py).

summarize() joins plan.jsonl (the latest grid) with results.jsonl by cache_key and computes,
per model x condition x prompt, the metrics with percentile bootstrap CIs over pairs:
    tf               n_pairs, coverage, cfhr, accuracy, accept_true_rate, accept_swapped_rate,
                     u_rate, x_rate, score_discrimination (when log-probs exist)
    blank, text_only n_pairs, accept_rate, reject_rate, u_rate, x_rate
    fc               n_pairs, item_accuracy, pair_accuracy, a_rate, x_rate
A cell with any missing or errored item is reported as "incomplete (k items)" with no values,
never computed on the remaining pairs.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from benchmark import metrics as m

TF_METRICS = ["n_pairs", "coverage", "cfhr", "accuracy", "accept_true_rate",
              "accept_swapped_rate", "u_rate", "x_rate", "score_discrimination"]
CONTROL_METRICS = ["n_pairs", "accept_rate", "reject_rate", "u_rate", "x_rate"]
FC_METRICS = ["n_pairs", "item_accuracy", "pair_accuracy", "a_rate", "x_rate"]
METRICS = {"tf": TF_METRICS, "blank": CONTROL_METRICS, "text_only": CONTROL_METRICS,
           "fc": FC_METRICS}
COLUMNS = ["model_id", "condition", "prompt_id", "subset", "status", "metric", "value",
           "ci_low", "ci_high"]


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def best_results(results_path: Path) -> dict[str, dict]:
    """cache_key -> the result used for it: the first non-error result, else the first error
    (results.jsonl is append-only, so a retry after an error comes later)."""
    best: dict[str, dict] = {}
    if Path(results_path).exists():
        for rec in _read_jsonl(Path(results_path)):
            key = rec["cache_key"]
            if key not in best or (best[key]["error"] is not None and rec["error"] is None):
                best[key] = rec
    return best


def load_run(run_dir: Path, answers_path: Path | None = None) -> pd.DataFrame:
    """plan.jsonl joined with the results by cache_key: one row per planned item, with parsed,
    logprob_true, logprob_false and error (a non-error result wins over errors).

    With answers_path (a derived answers.jsonl, see benchmark.reparse), parsed and error come
    from that file instead of results.jsonl; it must cover every planned cache_key once.
    """
    run_dir = Path(run_dir)
    plan = pd.DataFrame(_read_jsonl(run_dir / "plan.jsonl"))
    best = best_results(run_dir / "results.jsonl")
    cols = ["parsed", "logprob_true", "logprob_false", "error"]
    res = pd.DataFrame(
        [{"cache_key": k} | {c: r[c] for c in cols} for k, r in best.items()],
        columns=["cache_key", *cols],
    )
    if answers_path is not None:
        ans = pd.DataFrame(_read_jsonl(Path(answers_path)),
                           columns=["cache_key", "parsed", "error"])
        if ans["cache_key"].duplicated().any():
            raise ValueError(f"{answers_path}: duplicate cache_key")
        missing = set(plan["cache_key"]) - set(ans["cache_key"])
        if missing:
            raise ValueError(f"{answers_path}: no answer for {len(missing)} planned item(s)")
        res = ans.merge(res[["cache_key", "logprob_true", "logprob_false"]], on="cache_key",
                        how="left")[["cache_key", *cols]]
    return plan.merge(res, on="cache_key", how="left")


def cell_metrics(g: pd.DataFrame, condition: str, n_boot: int, seed: int,
                 scores: bool = True) -> dict[str, tuple[Any, Any, Any]]:
    """metric -> (value, ci_low, ci_high) for one complete cell. scores=False skips
    score_discrimination (and never reads the log-prob columns)."""
    if condition == "tf":
        per_pair, fn = m.patterns(g), m.pair_metrics
    elif condition in ("blank", "text_only"):
        per_pair, fn = m.control_pairs(g), m.control_metrics
    else:
        per_pair, fn = m.fc_pairs(g), m.fc_metrics
    point = fn(per_pair)
    cis = m.bootstrap_cis(fn, per_pair, n=n_boot, seed=seed)
    out = {"n_pairs": (point["n"], None, None)}
    out |= {k: (point[k], *cis[k]) for k in cis}
    if condition == "tf" and scores:
        disc = m.pair_discriminated(g)
        if disc is None:
            out["score_discrimination"] = (None, None, None)
        else:
            out["score_discrimination"] = (float(disc.mean()),
                                           *m.bootstrap_ci(lambda d: d.mean(), disc,
                                                           n=n_boot, seed=seed))
    return out


def summarize(run_dir: Path, subset: str = "all", n_boot: int = 1000, seed: int = 0,
              answers_path: Path | None = None) -> pd.DataFrame:
    """Long table (COLUMNS) of metrics per model x condition x prompt. Bootstrap warnings
    (resamples dropped because a metric was None) are collected in .attrs["notes"].
    answers_path: read parsed answers from a derived answers.jsonl (see load_run)."""
    if subset not in ("all", "unanimous"):
        raise ValueError(f"subset must be 'all' or 'unanimous', got {subset!r}")
    df = load_run(run_dir, answers_path)
    if subset == "unanimous":
        df = df[df["in_unanimous_set"]]
    rows, notes = [], []
    for (model_id, condition, prompt_id), g in df.groupby(
        ["model_id", "condition", "prompt_id"], sort=False
    ):
        base = {"model_id": model_id, "condition": condition, "prompt_id": prompt_id,
                "subset": subset}
        n_bad = int(g["parsed"].isna().sum())
        if n_bad:
            status = f"incomplete ({n_bad} items)"
            rows += [base | {"status": status, "metric": k, "value": None, "ci_low": None,
                             "ci_high": None} for k in METRICS[condition]]
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            values = cell_metrics(g, condition, n_boot, seed)
        notes += [f"{model_id} {condition} {prompt_id}: {w.message}" for w in caught]
        rows += [base | {"status": "ok", "metric": k, "value": v, "ci_low": lo, "ci_high": hi}
                 for k, (v, lo, hi) in values.items()]
    table = pd.DataFrame(rows, columns=COLUMNS)
    for col in ("value", "ci_low", "ci_high"):
        table[col] = pd.to_numeric(table[col], errors="coerce").astype(float)
    table.attrs["notes"] = notes
    return table


def _cell(row: pd.Series) -> str:
    if row["status"] != "ok":
        return row["status"]
    if pd.isna(row["value"]):
        return "-"
    if row["metric"] == "n_pairs":
        return str(int(row["value"]))
    if pd.isna(row["ci_low"]):
        return f"{row['value']:.3f}"
    return f"{row['value']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"


def format_tables(table: pd.DataFrame) -> str:
    """One text table per condition: rows model x prompt, columns metrics."""
    parts = []
    for condition in METRICS:
        t = table[table["condition"] == condition]
        if t.empty:
            continue
        t = t.assign(cell=t.apply(_cell, axis=1))
        wide = t.pivot_table(index=["model_id", "prompt_id"], columns="metric", values="cell",
                             aggfunc="first", sort=False)
        wide = wide[[c for c in METRICS[condition] if c in wide.columns]]
        subset = t["subset"].iloc[0]
        parts.append(f"== {condition} (subset: {subset}) ==\n{wide.to_string()}")
    notes = table.attrs.get("notes") or []
    if notes:
        parts.append("Notes:\n" + "\n".join(f"  {n}" for n in notes))
    return "\n\n".join(parts)
