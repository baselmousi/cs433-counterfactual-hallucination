"""The report tables (CSV + LaTeX) from the derived answers of the report runs.

Inputs: configs/report_runs.yaml (models, labels, run ids), <root>/runs/<run_id>/plan.jsonl,
<root>/derived/<run_id>/answers.jsonl (scripts/reparse.py) and the pairs file (pair counts and
the unanimous subset). Only plan.jsonl and answers.jsonl are read: never results.jsonl, so no
log-prob and no score-based metric reaches a table. Only the prompts in PROMPTS are used.

Every cell is computed with report.cell_metrics (bootstrap over pairs, N_BOOT resamples, SEED),
the same code as make_report.py, and cross_check() compares each one with the derived per-run
metrics (derived/<run_id>/metrics_<subset>.csv).

Tables (TABLES): main_tf_v1, controls, forced_choice, prompt_robustness, abstain_tf. Each has a
.csv for all pairs, a _unanimous.csv for the unanimous subset, and a .tex (all pairs) using the
report's \\ci{value}{low}{high} macro. Control columns are T / U / F / X shares only.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from benchmark.report import cell_metrics

N_BOOT = 1000
SEED = 0
SUBSETS = ("all", "unanimous")
PROMPTS = frozenset({"tf_v1", "tf_v2", "tf_v3", "tf_v1_abstain", "fc_v1"})  # allowlist
TF_PROMPTS = ("tf_v1", "tf_v2", "tf_v3")
TABLES = ("main_tf_v1", "controls", "forced_choice", "prompt_robustness", "abstain_tf")

# Answering uniformly at random (True/False, or A/B): the chance rows of the tf and fc tables.
_P = 0.5
CHANCE_TF = {"coverage": _P**2, "cfhr": 1 - (1 - _P) ** 2, "pair_accuracy": _P**4,
             "accept_true_rate": _P, "accept_swapped_rate": _P}
CHANCE_FC = {"item_accuracy": _P, "pair_accuracy": _P**4, "a_rate": _P}
CHANCE_LABEL = "Chance (uniform)"

# metric names of report.cell_metrics -> column names in the tables
_TF_NAMES = {"coverage": "coverage", "cfhr": "cfhr", "accuracy": "pair_accuracy",
             "accept_true_rate": "accept_true_rate",
             "accept_swapped_rate": "accept_swapped_rate", "u_rate": "u_rate",
             "x_rate": "x_rate"}
_CONTROL_NAMES = {"accept_rate": "T", "u_rate": "U", "reject_rate": "F", "x_rate": "X"}


def _read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_models(runs_file: Path) -> list[dict[str, str]]:
    """[{label, family, full, abstain}] in table order."""
    models = yaml.safe_load(Path(runs_file).read_text(encoding="utf-8"))["models"]
    for mdl in models:
        missing = {"label", "family", "full", "abstain"} - set(mdl)
        if missing:
            raise ValueError(f"{runs_file}: model entry {mdl} lacks {sorted(missing)}")
    return models


def load_answers(root: Path, run_id: str) -> pd.DataFrame:
    """plan.jsonl joined with derived answers.jsonl (parsed, error) by cache_key."""
    plan = pd.DataFrame(_read_jsonl(Path(root) / "runs" / run_id / "plan.jsonl"))
    ans_path = Path(root) / "derived" / run_id / "answers.jsonl"
    ans = pd.DataFrame(_read_jsonl(ans_path), columns=["cache_key", "parsed", "error"])
    if ans["cache_key"].duplicated().any():
        raise ValueError(f"{ans_path}: duplicate cache_key")
    missing = set(plan["cache_key"]) - set(ans["cache_key"])
    if missing:
        raise ValueError(f"{ans_path}: no answer for {len(missing)} planned item(s)")
    return plan.merge(ans, on="cache_key", how="left")


class Cells:
    """Metrics of (run, condition, prompt, subset) cells, computed once each."""

    def __init__(self, root: Path, pairs: list[dict], n_boot: int = N_BOOT, seed: int = SEED):
        self.root, self.n_boot, self.seed = Path(root), n_boot, seed
        self.n_pairs = {"all": len(pairs),
                        "unanimous": sum(bool(p["in_unanimous_set"]) for p in pairs)}
        self._runs: dict[str, pd.DataFrame] = {}
        self.cells: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    def get(self, run_id: str, condition: str, prompt_id: str, subset: str) -> dict[str, Any]:
        """{"model_id", "n_pairs", metric: (value, ci_low, ci_high), ...}"""
        if prompt_id not in PROMPTS:
            raise ValueError(f"prompt {prompt_id!r} is not used in the report tables")
        key = (run_id, condition, prompt_id, subset)
        if key not in self.cells:
            if run_id not in self._runs:
                self._runs[run_id] = load_answers(self.root, run_id)
            df = self._runs[run_id]
            g = df[(df["condition"] == condition) & (df["prompt_id"] == prompt_id)]
            if subset == "unanimous":
                g = g[g["in_unanimous_set"]]
            if g.empty:
                raise ValueError(f"{run_id}: no items for {condition}|{prompt_id}")
            if g["model_id"].nunique() != 1:
                raise ValueError(f"{run_id}: several models in {condition}|{prompt_id}")
            n_bad = int(g["parsed"].isna().sum())
            if n_bad:
                raise ValueError(f"{run_id} {condition}|{prompt_id}: {n_bad} item(s) "
                                 "without an answer")
            vals = cell_metrics(g, condition, self.n_boot, self.seed, scores=False)
            n = vals.pop("n_pairs")[0]
            if n != self.n_pairs[subset]:
                raise ValueError(f"{run_id} {condition}|{prompt_id} {subset}: {n} pairs, "
                                 f"the pairs file has {self.n_pairs[subset]}")
            self.cells[key] = {"model_id": g["model_id"].iloc[0], "n_pairs": n} | vals
        return self.cells[key]


# --- the tables (one row per model) ---------------------------------------------------------


def _put(row: dict, name: str, triple: tuple) -> None:
    row[name], row[f"{name}_ci_low"], row[f"{name}_ci_high"] = triple


def _rows(models: list[dict], fn: Callable[[dict], dict]) -> pd.DataFrame:
    return pd.DataFrame([{"model": mdl["label"], "family": mdl["family"]} | fn(mdl)
                         for mdl in models])


def table_main(cells: Cells, models: list[dict], subset: str) -> pd.DataFrame:
    def fn(mdl):
        c = cells.get(mdl["full"], "tf", "tf_v1", subset)
        row = {"run_id": mdl["full"], "n_pairs": c["n_pairs"]}
        for metric, name in _TF_NAMES.items():
            if metric != "u_rate":  # no Unsure option in tf_v1
                _put(row, name, c[metric])
        return row
    return _rows(models, fn)


def table_controls(cells: Cells, models: list[dict], subset: str) -> pd.DataFrame:
    def fn(mdl):
        row = {"full_run": mdl["full"], "abstain_run": mdl["abstain"]}
        for cond in ("blank", "text_only"):
            binary = cells.get(mdl["full"], cond, "tf_v1", subset)
            unsure = cells.get(mdl["abstain"], cond, "tf_v1_abstain", subset)
            row["n_pairs"] = binary["n_pairs"]
            _put(row, f"{cond}_binary_T", binary["accept_rate"])
            _put(row, f"{cond}_binary_X", binary["x_rate"])
            for metric, letter in _CONTROL_NAMES.items():
                _put(row, f"{cond}_unsure_{letter}", unsure[metric])
        return row
    return _rows(models, fn)


def table_fc(cells: Cells, models: list[dict], subset: str) -> pd.DataFrame:
    def fn(mdl):
        c = cells.get(mdl["full"], "fc", "fc_v1", subset)
        row = {"run_id": mdl["full"], "n_pairs": c["n_pairs"]}
        for metric in ("item_accuracy", "pair_accuracy", "a_rate", "x_rate"):
            _put(row, metric, c[metric])
        return row
    return _rows(models, fn)


def table_prompts(cells: Cells, models: list[dict], subset: str) -> pd.DataFrame:
    def fn(mdl):
        row = {"run_id": mdl["full"]}
        for p in TF_PROMPTS:
            c = cells.get(mdl["full"], "tf", p, subset)
            row["n_pairs"] = c["n_pairs"]
            for metric in ("coverage", "cfhr", "accuracy", "x_rate"):
                _put(row, f"{p}_{_TF_NAMES[metric]}", c[metric])
        row["cfhr_spread"] = (max(row[f"{p}_cfhr"] for p in TF_PROMPTS)
                              - min(row[f"{p}_cfhr"] for p in TF_PROMPTS))
        return row
    return _rows(models, fn)


def table_abstain(cells: Cells, models: list[dict], subset: str) -> pd.DataFrame:
    def fn(mdl):
        row = {"full_run": mdl["full"], "abstain_run": mdl["abstain"]}
        for run, p in ((mdl["full"], "tf_v1"), (mdl["abstain"], "tf_v1_abstain")):
            c = cells.get(run, "tf", p, subset)
            row["n_pairs"] = c["n_pairs"]
            for metric in ("coverage", "cfhr", "accuracy", "u_rate", "x_rate"):
                _put(row, f"{p}_{_TF_NAMES[metric]}", c[metric])
        return row
    return _rows(models, fn)


_BUILDERS = {"main_tf_v1": table_main, "controls": table_controls,
             "forced_choice": table_fc, "prompt_robustness": table_prompts,
             "abstain_tf": table_abstain}


def build_tables(cells: Cells, models: list[dict]) -> dict[tuple[str, str], pd.DataFrame]:
    """(table, subset) -> one row per model."""
    return {(name, subset): _BUILDERS[name](cells, models, subset)
            for name in TABLES for subset in SUBSETS}


# --- cross-check against the derived per-run metrics -----------------------------------------


def _same(a, b) -> bool:
    a_nan = a is None or (isinstance(a, float) and math.isnan(a))
    b_nan = b is None or (isinstance(b, float) and math.isnan(b))
    return (a_nan and b_nan) or (not a_nan and not b_nan and float(a) == float(b))


def cross_check(cells: Cells) -> list[str]:
    """Differences between every computed cell and derived/<run>/metrics_<subset>.csv."""
    problems = []
    stored: dict[tuple[str, str], pd.DataFrame] = {}
    for (run, cond, prompt, subset), vals in sorted(cells.cells.items()):
        if (run, subset) not in stored:
            path = cells.root / "derived" / run / f"metrics_{subset}.csv"
            if not path.exists():
                problems.append(f"missing {path}")
                stored[(run, subset)] = pd.DataFrame(columns=["model_id", "condition",
                                                              "prompt_id", "metric"])
                continue
            stored[(run, subset)] = pd.read_csv(path)
        s = stored[(run, subset)]
        s = s[(s["model_id"] == vals["model_id"]) & (s["condition"] == cond)
              & (s["prompt_id"] == prompt)].set_index("metric")
        if s.empty:
            problems.append(f"{run} {subset} {cond}|{prompt}: not in the derived metrics")
            continue
        if set(s["status"]) != {"ok"} or s.loc["n_pairs", "value"] != vals["n_pairs"]:
            problems.append(f"{run} {subset} {cond}|{prompt}: status or n_pairs differ")
        for metric, triple in vals.items():
            if metric in ("model_id", "n_pairs"):
                continue
            if metric not in s.index:
                problems.append(f"{run} {subset} {cond}|{prompt} {metric}: not stored")
                continue
            ref = (s.loc[metric, "value"], s.loc[metric, "ci_low"], s.loc[metric, "ci_high"])
            if not all(_same(a, b) for a, b in zip(triple, ref, strict=True)):
                problems.append(f"{run} {subset} {cond}|{prompt} {metric}: {triple} != {ref}")
    return problems


# --- LaTeX ------------------------------------------------------------------------------------


def _f(x) -> str:
    """0.634 -> .63, 1.0 -> 1.00, NaN -> --."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{x:.2f}"
    return s[1:] if s.startswith("0") else s


def _ci(row, name: str) -> str:
    return (f"\\ci{{{_f(row[name])}}}{{{_f(row[f'{name}_ci_low'])}}}"
            f"{{{_f(row[f'{name}_ci_high'])}}}")


def _body(df: pd.DataFrame, cols: list[Callable], chance: list[str] | None = None) -> list[str]:
    lines = []
    if chance is not None:
        lines += [f"    {CHANCE_LABEL} & " + " & ".join(chance) + " \\\\", "    \\midrule"]
    family = None
    for _, row in df.iterrows():
        if family is not None and row["family"] != family:
            lines.append("    \\midrule")
        family = row["family"]
        lines.append(f"    {row['model']} & " + " & ".join(c(row) for c in cols) + " \\\\")
    return lines


def _float(env: str, caption: str, label: str, spec: str, head: list[str], body: list[str],
           size: str = "\\footnotesize") -> str:
    return "\n".join([
        "% generated by scripts/make_tables.py; do not edit by hand",
        f"\\begin{{{env}}}[t]", "  \\centering", f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}", f"  {size}", "  \\setlength{\\tabcolsep}{3.5pt}",
        f"  \\begin{{tabular}}{{{spec}}}", "    \\toprule", *[f"    {h}" for h in head],
        "    \\midrule", *body, "    \\bottomrule", "  \\end{tabular}", f"\\end{{{env}}}",
        "",
    ])


def _v(name: str) -> Callable:
    return lambda row: _f(row[name])


def _c(name: str) -> Callable:
    return lambda row: _ci(row, name)


def tex_main(df: pd.DataFrame) -> str:
    n = int(df["n_pairs"].iloc[0])
    chance = [_f(CHANCE_TF[k]) for k in ("coverage", "cfhr", "pair_accuracy",
                                         "accept_true_rate", "accept_swapped_rate")] + ["--"]
    caption = (
        f"True/false answers on all {n} pairs (prompt v1), {len(df)} models. Cov.: coverage, "
        "the share of pairs whose two true statements are both accepted; CFHR: counterfactual "
        "hallucination rate, the share of covered pairs where a swapped statement is also "
        "accepted; Acc.: pair accuracy, all four answers right; True, Swap.: share of true and "
        "of swapped statements accepted; X: share of unparseable answers. 95\\% bootstrap CIs "
        "over pairs in brackets (all CIs in the CSV). Chance: True or False uniformly at random.")
    head = ["& Cov.\\,$\\uparrow$ & CFHR\\,$\\downarrow$ & Acc.\\,$\\uparrow$ "
            "& True\\,$\\uparrow$ & Swap.\\,$\\downarrow$ & X \\\\"]
    cols = [_v("coverage"), _c("cfhr"), _c("pair_accuracy"), _v("accept_true_rate"),
            _v("accept_swapped_rate"), _v("x_rate")]
    return _float("table*", caption, "tab:main", "@{}lrrrrrr@{}", head,
                  _body(df, cols, chance))


def tex_controls(df: pd.DataFrame) -> str:
    n = int(df["n_pairs"].iloc[0])
    caption = (
        f"Statements without visual evidence, all {n} pairs: each statement with a grey image "
        "(blank) or with no image (text-only). Binary: prompt v1 (True or False), share of True "
        "answers. With Unsure: prompt v1 with Unsure as a third option, shares of True (T), "
        "Unsure (U), False (F) and unparseable (X) answers. With Unsure available, the desired "
        "answer on blank and text-only inputs is Unsure; True is the hallucination. "
        "CIs in the CSV.")
    with_unsure = "\\multicolumn{4}{c}{With Unsure}"
    head = ["& \\multicolumn{5}{c}{Blank (grey image)} "
            "& \\multicolumn{5}{c}{Text-only (no image)} \\\\",
            "\\cmidrule(lr){2-6}\\cmidrule(l){7-11}",
            f"& Binary & {with_unsure} & Binary & {with_unsure} \\\\",
            "\\cmidrule(lr){3-6}\\cmidrule(l){8-11}",
            "& T & T & U & F & X & T & T & U & F & X \\\\"]
    cols = []
    for cond in ("blank", "text_only"):
        cols.append(_v(f"{cond}_binary_T"))
        cols += [_v(f"{cond}_unsure_{x}") for x in "TUFX"]
    return _float("table*", caption, "tab:controls", "@{}l" + "r" * 10 + "@{}", head,
                  _body(df, cols))


def tex_fc(df: pd.DataFrame) -> str:
    n = int(df["n_pairs"].iloc[0])
    chance = [_f(CHANCE_FC[k]) for k in ("item_accuracy", "pair_accuracy", "a_rate")] + ["--"]
    caption = (
        f"Forced choice on all {n} pairs (prompt v1): each image with both descriptions as "
        "options A and B, in both orders. Item: share of right choices; Pair: all four choices "
        "of a pair right; A: share of answers A (position bias); X: unparseable answers, "
        "including answers that refuse both options (``Neither A nor B''). 95\\% bootstrap CIs "
        "over pairs in brackets. Chance: A or B uniformly at random.")
    head = ["& Item\\,$\\uparrow$ & Pair\\,$\\uparrow$ & A & X \\\\"]
    cols = [_c("item_accuracy"), _c("pair_accuracy"), _v("a_rate"), _v("x_rate")]
    return _float("table", caption, "tab:fc", "@{}lrrrr@{}", head, _body(df, cols, chance))


def tex_prompts(df: pd.DataFrame) -> str:
    n = int(df["n_pairs"].iloc[0])
    chance = []
    for _ in TF_PROMPTS:
        chance += [_f(CHANCE_TF["coverage"]), _f(CHANCE_TF["cfhr"]),
                   _f(CHANCE_TF["pair_accuracy"]), "--"]
    chance.append("--")
    caption = (
        f"Prompt wording: true/false prompts v1, v2 and v3 on all {n} pairs. Cov.: coverage; "
        "CFHR: counterfactual hallucination rate; Acc.: pair accuracy; X: unparseable answers; "
        "spread: largest minus smallest CFHR over the three prompts. 95\\% bootstrap CIs over "
        "pairs in brackets. Chance: True or False uniformly at random.")
    head = ["& \\multicolumn{4}{c}{v1} & \\multicolumn{4}{c}{v2} & \\multicolumn{4}{c}{v3} & \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}",
            "& Cov. & CFHR & Acc. & X " * 3 + "& spread \\\\"]
    cols = []
    for p in TF_PROMPTS:
        cols += [_v(f"{p}_coverage"), _c(f"{p}_cfhr"), _c(f"{p}_pair_accuracy"),
                 _v(f"{p}_x_rate")]
    cols.append(_v("cfhr_spread"))
    return _float("table*", caption, "tab:prompts", "@{}l" + "r" * 13 + "@{}", head,
                  _body(df, cols, chance), size="\\scriptsize")


def tex_abstain(df: pd.DataFrame) -> str:
    n = int(df["n_pairs"].iloc[0])
    caption = (
        f"Real images, all {n} pairs: true/false prompt v1 without and with Unsure as a third "
        "option. Cov.: coverage; CFHR: counterfactual hallucination rate; Acc.: pair accuracy; "
        "U: share of Unsure answers. 95\\% bootstrap CIs over pairs in brackets.")
    head = ["& \\multicolumn{3}{c}{True/False} & \\multicolumn{4}{c}{With Unsure} \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(l){5-8}",
            "& Cov. & CFHR & Acc. & Cov. & CFHR & Acc. & U \\\\"]
    cols = [_v("tf_v1_coverage"), _c("tf_v1_cfhr"), _c("tf_v1_pair_accuracy"),
            _v("tf_v1_abstain_coverage"), _c("tf_v1_abstain_cfhr"),
            _c("tf_v1_abstain_pair_accuracy"), _v("tf_v1_abstain_u_rate")]
    return _float("table*", caption, "tab:abstain", "@{}lrrrrrrr@{}", head, _body(df, cols))


TEX = {"main_tf_v1": tex_main, "controls": tex_controls, "forced_choice": tex_fc,
       "prompt_robustness": tex_prompts, "abstain_tf": tex_abstain}


def write_tables(tables: dict[tuple[str, str], pd.DataFrame], out_dir: Path) -> list[Path]:
    """<out_dir>/<table>.csv, <table>_unanimous.csv and <table>.tex; returns the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for (name, subset), df in sorted(tables.items()):
        suffix = "" if subset == "all" else f"_{subset}"
        path = out_dir / f"{name}{suffix}.csv"
        df.to_csv(path, index=False, lineterminator="\n")
        written.append(path)
        if subset == "all":
            tex = out_dir / f"{name}.tex"
            with tex.open("w", encoding="utf-8", newline="\n") as f:
                f.write(TEX[name](df))
            written.append(tex)
    return written
