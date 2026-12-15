"""Re-parse the raw outputs of a finished run with the current parser, without touching it.

Raw run files (plan.jsonl, results.jsonl, runs.jsonl) are immutable. reparse_run() reads them
and returns, per planned item, the answer the current parser gives (written by
scripts/reparse.py to derived/<run_id>/answers.jsonl), plus one change row for every item whose
answer differs from the stored `parsed`. A change is labelled with the rule that explains it;
any change no rule explains is `unexpected`.

Rules:
    fc_refusal_prefix   forced choice, the output starts with "Neither" / "None of"
                        (parse.FC_REFUSAL_PREFIXES) and is now X
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from benchmark.items import PROMPTS_DIR, fc_options, load_prompt
from benchmark.parse import FC_REFUSAL_PREFIXES, parse
from benchmark.report import best_results

ANSWER_FIELDS = ["cache_key", "item_id", "model_id", "parsed", "error"]
CHANGE_FIELDS = ["run", "item_id", "condition", "old", "new", "rule"]


def _read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _rule(condition: str, raw: str | None, new: str | None) -> str:
    if (condition == "fc" and new == "X" and raw is not None
            and raw.strip().lower().startswith(FC_REFUSAL_PREFIXES)):
        return "fc_refusal_prefix"
    return "unexpected"


def reparse_run(run_dir: Path, pairs: list[dict], prompts_dir: Path = PROMPTS_DIR
                ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(answers, changes) for one run.

    answers: one dict (ANSWER_FIELDS) per plan row, in plan order; `parsed` is the current
    parser's answer, None for an errored result. changes: one dict (CHANGE_FIELDS) per item
    whose answer differs from the stored one. Every planned item must have a result.
    """
    run_dir = Path(run_dir)
    plan = _read_jsonl(run_dir / "plan.jsonl")
    best = best_results(run_dir / "results.jsonl")
    by_id = {p["pair_id"]: p for p in pairs}
    prompts: dict[str, Any] = {}
    answers, changes = [], []
    for row in plan:
        rec = best.get(row["cache_key"])
        if rec is None:
            raise ValueError(f"{run_dir.name}: no result for {row['item_id']}")
        old = rec["parsed"]
        if rec["error"] is not None:
            new = None
        else:
            pid = row["prompt_id"]
            if pid not in prompts:
                prompts[pid] = load_prompt(pid, prompts_dir)
            options = (fc_options(by_id[row["pair_id"]], row["order"])
                       if row["condition"] == "fc" else None)
            new = parse(rec["raw_output"], prompts[pid].answer_set, options)
        answers.append({"cache_key": row["cache_key"], "item_id": row["item_id"],
                        "model_id": row["model_id"], "parsed": new, "error": rec["error"]})
        if new != old:
            changes.append({"run": run_dir.name, "item_id": row["item_id"],
                            "condition": row["condition"], "old": old, "new": new,
                            "rule": _rule(row["condition"], rec["raw_output"], new)})
    return answers, changes


def load_report_runs(path: Path) -> list[str]:
    """Run ids of a report-runs file (configs/report_runs.yaml), in file order:
    per model, the full run then the abstain run."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    run_ids = [m[k] for m in cfg["models"] for k in ("full", "abstain")]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError(f"{path}: duplicate run_id")
    return run_ids
