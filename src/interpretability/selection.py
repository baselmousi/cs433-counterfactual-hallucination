"""Clean/corrupted examples from the existing Step 2 tf items, and their selection.

One example = one pair x one description direction x one tf prompt. With the Step 2 roles
(image letter first, statement letter second; benchmark.items):

    direction A (statement A): clean = AA (image A, gold T), corrupted = BA (image B, gold F)
    direction B (statement B): clean = BB (image B, gold T), corrupted = AB (image A, gold F)

Both items are built by benchmark.items.build_items with the same prompt, so their text is
identical by construction (checked again in run.py, token by token). Example ids are
"<pair_id>__desc<A|B>__<prompt_id>" (file-system safe); the Step 2 item_ids are kept with them.

Selection modes:
  all     every pair and both directions (optionally only some dataset parts, `sets`,
          and/or an evenly spread subset: `n_examples`, a number or {set: number}).
  manual  a list of {pair_id, direction} from the config (fallback while Step 2 has not run).
          If a Step 2 run is also given, its behaviour is attached for information.
  step2   from a finished Step 2 run (results/<run_id>/plan.jsonl + results.jsonl, read with
          benchmark.report.load_run): each direction gets a behavioural category from the parsed
          answers of its two items, then up to N examples per category are drawn (seeded).

Categories (clean answer, corrupted answer):
  correct       T, F   the model distinguishes the two images for this description
  false_accept  T, T   accepts the description for the wrong image
  false_reject  F, F   rejects it for the right image
  inverted      F, T   both wrong
  unparsed      anything with U / X / missing / error
Every candidate is written to selection.csv with its category, Step 2 numbers and, when not
selected, the reason; nothing is dropped silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from benchmark.items import Item, build_items, load_prompt

DIRECTIONS = {"A": ("AA", "BA"), "B": ("BB", "AB")}
CATEGORIES = ("correct", "false_accept", "false_reject", "inverted", "unparsed")


@dataclass
class Example:
    example_id: str
    pair_id: str
    direction: str          # description side: "A" or "B"
    prompt_id: str
    clean: Item
    corrupted: Item
    pair: dict[str, Any]
    category: str = "unknown"
    step2: dict[str, Any] = field(default_factory=dict)

    @property
    def clean_side(self) -> str:
        return self.direction

    @property
    def corrupted_side(self) -> str:
        return "B" if self.direction == "A" else "A"

    def provenance(self) -> dict[str, Any]:
        p, c, x = self.pair, self.clean_side, self.corrupted_side
        return {
            "example_id": self.example_id, "pair_id": self.pair_id, "direction": self.direction,
            "prompt_id": self.prompt_id, "category": self.category,
            "clean_item_id": self.clean.item_id, "corrupted_item_id": self.corrupted.item_id,
            "clean_image": p[f"image_{c}"], "corrupted_image": p[f"image_{x}"],
            "clean_image_sha256": p.get(f"image_sha256_{c}"),
            "corrupted_image_sha256": p.get(f"image_sha256_{x}"),
            "statement": p[f"statement_{c}"], "description": p[f"description_{c}"],
            "rationale_valid": p.get(f"rationale_valid_{c}"),
            "in_unanimous_set": p.get("in_unanimous_set"), "set": p.get("set"),
            "topic": p.get("topic"),
        }


def example_id(pair_id: str, direction: str, prompt_id: str) -> str:
    return f"{pair_id}__desc{direction}__{prompt_id}"


def build_examples(pairs: list[dict], prompt_id: str) -> dict[tuple[str, str], Example]:
    """Every (pair_id, direction) example for a tf prompt, from the Step 2 tf items."""
    items = {it.item_id: it for it in build_items(pairs, "tf", load_prompt(prompt_id))}
    by_id = {p["pair_id"]: p for p in pairs}
    out = {}
    for pid, p in by_id.items():
        for d, (rc, rx) in DIRECTIONS.items():
            clean = items[f"tf|{prompt_id}|{pid}|{rc}"]
            corr = items[f"tf|{prompt_id}|{pid}|{rx}"]
            if clean.text != corr.text:
                raise AssertionError(f"{pid} {d}: clean and corrupted texts differ")
            if (clean.gold, corr.gold) != ("T", "F"):
                raise AssertionError(f"{pid} {d}: unexpected gold labels")
            out[(pid, d)] = Example(example_id(pid, d, prompt_id), pid, d, prompt_id, clean,
                                    corr, p)
    return out


def categorize(clean: Any, corr: Any) -> str:
    if clean == "T" and corr == "F":
        return "correct"
    if clean == "T" and corr == "T":
        return "false_accept"
    if clean == "F" and corr == "F":
        return "false_reject"
    if clean == "F" and corr == "T":
        return "inverted"
    return "unparsed"


def step2_table(run_dir: Path, prompt_id: str, model_id: str | None = None) -> pd.DataFrame:
    """One row per (pair_id, direction) of a Step 2 run for one tf prompt: parsed answers,
    log-probs and margins of the clean and corrupted items, and the category; plus, when the run
    has them, the blank (grey image) and text_only items of the same statement
    (step2_m_blank, step2_m_text_only)."""
    from benchmark.report import load_run

    run_dir = Path(run_dir)
    if not (run_dir / "plan.jsonl").exists():
        raise FileNotFoundError(f"{run_dir}: no plan.jsonl (has Step 2 run for this run_id?)")
    df_all = load_run(run_dir)
    df_all = df_all[df_all["prompt_id"] == prompt_id]
    if model_id is not None:
        df_all = df_all[df_all["model_id"] == model_id] if model_id in set(
            df_all["model_id"]) else df_all
    controls = {(r["pair_id"], r["role"]): r for _, r in
                df_all[df_all["condition"].isin(["blank", "text_only"])].iterrows()}
    df = df_all[df_all["condition"] == "tf"]
    if model_id is not None:
        found = sorted(df["model_id"].unique())
        if model_id not in found:
            raise ValueError(f"{run_dir}: Step 2 run has models {found}, not {model_id!r}; "
                             "the white-box model must be the benchmarked model")
        df = df[df["model_id"] == model_id]
    if df.empty:
        raise ValueError(f"{run_dir}: no tf items with prompt {prompt_id!r}")
    rows = []
    for pid, g in df.groupby("pair_id", sort=False):
        by_role = {r["role"]: r for _, r in g.iterrows()}
        for d, (rc, rx) in DIRECTIONS.items():
            c, x = by_role.get(rc), by_role.get(rx)
            row: dict[str, Any] = {"pair_id": pid, "direction": d}
            # Step 2 controls with the same statement: blank (grey image the size of the
            # statement's own image, role X<d>) and text_only (no image, role N<d>)
            for tag, r in (("clean", c), ("corrupted", x),
                           ("blank", controls.get((pid, f"X{d}"))),
                           ("text_only", controls.get((pid, f"N{d}")))):
                ok = r is not None and (r.get("error") is None or pd.isna(r.get("error")))
                row[f"step2_{tag}_parsed"] = r["parsed"] if ok and isinstance(r["parsed"], str) \
                    else None
                lt = r["logprob_true"] if ok else None
                lf = r["logprob_false"] if ok else None
                row[f"step2_{tag}_logprob_true"] = lt
                row[f"step2_{tag}_logprob_false"] = lf
                row[f"step2_m_{tag}"] = (lt - lf) if lt is not None and lf is not None \
                    and not (pd.isna(lt) or pd.isna(lf)) else None
                row[f"step2_{tag}_item_id"] = r["item_id"] if r is not None else None
            row["category"] = categorize(row["step2_clean_parsed"], row["step2_corrupted_parsed"])
            rows.append(row)
    return pd.DataFrame(rows)


def select_examples(pairs: list[dict], sel: dict[str, Any], prompt_id: str,
                    model_id: str | None, root: Path) -> tuple[list[Example], pd.DataFrame]:
    """(selected examples, selection table of every candidate)."""
    examples = build_examples(pairs, prompt_id)
    mode = sel.get("mode", "manual")
    step2_dir = sel.get("step2_run")
    s2 = None
    if step2_dir:
        path = root / step2_dir
        if path.exists():
            s2 = step2_table(path, prompt_id, model_id)
        elif mode == "step2":
            raise FileNotFoundError(f"Step 2 run {path} not found: run Step 2 first, or use "
                                    "selection.mode: manual")
    info = {}
    if s2 is not None:
        info = {(r["pair_id"], r["direction"]): r for r in s2.to_dict("records")}

    table = []
    for (pid, d), ex in examples.items():
        r = info.get((pid, d))
        if r is not None:
            ex.category = r["category"]
            ex.step2 = {k: v for k, v in r.items() if k.startswith("step2_")}
        table.append({**ex.provenance(), **ex.step2, "selected": False, "reason": None})
    table = pd.DataFrame(table)

    if mode == "manual":
        wanted = [(str(e["pair_id"]), str(e["direction"])) for e in sel.get("examples") or []]
        if not wanted:
            raise ValueError("selection.mode manual needs selection.examples")
        missing = [w for w in wanted if w not in examples]
        if missing:
            raise ValueError(f"manual examples not in the dataset: {missing}")
        chosen = [examples[w] for w in wanted]
        ids = {e.example_id for e in chosen}
        table["reason"] = np.where(table["example_id"].isin(ids), "manual", "not listed")
    elif mode == "all":
        sets = sel.get("sets")
        keep = table["set"].isin(sets) if sets else pd.Series(True, index=table.index)
        ids = set(table.loc[keep, "example_id"])
        chosen = [e for e in examples.values() if e.example_id in ids]
        if sel.get("n_examples"):  # an evenly spread subset of pairs, both directions
            want = sel["n_examples"]
            kept: set[str] = set()
            for part, n in (want if isinstance(want, dict) else {None: want}).items():
                ids_ = list(dict.fromkeys(e.pair_id for e in chosen
                                          if part is None or e.pair.get("set") == part))
                k = min(max(1, round(n / 2)), len(ids_))
                kept |= {ids_[i] for i in np.linspace(0, len(ids_) - 1, k).round().astype(int)}
            chosen = [e for e in chosen if e.pair_id in kept]
            ids = {e.example_id for e in chosen}
            keep = table["example_id"].isin(ids)
        table["reason"] = np.where(keep, "all pairs", "excluded: set or subset")
    elif mode == "step2":
        if s2 is None:
            raise ValueError("selection.mode step2 needs selection.step2_run")
        chosen, reasons = _draw(examples, table, sel)
        table["reason"] = table["example_id"].map(reasons)
        ids = {e.example_id for e in chosen}
    else:
        raise ValueError(f"unknown selection.mode {mode!r}")
    table["selected"] = table["example_id"].isin(ids)
    return chosen, table


def _draw(examples: dict, table: pd.DataFrame, sel: dict[str, Any]
          ) -> tuple[list[Example], dict[str, str]]:
    per_cat: dict[str, int] = sel.get("per_category") or {"correct": 4, "false_accept": 4,
                                                          "false_reject": 2}
    rng = np.random.default_rng(int(sel.get("seed", 0)))
    need_valid = bool(sel.get("require_rationale_valid", True))
    prefer_unan = bool(sel.get("prefer_unanimous", True))
    one_per_pair = bool(sel.get("one_direction_per_pair", False))
    by_id = {e.example_id: e for e in examples.values()}
    reasons: dict[str, str] = {}
    eligible = []
    for r in table.to_dict("records"):
        if sel.get("sets") and r["set"] not in sel["sets"]:
            reasons[r["example_id"]] = f"excluded: set {r['set']}"
        elif need_valid and r["rationale_valid"] is False:
            reasons[r["example_id"]] = "excluded: rationale not validated"
        elif r["category"] not in per_cat:
            reasons[r["example_id"]] = f"category {r['category']} not requested"
        else:
            eligible.append(r)
    chosen: list[Example] = []
    used_pairs: set[str] = set()
    for cat, n in per_cat.items():
        cands = [r for r in eligible if r["category"] == cat]
        keys = rng.permutation(len(cands))
        cands = [cands[i] for i in keys]
        if prefer_unan:
            cands.sort(key=lambda r: not bool(r["in_unanimous_set"]))  # stable: keeps the shuffle
        taken = 0
        for r in cands:
            if taken >= n:
                reasons[r["example_id"]] = f"{cat}: quota of {n} reached"
            elif one_per_pair and r["pair_id"] in used_pairs:
                reasons[r["example_id"]] = "other direction of this pair already selected"
            else:
                chosen.append(by_id[r["example_id"]])
                used_pairs.add(r["pair_id"])
                reasons[r["example_id"]] = f"selected ({cat})"
                taken += 1
    return chosen, reasons
