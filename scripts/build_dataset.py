"""Build data/final/pairs.jsonl: all included pairs (pilot + Batch 1), ready for benchmarking.

Run from the repo root (needs the `build` extra for openpyxl):
    uv run --extra build python scripts/build_dataset.py

Inputs (all under data/):
    raw/adjudication/majority432_adjudication_final.xlsx   final adjudication sheet
    raw/pilot/pairs.jsonl, raw/pilot/annotations.jsonl       pilot pairs and answers
    raw/batch1_label_studio/<Annotator>_*.json               Batch 1 Label Studio exports
    raw/batch1_plain_images/index.csv (+ the copies)         where each Batch 1 image came from
    images/<pair_id>_A.jpg, images/<pair_id>_B.jpg           images sent to the models

Rows marked Exclude are dropped (no reason needed). Fails loudly, listing every problem, if
the sheet is inconsistent, disagrees with the Label Studio tasks, or an included Batch 1 pair
lacks an image or has one that is not the task's display copy. image_sha256 is the hash of the
file in data/images/. Pilot records are identical to the lines of data/final/pairs_pilot.jsonl.
"""

import sys
from collections import Counter

from benchmark import dataset as ds
from benchmark.statements import capitalized_first_words

OUT = ds.ROOT / "data/final/pairs.jsonl"
SETS = ("pilot", "batch1")


def main():
    rows = ds.read_sheet()
    by_set = {s: [r for r in rows if r["set"] == s] for s in SETS}
    tasks = ds.load_batch1_tasks()

    problems: dict[str, list[str]] = {}
    for r in rows:
        if r["set"] not in SETS:
            problems.setdefault(r["pair_id"], []).append(f"unknown set {r['set']!r}")
    for found in (ds.check_sheet(rows), ds.check_batch1(by_set["batch1"], tasks)):
        for pid, errs in found.items():
            problems.setdefault(pid, []).extend(errs)
    if problems:
        set_of = {r["pair_id"]: r["set"] for r in rows}
        for pid in sorted(problems, key=lambda p: (str(set_of[p]), ds.pair_number(p))):
            print(f"{set_of[pid]} {pid}: {'; '.join(problems[pid])}")
        sys.exit(f"{len(problems)} rows are inconsistent; fix the sheet first")

    pairs, votes = ds.load_pilot()
    records = ds.pilot_records(by_set["pilot"], pairs, votes) + ds.batch1_records(
        by_set["batch1"], tasks
    )
    ds.write_jsonl(records, OUT)

    n = len(records)
    n_unan = sum(r["in_unanimous_set"] for r in records)
    n_rat = sum(r["rationale_valid_A"] and r["rationale_valid_B"] for r in records)
    print(f"wrote {n} pairs to {OUT.relative_to(ds.ROOT)}")
    print(f"  sheet: {ds.SHEET} (sha256 {ds.sha256_file(ds.ROOT / ds.SHEET)[:16]})")
    for s in SETS:
        n_in = sum(r["set"] == s for r in records)
        print(f"  {s}: {n_in} included, {len(by_set[s]) - n_in} excluded")
    print(f"  unanimous: {n_unan}, majority-only: {n - n_unan}")
    print(f"  both rationales valid (majority Yes): {n_rat}")
    conflict_sides = sum(bool(r[f"label_conflict_{s}"]) for r in records for s in "AB")
    conflict_pairs = sum(bool(r["label_conflict_A"] or r["label_conflict_B"]) for r in records)
    print(f"  label conflicts: {conflict_sides} images in {conflict_pairs} pairs")
    sources = Counter(r[f"image_source_{s}"] for r in records for s in "AB")
    print(f"  images: {2 * n} ({', '.join(f'{k}: {v}' for k, v in sorted(sources.items()))})")

    kept = capitalized_first_words(rec[f"description_{s}"] for rec in records for s in "AB")
    print("\nFirst words kept capitalized (check they are proper nouns or adjectives;")
    print("add any common word to LOWERCASE_FIRST_WORDS):")
    print("  " + ", ".join(kept))


if __name__ == "__main__":
    main()
