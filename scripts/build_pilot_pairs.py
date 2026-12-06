"""Build data/final/pairs_pilot.jsonl: the included pilot pairs, ready for benchmarking.

Run from the repo root (needs the `build` extra for openpyxl):
    uv run --extra build python scripts/build_pilot_pairs.py

Inputs (all under data/):
    raw/adjudication/majority432_adjudication_final.xlsx   final adjudication sheet
    raw/pilot/pairs.jsonl                                    pilot pairs as shown to annotators
    raw/pilot/annotations.jsonl                              the 3 annotators' answers
    images/<pair_id>_A.jpg, images/<pair_id>_B.jpg           original (unboxed) images

Image paths in the output are relative to the repo root (e.g. "data/images/v4-2_A.jpg").
The script fails loudly if the sheet is inconsistent; it never guesses.
The logic lives in benchmark.dataset; scripts/build_dataset.py builds the full dataset.
"""

import sys

from benchmark import dataset as ds
from benchmark.statements import capitalized_first_words

OUT = ds.ROOT / "data/final/pairs_pilot.jsonl"


def main():
    rows = [r for r in ds.read_sheet() if r["set"] == "pilot"]
    errors = ds.check_sheet(rows)
    if errors:
        for pid, e in errors.items():
            print(f"{pid}: {'; '.join(e)}")
        sys.exit(f"{len(errors)} pilot rows are inconsistent; fix the sheet first")

    pairs, votes = ds.load_pilot()
    records = ds.pilot_records(rows, pairs, votes)
    ds.write_jsonl(records, OUT)

    n_unan = sum(r["in_unanimous_set"] for r in records)
    n_rat = sum(r["rationale_valid_A"] and r["rationale_valid_B"] for r in records)
    print(f"wrote {len(records)} pairs to {OUT.relative_to(ds.ROOT)}")
    print(f"  unanimous: {n_unan}, majority-only: {len(records) - n_unan}")
    print(f"  both rationales valid (majority Yes): {n_rat}")

    kept = capitalized_first_words(rec[f"description_{s}"] for rec in records for s in "AB")
    print("\nFirst words kept capitalized (check they are proper nouns or adjectives;")
    print("add any common word to LOWERCASE_FIRST_WORDS):")
    print("  " + ", ".join(kept))


if __name__ == "__main__":
    main()
