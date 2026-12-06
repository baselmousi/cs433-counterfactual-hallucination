"""Build data/final/pairs_pilot.jsonl: the included pilot pairs, ready for benchmarking.

Run from the repo root:
    python scripts/build_pilot_pairs.py

Inputs (all under data/):
    raw/adjudication/majority432_adjudication_final.xlsx   final adjudication sheet
    raw/pilot/pairs.jsonl                                    pilot pairs as shown to annotators
    raw/pilot/annotations.jsonl                              the 3 annotators' answers
    images/<pair_id>_A.jpg, images/<pair_id>_B.jpg           original (unboxed) images

Image paths in the output are relative to the repo root (e.g. "data/images/v4-2_A.jpg").
The script fails loudly if the sheet is inconsistent; it never guesses.
"""

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "data/raw/adjudication/majority432_adjudication_final.xlsx"
PILOT_PAIRS = ROOT / "data/raw/pilot/pairs.jsonl"
PILOT_ANN = ROOT / "data/raw/pilot/annotations.jsonl"
IMAGES_DIR = Path("data/images")  # relative to repo root
OUT = ROOT / "data/final/pairs_pilot.jsonl"

ANNOTATORS = ["Basel", "Rayane", "Josselin"]
DECISIONS = {"keep original", "use editor's version", "merged / rewritten"}


def normalize_desc(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s)).strip().replace("’", "'")
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    if s and not s.endswith("."):
        s += "."
    return s


# First words that are common nouns/adjectives and must be lowercased inside a statement.
# Code cannot tell these from proper nouns ("Wadi Rum", "Japanese"), so this list is
# reviewed by hand. Extend it when new descriptions arrive (the script prints candidates).
LOWERCASE_FIRST_WORDS = {
    "A", "An", "The", "Traditional",
    "Dragon's", "Ice", "Shisha", "Tzatziki", "Empanadas", "Ful", "Palak", "Sumo",
}


def to_statement(desc: str) -> str:
    """'A Senegalese riti.' -> 'This image shows a Senegalese riti.' (proper nouns untouched)."""
    first, _, rest = desc.partition(" ")
    if first.rstrip(".,") in LOWERCASE_FIRST_WORDS:
        desc = first[0].lower() + first[1:] + (" " + rest if rest else "")
    return "This image shows " + desc


def norm_cmp(s) -> str:
    return " ".join(str(s or "").split()).rstrip(".").lower()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_sheet():
    ws = load_workbook(SHEET, data_only=True)["Adjudication"]
    header = [c.value for c in ws[1]]
    rows = [dict(zip(header, r)) for r in ws.iter_rows(min_row=2, values_only=True)]
    ids = [r["pair_id"] for r in rows]
    if len(ids) != len(set(ids)):
        sys.exit("duplicate pair_ids in the sheet")
    return rows


def check_row(r) -> list[str]:
    errs = []
    for s in "AB":
        dec, fin, orig = r[f"{s}_decision"], r[f"{s}_final_description"], r[f"{s}_original"]
        edits = [r[f"{s}_{a}_edit"] for a in ANNOTATORS if r[f"{s}_{a}_edit"]]
        if r["include"] == "Include" and dec not in DECISIONS:
            errs.append(f"{s}: decision is {dec!r}")
        if not fin and r["include"] == "Include":
            errs.append(f"{s}: empty final description")
        if dec == "keep original" and norm_cmp(fin) != norm_cmp(orig):
            errs.append(f"{s}: 'keep original' but final differs from original")
        if dec == "use editor's version" and norm_cmp(fin) not in {norm_cmp(e) for e in edits}:
            errs.append(f"{s}: \"use editor's version\" but final matches no edit")
    if r["include"] not in {"Include", "Exclude"}:
        errs.append(f"include is {r['include']!r}")
    if r["include"] == "Exclude" and not r["reason"]:
        errs.append("Exclude without a reason")
    return errs


def main():
    sheet = {r["pair_id"]: r for r in read_sheet() if r["set"] == "pilot"}
    pairs = {p["pair_id"]: p for p in map(json.loads, PILOT_PAIRS.open())}
    votes = defaultdict(dict)  # pair_id -> annotator -> answers
    for a in map(json.loads, PILOT_ANN.open()):
        votes[a["pair_id"]][a["annotator"]] = a["answers"]

    errors = {pid: e for pid, r in sheet.items() if (e := check_row(r))}
    if errors:
        for pid, e in errors.items():
            print(f"{pid}: {'; '.join(e)}")
        sys.exit(f"{len(errors)} pilot rows are inconsistent; fix the sheet first")

    records = []
    for pid, r in sorted(sheet.items(), key=lambda kv: int(kv[0].split("-")[1])):
        if r["include"] != "Include":
            continue
        p = pairs[pid]
        rec = {"pair_id": pid, "set": "pilot", "topic": p["topic"]}
        for s in "AB":
            img = IMAGES_DIR / f"{pid}_{s}.jpg"
            if not (ROOT / img).exists():
                sys.exit(f"missing image {img}")
            desc = normalize_desc(r[f"{s}_final_description"])
            rats = sorted(p[f"rationales_{s}"], key=lambda x: x["n"])
            n_yes = sum(votes[pid][a][f"rationale_valid_{s}"] == "Yes" for a in ANNOTATORS)
            rec |= {
                f"label_{s}": p[f"label_{s}"],
                f"description_{s}": desc,
                f"statement_{s}": to_statement(desc),
                f"original_description_{s}": p[f"description_{s}"],
                f"description_decision_{s}": r[f"{s}_decision"],
                f"rationale_{s}": [x["text"] for x in rats],
                f"rationale_boxes_{s}": [x["box_0_1000"] for x in rats],
                f"rationale_valid_{s}": n_yes >= 2,
                f"image_{s}": str(img),
                f"image_sha256_{s}": sha256(ROOT / img),
                f"source_url_{s}": None,
                f"image_source_{s}": "pilot_original",
                f"label_conflict_{s}": None,  # the pilot had no automatic label check
                f"desc_has_culture_{s}": None,
            }
        rec |= {
            "in_unanimous_set": r["agreement"].startswith("unanimous"),
            "trust_tier": r["trust_tier"] or None,
            "text_cue": None,
            "pair_type": None,
        }
        records.append(rec)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_unan = sum(r["in_unanimous_set"] for r in records)
    n_rat = sum(r["rationale_valid_A"] and r["rationale_valid_B"] for r in records)
    print(f"wrote {len(records)} pairs to {OUT.relative_to(ROOT)}")
    print(f"  unanimous: {n_unan}, majority-only: {len(records) - n_unan}")
    print(f"  both rationales valid (majority Yes): {n_rat}")

    kept = sorted({rec[f"description_{s}"].split()[0].rstrip(".,")
                   for rec in records for s in "AB"} - LOWERCASE_FIRST_WORDS)
    print("\nFirst words kept capitalized (check they are proper nouns or adjectives;")
    print("add any common word to LOWERCASE_FIRST_WORDS):")
    print("  " + ", ".join(kept))


if __name__ == "__main__":
    main()
