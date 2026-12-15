"""Build and check the pairs files: sheet reader, sheet consistency checks, description
normalization, and record builders for the pilot and Batch 1.

All paths are relative to the repo root. Inputs (gitignored, under data/raw/):
    adjudication/majority432_adjudication_final.xlsx   final adjudication sheet
    pilot/pairs.jsonl, pilot/annotations.jsonl         pilot pairs and the 3 annotators' answers
    batch1_label_studio/<Annotator>_*.json             Batch 1 Label Studio exports (one each)
    batch1_plain_images/index.csv + <pair_id>_<A|B>.jpg  Batch 1 display copies from Label Studio

Images used by the benchmark are in data/images/. Batch 1 images are the Label Studio display
copies: they are checked against index.csv (file -> the task's image_plain path) and against
the copy in batch1_plain_images/; image_sha256 is the hash of our own file.

Every check fails loudly; nothing is guessed. Unknown tags are null.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmark.statements import to_statement

ROOT = Path(__file__).resolve().parents[2]
SHEET = Path("data/raw/adjudication/majority432_adjudication_final.xlsx")
PILOT_PAIRS = Path("data/raw/pilot/pairs.jsonl")
PILOT_ANN = Path("data/raw/pilot/annotations.jsonl")
BATCH1_DIR = Path("data/raw/batch1_label_studio")
BATCH1_IMAGES = Path("data/raw/batch1_plain_images")
IMAGES_DIR = Path("data/images")

ANNOTATORS = ("Basel", "Rayane", "Josselin")
DECISIONS = {"keep original", "use editor's version", "merged / rewritten"}

_SIDE_FIELDS = [
    "label", "description", "statement", "original_description", "description_decision",
    "rationale", "rationale_boxes", "rationale_valid", "image", "image_sha256", "source_url",
    "image_source", "label_conflict", "desc_has_culture",
]
RECORD_FIELDS = (
    ["pair_id", "set", "topic"]
    + [f"{f}_{s}" for s in "AB" for f in _SIDE_FIELDS]
    + ["in_unanimous_set", "trust_tier", "text_cue", "pair_type"]
)

Record = dict[str, Any]
Row = dict[str, Any]


# --- small helpers ----------------------------------------------------------------------------


def normalize_desc(s: str) -> str:
    """Collapse whitespace, straight apostrophes, capital first letter, exactly one final period."""
    s = re.sub(r"\s+", " ", str(s)).strip().replace("’", "'")
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    if s:
        s = s.rstrip(".") + "."
    return s


def norm_cmp(s: Any) -> str:
    """Comparison key ignoring whitespace, case and the final period."""
    return " ".join(str(s or "").split()).rstrip(".").lower()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_number(pair_id: str) -> int:
    """'v4-52' -> 52, 'web-426' -> 426 (sort key)."""
    return int(pair_id.split("-")[1])


def image_path(pair_id: str, side: str) -> Path:
    """Repo-relative image path, e.g. data/images/v4-2_A.jpg."""
    return IMAGES_DIR / f"{pair_id}_{side}.jpg"


def load_pairs(path: Path, unanimous_only: bool = False) -> list[Record]:
    """Read a pairs file (pairs.jsonl / pairs_pilot.jsonl); optionally keep the unanimous set."""
    with Path(path).open(encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    if unanimous_only:
        pairs = [p for p in pairs if p["in_unanimous_set"]]
    return pairs


def write_jsonl(records: list[Record], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# --- the adjudication sheet -------------------------------------------------------------------


def read_sheet(path: Path | None = None) -> list[Row]:
    """Rows of the 'Adjudication' sheet as dicts keyed by header. Needs the `build` extra."""
    from openpyxl import load_workbook  # only the builders need openpyxl

    ws = load_workbook(path or ROOT / SHEET, data_only=True)["Adjudication"]
    header = [c.value for c in ws[1]]
    rows = [dict(zip(header, r, strict=True)) for r in ws.iter_rows(min_row=2, values_only=True)]
    _check_unique([r["pair_id"] for r in rows])
    return rows


def _check_unique(pair_ids: list[str]) -> None:
    seen, dups = set(), set()
    for pid in pair_ids:
        (dups if pid in seen else seen).add(pid)
    if dups:
        raise ValueError(f"duplicate pair_ids in the sheet: {sorted(dups)}")


def check_row(r: Row) -> list[str]:
    """Consistency problems of one sheet row (empty list if none)."""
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
    return errs


def check_sheet(rows: list[Row]) -> dict[str, list[str]]:
    """pair_id -> problems, for every inconsistent row. Raises on duplicate pair_ids."""
    _check_unique([r["pair_id"] for r in rows])
    return {r["pair_id"]: e for r in rows if (e := check_row(r))}


def _common(r: Row) -> Record:
    return {
        "in_unanimous_set": r["agreement"].startswith("unanimous"),
        "trust_tier": r["trust_tier"] or None,
        "text_cue": None,
        "pair_type": None,
    }


# --- pilot ------------------------------------------------------------------------------------


def load_pilot(root: Path = ROOT) -> tuple[dict[str, dict], dict[str, dict[str, dict]]]:
    """(pair_id -> pilot pair, pair_id -> annotator -> answers)."""
    with (root / PILOT_PAIRS).open(encoding="utf-8") as f:
        pairs = {p["pair_id"]: p for p in map(json.loads, f)}
    votes: dict[str, dict[str, dict]] = defaultdict(dict)
    with (root / PILOT_ANN).open(encoding="utf-8") as f:
        for a in map(json.loads, f):
            votes[a["pair_id"]][a["annotator"]] = a["answers"]
    return pairs, votes


def pilot_records(
    rows: list[Row], pairs: dict[str, dict], votes: dict[str, dict[str, dict]],
    root: Path = ROOT,
) -> list[Record]:
    """Records for the included pilot rows, sorted by pair number."""
    records = []
    for r in sorted(rows, key=lambda r: pair_number(r["pair_id"])):
        if r["include"] != "Include":
            continue
        pid = r["pair_id"]
        p = pairs[pid]
        rec = {"pair_id": pid, "set": "pilot", "topic": p["topic"]}
        for s in "AB":
            img = image_path(pid, s)
            if not (root / img).exists():
                raise FileNotFoundError(f"missing image {img}")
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
                f"image_{s}": img.as_posix(),
                f"image_sha256_{s}": sha256_file(root / img),
                f"source_url_{s}": None,
                f"image_source_{s}": "pilot_original",
                f"label_conflict_{s}": None,  # the pilot had no automatic label check
                f"desc_has_culture_{s}": None,
            }
        records.append(rec | _common(r))
    return records


# --- batch 1 ----------------------------------------------------------------------------------


def load_batch1_tasks(root: Path = ROOT) -> dict[str, dict[str, dict]]:
    """annotator -> pair_id -> Label Studio task, from one export file per annotator."""
    tasks = {}
    for a in ANNOTATORS:
        files = sorted((root / BATCH1_DIR).glob(f"{a}_*.json"))
        if len(files) != 1:
            raise ValueError(f"expected one Label Studio export for {a}, found {files}")
        with files[0].open(encoding="utf-8") as f:
            tasks[a] = {t["data"]["pair_id"]: t for t in json.load(f)}
    return tasks


def load_batch1_index(root: Path = ROOT) -> dict[str, dict]:
    """filename -> row of data/raw/batch1_plain_images/index.csv (where each copy came from)."""
    with (root / BATCH1_IMAGES / "index.csv").open(encoding="utf-8", newline="") as f:
        return {row["filename"]: row for row in csv.DictReader(f)}


def _check_image(pid: str, s: str, data: dict, index: dict[str, dict], root: Path) -> list[str]:
    """Problems with the Batch 1 image of one side (empty list if none)."""
    img = image_path(pid, s)
    if not (root / img).exists():
        return [f"{s}: missing image {img}"]
    row = index.get(img.name)
    if row is None:
        return [f"{s}: {img.name} not in {BATCH1_IMAGES}/index.csv"]
    errs = []
    if (row["pair_id"], row["side"]) != (pid, s) or row["label_studio_path"] != data[
        f"image_plain_{s}"
    ]:
        errs.append(f"{s}: index.csv does not point to the task's display copy")
    copy = root / BATCH1_IMAGES / img.name
    if not copy.exists() or sha256_file(copy) != sha256_file(root / img):
        errs.append(f"{s}: image differs from {BATCH1_IMAGES}/{img.name}")
    return errs


def _submitted(task: dict) -> list[dict]:
    return [an for an in task["annotations"] if not an["was_cancelled"]]


def _choice(task: dict, question: str) -> str | None:
    (annotation,) = _submitted(task)
    for r in annotation["result"]:
        if r["from_name"] == question and r["type"] == "choices":
            return r["value"]["choices"][0]
    return None


def check_batch1(
    rows: list[Row], tasks: dict[str, dict[str, dict]], root: Path = ROOT,
) -> dict[str, list[str]]:
    """pair_id -> problems between included sheet rows, the Label Studio tasks and the images.

    Every included pair needs both images in data/images/, each the task's display copy.
    """
    index = load_batch1_index(root)
    problems = {}
    for r in rows:
        if r["include"] != "Include":
            continue
        pid, errs = r["pair_id"], []
        missing = [a for a in ANNOTATORS if pid not in tasks[a]]
        errs += [f"no task for {a}" for a in missing]
        if not missing:
            data = tasks[ANNOTATORS[0]][pid]["data"]
            if any(tasks[a][pid]["data"] != data for a in ANNOTATORS[1:]):
                errs.append("task data differs between annotators")
            for a in ANNOTATORS:
                n = len(_submitted(tasks[a][pid]))
                if n != 1:
                    errs.append(f"{a}: expected 1 submitted annotation, found {n}")
                    continue
                errs += [f"{a}: no rationale_valid_{s} answer" for s in "AB"
                         if _choice(tasks[a][pid], f"rationale_valid_{s}") is None]
            if r["topic"] != data["topic"]:
                errs.append("topic differs from the Label Studio task")
            for s in "AB":
                if r[f"label_{s}"] != data[f"label_{s}"]:
                    errs.append(f"{s}: label differs from the Label Studio task")
                if r[f"{s}_original"] != data[f"description_{s}"]:
                    errs.append(f"{s}: original description differs from the Label Studio task")
                if len(data[f"rationale_{s}"]) != len(data[f"rationale_boxes_{s}"]):
                    errs.append(f"{s}: rationale and box counts differ")
                errs += _check_image(pid, s, data, index, root)
        if errs:
            problems[pid] = errs
    return problems


def batch1_records(
    rows: list[Row], tasks: dict[str, dict[str, dict]], root: Path = ROOT,
) -> list[Record]:
    """Records for the included Batch 1 rows, sorted by pair number.

    Any check_batch1 problem (including a missing image) raises.
    """
    problems = check_batch1(rows, tasks, root)
    if problems:
        lines = [f"{pid}: {'; '.join(e)}" for pid, e in problems.items()]
        raise ValueError("batch1 inconsistencies:\n" + "\n".join(lines))
    records = []
    for r in sorted(rows, key=lambda r: pair_number(r["pair_id"])):
        if r["include"] != "Include":
            continue
        pid = r["pair_id"]
        data = tasks[ANNOTATORS[0]][pid]["data"]
        rec = {"pair_id": pid, "set": "batch1", "topic": data["topic"]}
        for s in "AB":
            img = image_path(pid, s)
            desc = normalize_desc(r[f"{s}_final_description"])
            n_yes = sum(_choice(tasks[a][pid], f"rationale_valid_{s}") == "Yes"
                        for a in ANNOTATORS)
            rec |= {
                f"label_{s}": data[f"label_{s}"],
                f"description_{s}": desc,
                f"statement_{s}": to_statement(desc),
                f"original_description_{s}": data[f"description_{s}"],
                f"description_decision_{s}": r[f"{s}_decision"],
                f"rationale_{s}": list(data[f"rationale_{s}"]),
                f"rationale_boxes_{s}": [list(b) for b in data[f"rationale_boxes_{s}"]],
                f"rationale_valid_{s}": n_yes >= 2,
                f"image_{s}": img.as_posix(),
                f"image_sha256_{s}": sha256_file(root / img),
                f"source_url_{s}": data[f"source_url_{s}"],
                f"image_source_{s}": "labelstudio",
                f"label_conflict_{s}": data["label_check"][s]["verdict"] == "conflict",
                f"desc_has_culture_{s}": None,
            }
        records.append(rec | _common(r))
    return records
