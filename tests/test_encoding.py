"""Every text file the package and the scripts open uses an explicit encoding (Windows
defaults to the locale's code page), and pairs records store POSIX image paths."""

import ast
import subprocess
from pathlib import Path

import pytest

from benchmark import dataset as ds

ROOT = Path(__file__).resolve().parents[1]
_METHODS = {"open", "read_text", "write_text"}
_BINARY_RECEIVERS = {"Image"}  # PIL.Image.open reads image bytes


def _source_files() -> list[Path]:
    """src/benchmark/**/*.py and the tracked scripts/*.py (local-only helpers are skipped)."""
    files = sorted((ROOT / "src/benchmark").rglob("*.py"))
    try:
        out = subprocess.run(["git", "ls-files", "scripts/*.py"], cwd=ROOT, check=True,
                             capture_output=True, text=True).stdout.split()
        scripts = [ROOT / f for f in out]
    except (OSError, subprocess.CalledProcessError):
        scripts = sorted((ROOT / "scripts").glob("*.py"))
    return files + scripts


def _mode(call: ast.Call, builtin: bool) -> str | None:
    for kw in call.keywords:
        if kw.arg == "mode":
            return kw.value.value if isinstance(kw.value, ast.Constant) else None
    pos = 1 if builtin else 0
    if len(call.args) > pos and isinstance(call.args[pos], ast.Constant):
        return call.args[pos].value
    return "r"


def _calls_without_encoding(source: str) -> list[tuple[int, str]]:
    """(line, call) for every text-mode open()/read_text()/write_text() without encoding=."""
    bad = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Name) and f.id == "open":
            name, mode = "open", _mode(node, builtin=True)
        elif isinstance(f, ast.Attribute) and f.attr in _METHODS:
            if isinstance(f.value, ast.Name) and f.value.id in _BINARY_RECEIVERS:
                continue
            name = f.attr
            mode = _mode(node, builtin=False) if f.attr == "open" else "r"
        else:
            continue
        if mode is not None and "b" in mode:
            continue
        if not any(kw.arg == "encoding" for kw in node.keywords):
            bad.append((node.lineno, name))
    return sorted(bad)


def test_source_files_found():
    names = {p.name for p in _source_files()}
    assert {"run.py", "dataset.py", "report.py", "make_report.py"} <= names


@pytest.mark.parametrize("path", _source_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_text_io_passes_encoding(path):
    assert _calls_without_encoding(path.read_text(encoding="utf-8")) == []


def test_checker_flags_missing_encoding():
    src = ("open(p)\n"
           "open(p, 'rb')\n"
           "p.open('w')\n"
           "p.read_text()\n"
           "p.read_bytes()\n"
           "p.write_text(s, encoding='utf-8')\n"
           "Image.open(p)\n"
           "p.open(mode='ab')\n"
           "p.open('a', encoding='utf-8', newline='\\n')\n")
    assert _calls_without_encoding(src) == [(1, "open"), (3, "open"), (4, "read_text")]


def _pilot_inputs(root: Path):
    (root / "data/images").mkdir(parents=True)
    for s in "AB":
        (root / f"data/images/v4-1_{s}.jpg").write_bytes(f"img {s}".encode())
    row = {"pair_id": "v4-1", "include": "Include", "agreement": "unanimous (3/3)",
           "trust_tier": None}
    pair = {"topic": "Topic"}
    for s in "AB":
        row |= {f"{s}_final_description": f"Final {s}.", f"{s}_decision": "keep original"}
        pair |= {f"label_{s}": f"label {s}", f"description_{s}": f"Final {s}.",
                 f"rationales_{s}": [{"n": 1, "text": "r", "box_0_1000": [0, 0, 1, 1]}]}
    votes = {a: {"rationale_valid_A": "Yes", "rationale_valid_B": "No"} for a in ds.ANNOTATORS}
    return [row], {"v4-1": pair}, {"v4-1": votes}


def test_pilot_records_store_posix_paths(tmp_path):
    (rec,) = ds.pilot_records(*_pilot_inputs(tmp_path), root=tmp_path)
    for s in "AB":
        assert rec[f"image_{s}"] == f"data/images/v4-1_{s}.jpg"
        assert "\\" not in rec[f"image_{s}"]
