"""Tests for the derived reparse (benchmark.reparse, scripts/reparse.py) and load_run with
derived answers."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from benchmark import report
from benchmark.items import build_items, fc_options, load_prompt
from benchmark.reparse import load_report_runs, reparse_run

ROOT = Path(__file__).resolve().parents[1]
REFUSAL = "Neither A nor B. The image shows people in the ocean with orange buo"
PAIR = {"pair_id": "web-1", "description_A": "A red kite.", "description_B": "A blue boat.",
        "statement_A": "This image shows a red kite.",
        "statement_B": "This image shows a blue boat.",
        "image_A": "data/images/web-1_A.jpg", "image_B": "data/images/web-1_B.jpg",
        "image_source_A": "labelstudio", "image_source_B": "labelstudio",
        "in_unanimous_set": True}

# (item_id, condition, prompt_id, role, order, gold, stored parsed, raw_output, error)
ITEMS = [
    ("tf|tf_v1|web-1|AA", "tf", "tf_v1", "AA", None, "T", "T", "True", None),
    ("tf|tf_v1|web-1|AB", "tf", "tf_v1", "AB", None, "F", "F", "False.", None),
    ("tf|tf_v1|web-1|BB", "tf", "tf_v1", "BB", None, "T", None, None, "CUDA OOM"),
    ("tf|tf_v1|web-1|BA", "tf", "tf_v1", "BA", None, "F", "T", "True", None),
    ("fc|fc_v1|web-1|A|order=AB", "fc", "fc_v1", "A", "AB", "A", "A", "A", None),
    ("fc|fc_v1|web-1|A|order=BA", "fc", "fc_v1", "A", "BA", "B", "A", REFUSAL, None),
    ("fc|fc_v1|web-1|B|order=AB", "fc", "fc_v1", "B", "AB", "B", "B", "A blue boat.", None),
    ("fc|fc_v1|web-1|B|order=BA", "fc", "fc_v1", "B", "BA", "A", "A", "(A)", None),
]


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_run(root: Path, run_id: str = "full_mock", stored: dict | None = None) -> Path:
    """A finished run under root/runs/<run_id>; `stored` overrides stored parsed by item_id."""
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True)
    plan, results = [], []
    for i, (item_id, cond, prompt_id, role, order, gold, parsed, raw, err) in enumerate(ITEMS):
        key = f"key{i}"
        plan.append({"model_id": "mock/m", "cache_key": key, "item_id": item_id,
                     "condition": cond, "prompt_id": prompt_id, "pair_id": "web-1",
                     "role": role, "order": order, "gold": gold, "in_unanimous_set": True})
        rec = {"run_id": run_id, "cache_key": key, "item_id": item_id, "model_id": "mock/m",
               "raw_output": raw, "parsed": (stored or {}).get(item_id, parsed),
               "logprob_true": -0.1 * i, "logprob_false": -1.0, "error": err}
        if item_id.endswith("|AA"):  # an earlier failed attempt: the later success wins
            results.append(rec | {"raw_output": None, "parsed": None, "error": "timeout"})
        results.append(rec)
    _write_jsonl(run_dir / "plan.jsonl", plan)
    _write_jsonl(run_dir / "results.jsonl", results)
    (run_dir / "runs.jsonl").write_text("{}\n", encoding="utf-8")
    return run_dir


def test_fc_options_match_build_items():
    items = build_items([PAIR], "fc", load_prompt("fc_v1"))
    assert len(items) == 4
    for it in items:
        assert it.meta["options"] == fc_options(PAIR, it.meta["order"])
    assert fc_options(PAIR, "BA") == {"A": "A blue boat.", "B": "A red kite."}


def test_reparse_run_finds_only_the_refusal(tmp_path):
    answers, changes = reparse_run(make_run(tmp_path), [PAIR])
    assert [a["item_id"] for a in answers] == [it[0] for it in ITEMS]  # plan order
    assert [a["parsed"] for a in answers] == ["T", "F", None, "T", "A", "X", "B", "A"]
    assert answers[2]["error"] == "CUDA OOM"
    assert answers[0]["error"] is None  # the success, not the earlier timeout
    assert changes == [{"run": "full_mock", "item_id": "fc|fc_v1|web-1|A|order=BA",
                        "condition": "fc", "old": "A", "new": "X",
                        "rule": "fc_refusal_prefix"}]


def test_reparse_run_labels_other_changes_unexpected(tmp_path):
    run = make_run(tmp_path, stored={"tf|tf_v1|web-1|AA": "F"})
    _, changes = reparse_run(run, [PAIR])
    rules = {c["item_id"]: c["rule"] for c in changes}
    assert rules == {"tf|tf_v1|web-1|AA": "unexpected",
                     "fc|fc_v1|web-1|A|order=BA": "fc_refusal_prefix"}


def test_reparse_run_needs_every_result(tmp_path):
    run = make_run(tmp_path)
    lines = (run / "results.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (run / "results.jsonl").write_text("".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="no result"):
        reparse_run(run, [PAIR])


def _answers_file(tmp_path, run):
    answers, _ = reparse_run(run, [PAIR])
    path = tmp_path / "answers.jsonl"
    _write_jsonl(path, answers)
    return path


def test_load_run_reads_derived_answers(tmp_path):
    run = make_run(tmp_path)
    raw = report.load_run(run).set_index("item_id")
    der = report.load_run(run, _answers_file(tmp_path, run)).set_index("item_id")
    item = "fc|fc_v1|web-1|A|order=BA"
    assert raw.loc[item, "parsed"] == "A"
    assert der.loc[item, "parsed"] == "X"
    others = der.index != item
    assert der["parsed"][others].equals(raw["parsed"][others])
    assert der["logprob_true"].equals(raw["logprob_true"])
    assert der.loc["tf|tf_v1|web-1|BB", "error"] == "CUDA OOM"
    assert list(der.columns) == list(raw.columns)


def test_load_run_rejects_incomplete_answers(tmp_path):
    run = make_run(tmp_path)
    path = _answers_file(tmp_path, run)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[1:]), encoding="utf-8")
    with pytest.raises(ValueError, match="no answer"):
        report.load_run(run, path)


def test_summarize_with_derived_answers(tmp_path):
    run = make_run(tmp_path)
    t = report.summarize(run, n_boot=20, answers_path=_answers_file(tmp_path, run))
    fc = t[(t["condition"] == "fc")].set_index("metric")["value"]
    assert fc["x_rate"] == pytest.approx(0.25)  # the refusal
    assert fc["item_accuracy"] == pytest.approx(0.75)  # the 3 others are right
    tf = t[t["condition"] == "tf"]
    assert set(tf["status"]) == {"incomplete (1 items)"}  # the errored item


def _cli(tmp_path, run_ids, out=None):
    runs_file = tmp_path / "report_runs.yaml"
    runs_file.write_text(yaml.safe_dump({"models": [
        {"label": r, "full": r, "abstain": f"{r}_abstain"} for r in run_ids]}),
        encoding="utf-8")
    pairs = tmp_path / "pairs.jsonl"
    _write_jsonl(pairs, [PAIR])
    cmd = [sys.executable, str(ROOT / "scripts/reparse.py"), "--results-root", str(tmp_path),
           "--runs-file", str(runs_file), "--pairs", str(pairs),
           "--report-tables", str(tmp_path / "tables")]
    if out is not None:
        cmd += ["--out", str(out)]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


def test_cli_writes_answers_and_changes_deterministically(tmp_path):
    make_run(tmp_path, "full_mock")
    make_run(tmp_path, "full_mock_abstain")
    first = _cli(tmp_path, ["full_mock"])
    assert first.returncode == 0, first.stderr
    files = [tmp_path / "derived/full_mock/answers.jsonl",
             tmp_path / "derived/full_mock_abstain/answers.jsonl",
             tmp_path / "derived/changes.csv", tmp_path / "tables/derived_changes.csv"]
    before = [f.read_bytes() for f in files]
    with files[2].open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["run"], r["item_id"], r["old"], r["new"], r["rule"]) for r in rows] == [
        (run, "fc|fc_v1|web-1|A|order=BA", "A", "X", "fc_refusal_prefix")
        for run in ("full_mock", "full_mock_abstain")]
    assert files[2].read_bytes() == files[3].read_bytes()
    first_answer = json.loads(files[0].read_text(encoding="utf-8").splitlines()[0])
    assert list(first_answer) == ["cache_key", "item_id", "model_id", "parsed", "error"]
    again = _cli(tmp_path, ["full_mock"])
    assert again.returncode == 0, again.stderr
    assert [f.read_bytes() for f in files] == before
    raw = (tmp_path / "runs/full_mock/results.jsonl").read_text(encoding="utf-8")
    assert '"parsed": "A"' in raw  # the raw files are never rewritten


def test_cli_out_folder(tmp_path):
    make_run(tmp_path, "full_mock")
    make_run(tmp_path, "full_mock_abstain")
    res = _cli(tmp_path, ["full_mock"], out=tmp_path / "rebuild")
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "rebuild/derived/changes.csv").exists()
    assert not (tmp_path / "derived").exists()


def test_cli_exits_1_on_unexpected_change(tmp_path):
    make_run(tmp_path, "full_mock", stored={"tf|tf_v1|web-1|AB": "T"})
    make_run(tmp_path, "full_mock_abstain")
    res = _cli(tmp_path, ["full_mock"])
    assert res.returncode == 1
    assert "unexpected" in res.stderr + res.stdout
    with (tmp_path / "derived/changes.csv").open(encoding="utf-8", newline="") as f:
        assert "unexpected" in {r["rule"] for r in csv.DictReader(f)}


def test_report_runs_file():
    run_ids = load_report_runs(ROOT / "configs/report_runs.yaml")
    assert len(run_ids) == 26
    models = yaml.safe_load((ROOT / "configs/report_runs.yaml").read_text(encoding="utf-8"))
    assert len(models["models"]) == 13
    configured = {yaml.safe_load(p.read_text(encoding="utf-8"))["run_id"]
                  for p in (ROOT / "configs/experiments").glob("*.yaml")}
    assert set(run_ids) <= configured
    assert not [r for r in run_ids if "tf_v0" in r or r.startswith("pilot")]
