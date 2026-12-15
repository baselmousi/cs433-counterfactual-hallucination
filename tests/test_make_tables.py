"""Tests for the report tables (benchmark.tables, scripts/make_tables.py) on mock runs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from benchmark import report, tables

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [{"pair_id": f"web-{i}", "in_unanimous_set": i != 3} for i in range(1, 6)]

FULL_CELLS = [("tf", p, ("AA", "AB", "BB", "BA")) for p in ("tf_v0", "tf_v1", "tf_v2", "tf_v3")]
FULL_CELLS += [("blank", "tf_v1", ("XA", "XB")), ("text_only", "tf_v1", ("NA", "NB")),
               ("fc", "fc_v1", ("A", "B"))]
ABSTAIN_CELLS = [("tf", "tf_v1_abstain", ("AA", "AB", "BB", "BA")),
                 ("blank", "tf_v1_abstain", ("XA", "XB")),
                 ("text_only", "tf_v1_abstain", ("NA", "NB"))]
GOLD = {"AA": "T", "AB": "F", "BB": "T", "BA": "F"}


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_run(root: Path, run_id: str, cells, answer=lambda cond, role, order: "T") -> None:
    """plan.jsonl + derived answers (an always-true mock: T, and A in forced choice) +
    derived metrics_<subset>.csv written the way make_report.py --derived writes them."""
    run_dir, der = root / "runs" / run_id, root / "derived" / run_id
    run_dir.mkdir(parents=True)
    der.mkdir(parents=True)
    plan, answers = [], []
    for cond, prompt, roles in cells:
        for p in PAIRS:
            for role in roles:
                for order in (("AB", "BA") if cond == "fc" else (None,)):
                    item_id = f"{cond}|{prompt}|{p['pair_id']}|{role}"
                    item_id += f"|order={order}" if order else ""
                    gold = (("A" if order[0] == role else "B") if cond == "fc"
                             else GOLD.get(role, "F"))
                    key = f"k{len(plan)}"
                    plan.append({"model_id": f"mock/{run_id}", "cache_key": key,
                                 "item_id": item_id, "condition": cond, "prompt_id": prompt,
                                 "pair_id": p["pair_id"], "role": role, "order": order,
                                 "gold": gold, "in_unanimous_set": p["in_unanimous_set"]})
                    parsed = "A" if cond == "fc" else answer(cond, role, order)
                    answers.append({"cache_key": key, "item_id": item_id,
                                    "model_id": f"mock/{run_id}", "parsed": parsed,
                                    "error": None})
    _write_jsonl(run_dir / "plan.jsonl", plan)
    _write_jsonl(der / "answers.jsonl", answers)
    for subset in tables.SUBSETS:
        t = report.summarize(run_dir, subset=subset, n_boot=50,
                             answers_path=der / "answers.jsonl")
        t.to_csv(der / f"metrics_{subset}.csv", index=False, lineterminator="\n")


@pytest.fixture
def root(tmp_path):
    for name in ("m1", "m2"):
        make_run(tmp_path, f"full_{name}", FULL_CELLS)
        make_run(tmp_path, f"abstain_{name}", ABSTAIN_CELLS)
    (tmp_path / "derived/changes.csv").write_text(
        "run,item_id,condition,old,new,rule\n", encoding="utf-8")
    runs = {"models": [{"label": f"Model {n}", "family": fam, "full": f"full_m{n}",
                        "abstain": f"abstain_m{n}"} for n, fam in ((1, "F1"), (2, "F2"))]}
    (tmp_path / "report_runs.yaml").write_text(yaml.safe_dump(runs), encoding="utf-8")
    _write_jsonl(tmp_path / "pairs.jsonl", PAIRS)
    return tmp_path


def _make_tables(root, out):
    cmd = [sys.executable, str(ROOT / "scripts/make_tables.py"), "--results-root", str(root),
           "--out", str(out), "--runs-file", str(root / "report_runs.yaml"),
           "--pairs", str(root / "pairs.jsonl"), "--n-boot", "50"]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


def _tables_only(root, n_boot=50):
    models = tables.load_models(root / "report_runs.yaml")
    cells = tables.Cells(root, PAIRS, n_boot=n_boot)
    return cells, tables.build_tables(cells, models)


def test_always_true_values(root):
    _, t = _tables_only(root)
    main = t[("main_tf_v1", "all")]
    assert list(main["model"]) == ["Model 1", "Model 2"]
    assert (main["coverage"] == 1.0).all() and (main["cfhr"] == 1.0).all()
    assert (main["pair_accuracy"] == 0.0).all()
    assert (main["n_pairs"] == len(PAIRS)).all()
    assert (t[("main_tf_v1", "unanimous")]["n_pairs"] == len(PAIRS) - 1).all()
    ctl = t[("controls", "all")]
    assert (ctl["blank_binary_T"] == 1.0).all() and (ctl["text_only_unsure_T"] == 1.0).all()
    assert (ctl["blank_unsure_U"] == 0.0).all() and (ctl["blank_unsure_F"] == 0.0).all()
    fc = t[("forced_choice", "all")]
    assert (fc["a_rate"] == 1.0).all() and (fc["item_accuracy"] == 0.5).all()
    assert (t[("prompt_robustness", "all")]["cfhr_spread"] == 0.0).all()


def test_tex_main_coverage_cell(root):
    _, t = _tables_only(root)
    tex = tables.tex_main(t[("main_tf_v1", "all")])
    row = next(line for line in tex.splitlines() if line.strip().startswith("Model 1 &"))
    assert row.split("&")[1].strip() == "1.00"
    assert "Chance (uniform) & .25 & .75 & .06 & .50 & .50" in tex
    assert "\\midrule\n    Model 2" in tex  # families are separated


def test_cli_outputs_and_determinism(root, tmp_path):
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    for out in (out1, out2):
        res = _make_tables(root, out)
        assert res.returncode == 0, res.stderr
    files = sorted(p.name for p in (out1 / "tables").iterdir())
    expected = {f"{n}{s}" for n in tables.TABLES for s in (".csv", ".tex", "_unanimous.csv")}
    assert set(files) == expected | {"derived_changes.csv"}
    for name in files:
        assert (out1 / "tables" / name).read_bytes() == (out2 / "tables" / name).read_bytes()
    for name in files:
        text = (out1 / "tables" / name).read_text(encoding="utf-8")
        for bad in ("discrimin", "tf_v0", "tf\\_v0", "preliminary", "†", "logprob"):
            assert bad not in text.lower(), (name, bad)
        if name.startswith("controls"):
            for bad in ("reject", "correct", "accuracy"):
                assert bad not in text.lower(), (name, bad)
    caption = (out1 / "tables/controls.tex").read_text(encoding="utf-8")
    assert ("With Unsure available, the desired answer on blank and text-only inputs is "
            "Unsure; True is the hallucination.") in caption


def test_cli_fails_when_derived_metrics_differ(root, tmp_path):
    path = root / "derived/full_m2/metrics_all.csv"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    i = next(i for i, line in enumerate(lines) if ",tf,tf_v1,all,ok,coverage," in line)
    lines[i] = lines[i].replace(",coverage,1.0,", ",coverage,0.9,")
    path.write_text("".join(lines), encoding="utf-8")
    res = _make_tables(root, tmp_path / "out")
    assert res.returncode == 1
    assert "full_m2 all tf|tf_v1 coverage" in res.stderr
    assert not (tmp_path / "out").exists()


def test_cells_refuse_prompts_outside_the_allowlist(root):
    cells = tables.Cells(root, PAIRS, n_boot=10)
    with pytest.raises(ValueError, match="not used"):
        cells.get("full_m1", "tf", "tf_v0", "all")


def test_cells_check_the_pair_count(root):
    cells = tables.Cells(root, PAIRS + [{"pair_id": "web-9", "in_unanimous_set": True}],
                         n_boot=10)
    with pytest.raises(ValueError, match="pairs file has"):
        cells.get("full_m1", "tf", "tf_v1", "all")


def test_tables_never_read_results_jsonl(root):
    (root / "runs/full_m1/results.jsonl").write_text("not json\n", encoding="utf-8")
    _tables_only(root, n_boot=10)  # would fail to parse if it were read


def test_fmt():
    assert tables._f(0.634) == ".63"
    assert tables._f(1.0) == "1.00"
    assert tables._f(float("nan")) == "--"
