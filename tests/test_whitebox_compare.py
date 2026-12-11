"""The cross-model comparison and the status report, on made-up runs."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from interpretability import compare, summary, viz  # noqa: E402

SCRIPTS = Path(__file__).parents[1] / "scripts"


def make_run(root, method, model, maps, n=6):
    """A run directory; maps: example number -> support values of its 8 regions."""
    d = root / f"compare_{method}_{model}"
    examples = []
    for i in range(n):
        eid = f"p-{i // 2}__desc{'AB'[i % 2]}__tf_v1"
        (d / "examples" / eid).mkdir(parents=True)
        info = {"example_id": eid, "pair_id": f"p-{i // 2}", "status": "ok", "set": "batch1",
                "m_text_only": 0.0, "si_matching_m_image": 2.0 - i % 3,
                "si_other_m_image": -1.0, "si_matching_m_grey": 0.0,
                "si_matching_n50_frac": 0.1 + i / 50, "flags": ""}
        examples.append(info)
        (d / "examples" / eid / "summary.json").write_text(json.dumps(info))
        pd.concat([pd.DataFrame({"image_role": role, "token": range(8), "support_score": maps(i)})
                   for role in ("matching", "other")]).to_csv(
            d / "examples" / eid / "single_image_tokens.csv", index=False)
    patch = pd.DataFrame([{"example_id": e["example_id"], "image_role": r, "kind": k,
                           "frac": 0.1, "predicted_effect": 0.0, "patch_effect": -0.5}
                          for e in examples for r in ("matching", "other")
                          for k in ("top_group", "random_group")])
    df, metrics = summary.per_example(pd.DataFrame(examples), pd.DataFrame(), patch)
    summary.summarize(df, metrics, n_boot=50).to_csv(d / "summary.csv", index=False)
    pd.DataFrame({"example_id": [e["example_id"] for e in examples], "selected": True}).to_csv(
        d / "selection.csv", index=False)
    return d


def test_comparison(tmp_path, monkeypatch):
    base = np.arange(8.0)
    make_run(tmp_path, "blur", "qwen2_5_vl_7b", lambda i: base)
    make_run(tmp_path, "atp", "qwen2_5_vl_7b", lambda i: -base)  # opposite maps
    make_run(tmp_path, "blur", "internvl3_5_14b", lambda i: base)
    (tmp_path / "unrelated").mkdir()
    runs = compare.find_runs(tmp_path)
    assert set(runs) == {("qwen2_5_vl_7b", "blur"), ("qwen2_5_vl_7b", "atp"),
                         ("internvl3_5_14b", "blur")}
    t = compare.comparison(tmp_path)
    agree = t[t["metric"] == "agreement"]
    assert agree["model"].tolist() == ["qwen2_5_vl_7b"]  # needs both methods
    assert agree["value"].iloc[0] == pytest.approx(-1) and agree["n_examples"].iloc[0] == 12
    right = t[(t["metric"] == "correct") & (t["method"] == "blur")]
    assert len(right) == 2 and right["value"].between(0, 100).all()

    from test_whitebox_math import _text_problems

    problems = []
    monkeypatch.setattr(viz, "_save", lambda fig, p: problems.extend(_text_problems(fig)) or p)
    compare.plot(t, tmp_path / "comparison.png")
    names = ["gemma3_12b", "gemma3_4b", "internvl3_5_14b", "internvl3_5_8b", "qwen2_5_vl_3b",
             "qwen2_5_vl_7b", "qwen3_vl_2b", "qwen3_vl_4b", "qwen3_vl_8b"]
    rows = [{"model": m, "method": k, "metric": p, "value": 0.5 + i / 20, "ci_low": 0.4,
             "ci_high": 1.2} for i, m in enumerate(names) for k in compare.METHODS
            for p in compare.PANELS if p != "agreement"]
    rows += [{"model": m, "method": "both", "metric": "agreement", "value": 0.3, "ci_low": 0.2,
              "ci_high": 0.4} for m in names]
    compare.plot(pd.DataFrame(rows), tmp_path / "all.png")
    assert problems == []


def test_status(tmp_path):
    root = tmp_path / "results/whitebox"
    make_run(root, "blur", "a", lambda i: np.zeros(8))
    d = make_run(root, "atp", "a", lambda i: np.zeros(8))
    bad = next((d / "examples").iterdir())
    (bad / "summary.json").write_text(json.dumps({"status": "error", "error": "Boom: no"}))
    (d / "runs.jsonl").write_text(json.dumps({
        "status": "partial", "localisation_probe": {"passed": False}}) + "\n")
    out = subprocess.run([sys.executable, str(SCRIPTS / "whitebox_status.py"), "compare"],
                         cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    blur, atp = (next(x for x in out.splitlines() if x.startswith(f"compare_{m}_a"))
                 for m in ("blur", "atp"))
    assert "6/6" in blur and "finished" in blur
    assert "5/6" in atp and "has errors" in atp
    assert "Boom: no" in out and "position check failed" in out
