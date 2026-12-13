"""The cross-model comparison and the status report, on made-up runs."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from interpretability import compare, evidence, story, viz  # noqa: E402
from interpretability.adapters import VisualAdapter  # noqa: E402

SCRIPTS = Path(__file__).parents[1] / "scripts"


def make_run(root, method, model, maps, n=6, name="compare"):
    """A run directory; maps(example number, role): support values of the 8 regions (2 x 4)."""
    d = root / f"{name}_{method}_{model}"
    for i in range(n):
        side = "AB"[i % 2]
        eid = f"p-{i // 2}__desc{side}__tf_v1"
        e = d / "examples" / eid
        e.mkdir(parents=True)
        # pair 0: right on both images; pair 1: fooled; pair 2: rejects both
        m, o = [(2.0, -1.0), (3.0, 1.0), (-1.0, -2.0)][i // 2]
        info = {"example_id": eid, "pair_id": f"p-{i // 2}", "direction": side, "status": "ok",
                "set": "batch1", "m_text_only": 0.5, "si_matching_m_image": m,
                "si_other_m_image": o, "si_matching_m_grey": -1.0, "flags": "",
                "si_matching_pad_area_frac": 0.5, "si_matching_pad_score_frac": 0.25}
        (e / "summary.json").write_text(json.dumps(info))
        other = "B" if side == "A" else "A"
        pd.concat([pd.DataFrame({"example_id": eid, "image_role": role, "token": range(8),
                                 "row": np.arange(8) // 4, "col": np.arange(8) % 4,
                                 "image": f"p-{i // 2}_{s}.jpg", "support_score": maps(i, role)})
                   for role, s in (("matching", side), ("other", other))]).to_csv(
            e / "single_image_tokens.csv", index=False)
        pd.DataFrame([{"example_id": eid, "image_role": r, "kind": "random_group", "frac": 0.1,
                       "predicted_effect": x, "patch_effect": 2 * x + 5 * i}
                      for r in ("matching", "other") for x in (0.0, 1.0)]).to_csv(
            e / "single_image_patching.csv", index=False)
        if method == "atp":  # contrastive: top 10% recovers 60%, random 10% 10% and 30%
            pd.DataFrame([{"example_id": eid, "kind": k, "frac": 0.1, "recovery": r}
                          for k, r in (("top_group", 0.6), ("random_group", 0.1),
                                       ("random_group", 0.3), ("all", 1.0))]
                         + [{"example_id": eid, "kind": "top_group", "frac": 0.2,
                             "recovery": 0.9}]).to_csv(e / "patching.csv", index=False)
    ids = [x.name for x in (d / "examples").iterdir()]
    pd.DataFrame({"example_id": ids, "selected": True}).to_csv(d / "selection.csv", index=False)
    return d


def pilot_pairs():
    """Boxes: the left half of every image of pairs 0 and 1, the right half for pair 2."""
    return {f"p-{k}": {"pair_id": f"p-{k}"} | {
        f"{key}_{s}": v for s in "AB" for key, v in (
            ("image_source", "pilot_original"), ("image", "x.jpg"),
            ("rationale_boxes", [[0, 0, 500, 1000] if k < 2 else [500, 0, 1000, 1000]]))}
        for k in range(3)}


def left_map(i, role):
    """All the evidence on the left; reversed on the other image unless the model is fooled."""
    x = np.array([4.0, 3, 0, 0, 4.5, 3.5, -1, -2])
    return x if role == "matching" or i // 2 == 1 else -x


def test_run_metrics(tmp_path):
    d = make_run(tmp_path, "blur", "m", left_map)
    t = evidence.run_metrics(d, pilot_pairs(), tmp_path).set_index("metric")
    v = t["value"]
    assert v["correct"] == v["false_accept"] == v["false_reject"] == pytest.approx(100 / 3)
    assert v["inverted"] == 0 and v["true_no_image"] == 100 and v["true_grey"] == 0
    assert v["padding"] == pytest.approx(0.5)
    # the fooled pair's images have the same map under both statements, the right pair's do not
    assert v["similarity_both"] == pytest.approx(1)
    assert v["similarity_own_only"] == pytest.approx(-1)
    assert v["similarity_difference"] == pytest.approx(2)
    # all positive evidence on the left, boxes on the left for 4 images of 6
    assert v["human_own"] == pytest.approx((4 * 50 - 2 * 50) / 6)
    assert v["human_control"] == pytest.approx((4 * 0 + 2 * 50) / 6)
    assert v["prediction"] == pytest.approx(1)  # 2x + a constant per example
    assert "contrastive_top" not in v  # blurring has no contrastive mode
    c = evidence.run_metrics(make_run(tmp_path, "atp", "m", left_map), pilot_pairs(),
                             tmp_path).set_index("metric")["value"]
    assert c["contrastive_top"] == pytest.approx(60)
    assert c["contrastive_random"] == pytest.approx(20)
    assert c["contrastive_top_beats_random"] == 100
    # the same from the run's tables alone (a run copied without its example folders)
    evidence.load_examples(d).to_csv(tmp_path / "e.csv", index=False)
    tables = {n: evidence._load(d, n) for n in ("single_image_tokens.csv",
                                                "single_image_patching.csv")}
    shutil.rmtree(d / "examples")
    (tmp_path / "e.csv").rename(d / "examples.csv")
    for n, x in tables.items():
        x.to_csv(d / n, index=False)
    again = evidence.run_metrics(d, pilot_pairs(), tmp_path).set_index("metric")
    pd.testing.assert_frame_equal(again, t)


def test_boxes_follow_the_frame(tmp_path):
    """A Batch 1 picture between grey bars: its boxes move with it. No clear frame: no boxes."""
    img = np.full((1200, 1600, 3), 236, np.uint8)
    img[:, 400:1200] = np.random.default_rng(0).integers(0, 200, (1200, 800, 3))
    Image.fromarray(img).save(tmp_path / "a.png")
    Image.fromarray(np.full((1200, 1600, 3), 236, np.uint8)).save(tmp_path / "blank.png")
    pair = {"image_source_A": "labelstudio", "rationale_boxes_A": [[0, 0, 500, 1000]],
            "image_A": "a.png"}
    assert evidence.boxes(pair, "A", tmp_path)[0] == pytest.approx([250, 0, 500, 1000], abs=2)
    assert evidence.boxes(pair | {"image_A": "blank.png"}, "A", tmp_path) is None
    assert evidence.boxes(pair | {"rationale_boxes_A": []}, "A", tmp_path) is None
    pilot = pair | {"image_source_A": "pilot_original"}
    assert evidence.boxes(pilot, "A", tmp_path) == [[0, 0, 500, 1000]]


def test_comparison(tmp_path, monkeypatch):
    for method, model in (("blur", "qwen2_5_vl_7b"), ("atp", "qwen2_5_vl_7b"),
                          ("blur", "internvl3_5_14b")):
        make_run(tmp_path, method, model, left_map)
    make_run(tmp_path, "blur", "qwen3_vl_2b", left_map, name="full")
    (tmp_path / "unrelated").mkdir()
    assert set(compare.find_runs(tmp_path)) == {
        ("qwen2_5_vl_7b", "blur"), ("qwen2_5_vl_7b", "atp"), ("internvl3_5_14b", "blur")}
    assert set(compare.find_runs(tmp_path, "full")) == {("qwen3_vl_2b", "blur")}
    t = compare.comparison(tmp_path, "compare", list(pilot_pairs().values()), tmp_path)
    assert t.groupby(["model", "method"]).ngroups == 3

    from test_whitebox_math import _text_problems

    problems = {}

    def check(fig, p):
        problems[p.name] = _text_problems(fig)
        viz.plt.close(fig)
        return p

    monkeypatch.setattr(viz, "_save", check)
    compare.plot_all(t, tmp_path / "out", [], tmp_path)
    names = ["gemma3_12b", "gemma3_4b", "internvl3_5_14b", "internvl3_5_8b", "qwen2_5_vl_3b",
             "qwen2_5_vl_7b", "qwen3_vl_2b", "qwen3_vl_4b", "qwen3_vl_8b"]
    one = t[(t["model"] == "qwen2_5_vl_7b") & (t["method"] == "blur")]
    both = pd.concat([t[(t["model"] == "qwen2_5_vl_7b") & (t["method"] == k)].assign(model=m)
                      for m in names for k in compare.METHODS])
    compare.plot_all(both, tmp_path / "out", [], tmp_path)
    for s in "AB":
        Image.new("RGB", (160, 120)).save(tmp_path / f"{s}.jpg")
    story.plot_test({f"{k}_{s}": v for s in "AB" for k, v in (
        ("image", f"{s}.jpg"), ("statement", "This image shows Ottoman nalın bath clogs."))},
        tmp_path, tmp_path / "test.png")
    story.plot_run(one, "full_blur_qwen2_5_vl_7b", 6, tmp_path / "results.png")
    story.plot_run(one[one["metric"] == "correct"], "x", 6, tmp_path / "empty.png")
    assert len(problems) == 9 and {k: v for k, v in problems.items() if v} == {}


@pytest.mark.parametrize("rows,cols,boxes", [(6, 10, True), (8, 8, False), (10, 6, True)])
def test_example_figure(tmp_path, monkeypatch, rows, cols, boxes):
    from test_whitebox_math import _text_problems

    problems = []
    monkeypatch.setattr(viz, "_save", lambda fig, p: problems.extend(_text_problems(fig)) or p)
    for s in "AB":
        Image.new("RGB", (160, 12 * rows), (90, 90, 90)).save(tmp_path / f"{s}.jpg")
    pair = {"image_A": "A.jpg", "image_B": "B.jpg"}
    grid = VisualAdapter("toy", "c", rows, cols, "")
    maps = {role: {"values": np.linspace(-1, 2, rows * cols), "adapter": grid, "side": s, "m": m,
                   "boxes": [[0, 0, 500, 500]] if boxes else None}
            for role, s, m in (("matching", "A", 9.0), ("other", "B", 0.4))}
    story.plot_example(tmp_path / "e.png", tmp_path, {
        "statement": "This image shows a pair of Ottoman nalın bath clogs."}, pair, maps,
        "qwen3_vl_8b")
    assert problems == []
    assert story.verdict(9.0, True)[0].endswith("(over 99% sure): right")
    assert story.verdict(-0.4, True)[0] == "The model says “False” (60% sure): WRONG"


def test_status(tmp_path):
    root = tmp_path / "results/whitebox"
    make_run(root, "blur", "a", lambda i, role: np.zeros(8))
    d = make_run(root, "atp", "a", lambda i, role: np.zeros(8))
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
