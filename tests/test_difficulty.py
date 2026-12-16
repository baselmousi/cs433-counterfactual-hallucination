"""Tests for benchmark.difficulty (per-photo outcomes, pair summaries, bootstrap, features)."""

import json

import numpy as np
import pandas as pd
import pytest

from benchmark import difficulty as d


def write_run(root, run_id="run", pair_id="p1", tf=None, fc=None, relabel=None):
    """A minimal run in the results-archive layout (runs/<run_id>/plan.jsonl and results.jsonl,
    derived/<run_id>/answers.jsonl): tf_v1 roles -> (parsed, s), fc (photo, order) -> correct.
    relabel: cache_key -> derived answer that replaces the stored one. Returns root."""
    tf = tf or {"AA": ("T", 2.0), "AB": ("T", 1.0), "BB": ("T", 1.0), "BA": ("T", 3.0)}
    fc = fc or {("A", "AB"): True, ("A", "BA"): True, ("B", "AB"): True, ("B", "BA"): False}
    plan, results = [], []
    for role, (parsed, s) in tf.items():
        key = f"tf-{pair_id}-{role}"
        plan.append({"cache_key": key, "condition": "tf", "prompt_id": "tf_v1",
                     "pair_id": pair_id, "role": role, "order": None, "gold": "T"})
        results.append({"cache_key": key, "error": None, "parsed": parsed,
                        "logprob_true": s, "logprob_false": 0.0})
    for (photo, order), ok in fc.items():
        key = f"fc-{pair_id}-{photo}-{order}"
        gold = "A" if order[0] == photo else "B"
        plan.append({"cache_key": key, "condition": "fc", "prompt_id": "fc_v1",
                     "pair_id": pair_id, "role": photo, "order": order, "gold": gold})
        results.append({"cache_key": key, "error": None,
                        "parsed": gold if ok else ("B" if gold == "A" else "A"),
                        "logprob_true": None, "logprob_false": None})
    answers = [{"cache_key": r["cache_key"], "error": r["error"],
                "parsed": (relabel or {}).get(r["cache_key"], r["parsed"])} for r in results]
    run_dir, ans_dir = root / "runs" / run_id, root / "derived" / run_id
    run_dir.mkdir(parents=True)
    ans_dir.mkdir(parents=True)
    for path, rows in ((run_dir / "plan.jsonl", plan), (run_dir / "results.jsonl", results),
                       (ans_dir / "answers.jsonl", answers)):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def set_error(root, run_id="run", line=0):
    """Mark one derived answer as an error (no valid result for that item)."""
    path = root / "derived" / run_id / "answers.jsonl"
    lines = path.read_text().splitlines()
    rec = json.loads(lines[line])
    rec["error"] = "OOM"
    lines[line] = json.dumps(rec)
    path.write_text("\n".join(lines) + "\n")


def test_photo_outcomes(tmp_path):
    out = d.photo_outcomes(d.load_items(write_run(tmp_path), "run")).set_index("photo")
    # photo A: own T (s=2), counterfactual T (s=1), forced choice right -> sees it, says True
    assert out.loc["A", ["fc_err", "rank_fail", "wrong_acc", "wrong_blind", "wrong_seen",
                         "tf_photo"]].tolist() == [0, 0, 1, 0, 1, 0]
    # photo B: own T (s=1), counterfactual T (s=3), forced choice wrong in one order
    assert out.loc["B", ["fc_err", "rank_fail", "wrong_acc", "wrong_blind", "wrong_seen",
                         "tf_photo"]].tolist() == [1, 1, 1, 1, 0, 0]


def test_derived_answers_replace_the_stored_ones(tmp_path):
    # stored "A" (right) on photo A, order AB; the derived file says X (a refused answer)
    root = write_run(tmp_path, relabel={"fc-p1-A-AB": "X"})
    items = d.load_items(root, "run")
    assert items.set_index("cache_key").loc["fc-p1-A-AB", "parsed"] == "X"
    out = d.photo_outcomes(items).set_index("photo")
    # photo A is no longer identified: its wrong acceptance moves from "seen" to "not seen"
    assert out.loc["A", ["fc_err", "wrong_blind", "wrong_seen"]].tolist() == [1, 1, 0]


def test_errored_results_are_ignored_and_incomplete_runs_fail(tmp_path):
    root = write_run(tmp_path)
    set_error(root)
    with pytest.raises(KeyError):
        d.photo_outcomes(d.load_items(root, "run"))


def test_per_pair_and_mean_over_runs(tmp_path):
    write_run(tmp_path, "r1")
    write_run(tmp_path, "r2", tf={"AA": ("T", 2.0), "AB": ("F", -1.0),
                                  "BB": ("T", 2.0), "BA": ("F", -1.0)},
              fc={("A", "AB"): True, ("A", "BA"): True, ("B", "AB"): True, ("B", "BA"): True})
    photos = d.load_runs(tmp_path, ["r1", "r2"])
    pairs = d.per_pair(photos).set_index("run")
    cols = ["fc_err", "wrong_acc", "rank_fail", "tf_pair"]
    assert pairs.loc["r1", cols].tolist() == [.5, 1, 1, 0]
    assert pairs.loc["r2", cols].tolist() == [0, 0, 0, 1]
    avg = d.mean_over_runs(pairs, ["pair_id"], ["fc_err", "tf_pair"])
    assert avg[["fc_err", "tf_pair"]].iloc[0].tolist() == [.25, .5]


def test_cluster_bootstrap_resamples_pairs():
    df = pd.DataFrame({"pair_id": ["a", "a", "b", "c"], "g": [1, 1, 1, 2],
                       "x": [1.0, 0.0, 1.0, 0.5]})
    out = d.cluster_bootstrap(df, "g", ["x"], n=200, seed=0).set_index("g")
    assert out.loc[1, "value"] == pytest.approx(2 / 3)
    assert (out.loc[1, "n_units"], out.loc[1, "n_clusters"]) == (3, 2)
    assert out.loc[1, "ci_low"] <= out.loc[1, "value"] <= out.loc[1, "ci_high"]
    assert out.loc[2, ["value", "ci_low", "ci_high"]].tolist() == [0.5, 0.5, 0.5]


def test_load_items_keeps_scores_and_drops_errors(tmp_path):
    root = write_run(tmp_path)
    items = d.load_items(root, "run")
    assert len(items) == 8
    aa = items[(items["condition"] == "tf") & (items["role"] == "AA")].iloc[0]
    assert (aa["parsed"], aa["s"]) == ("T", 2.0)
    assert items[items["condition"] == "fc"]["s"].isna().all()
    set_error(root, line=1)
    assert len(d.load_items(root, "run")) == 7


def test_cutoff_accuracy():
    min_own, max_other = np.array([2.0, 1.0, 0.5]), np.array([-1.0, 1.5, 0.0])
    # pair 2 can never be right (an own statement scores below a counterfactual one);
    # t = 0 fits pairs 1 and 3, t = 1 only pair 1, t = 2 none (True needs s > t)
    assert d.cutoff_accuracy(min_own, max_other, [0.0, 1.0, 2.0]).tolist() == [
        pytest.approx(2 / 3), pytest.approx(1 / 3), 0.0]


def test_cv_cutoff_cannot_beat_a_cutoff_per_pair():
    # each pair is separable with its own cut-off, but no single cut-off fits both
    min_own, max_other = np.array([5.0, -1.0]), np.array([4.0, -2.0])
    assert (min_own > max_other).mean() == 1.0
    assert d.cutoff_accuracy(min_own, max_other, [4.5, -1.5]).tolist() == [0.5, 0.5]
    assert d.cv_cutoff_correct(min_own, max_other, folds=2).tolist() == [0.0, 0.0]
    # one cut-off that fits every pair is found on the training folds
    sep_own, sep_other = np.linspace(1, 3, 40), np.linspace(-3, -1, 40)
    assert d.cv_cutoff_correct(sep_own, sep_other, folds=5).mean() == 1.0


def test_spearman():
    assert d.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert d.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert d.spearman([1, 2, 3, 4], [1, 100, 2, 3]) == pytest.approx(d.spearman(
        [1, 2, 3, 4], [1, 4, 2, 3]))  # only the ranks count
    assert np.isnan(d.spearman([1, 1, 1], [1, 2, 3]))


def test_correlation_test_detects_a_link_and_keeps_pairs_together():
    rng = np.random.default_rng(1)
    n = 200
    x = rng.normal(size=n)
    linked = pd.DataFrame({"pair_id": np.arange(n).repeat(2), "x": x.repeat(2),
                           "y": (x + rng.normal(scale=.5, size=n)).repeat(2)})
    out = d.correlation_test(linked, "x", "y", n_boot=200, n_perm=500)
    assert out["n_rows"] == 2 * n and out["n_clusters"] == n
    assert out["rho"] > 0.7 and out["ci_low"] > 0.6 and out["p"] < 0.01
    noise = linked.assign(y=rng.normal(size=2 * n))
    assert d.correlation_test(noise, "x", "y", n_boot=200, n_perm=500)["p"] > 0.01
    # clusters of different sizes: the permutation only swaps clusters of the same size
    mixed = pd.DataFrame({"pair_id": ["a", "a", "b", "c", "c", "d"],
                          "x": [1, 2, 3, 4, 5, 6], "y": [1, 2, 3, 4, 5, 6]})
    res = d.correlation_test(mixed, "x", "y", n_boot=50, n_perm=200)
    assert res["rho"] == pytest.approx(1.0) and 0 < res["p"] <= 1


def test_cue_features_and_text_rule():
    pair = {"pair_id": "p", "rationale_A": ["Arabic script shop sign", "flat roof"],
            "rationale_boxes_A": [[0, 0, 100, 100], [0, 0, 500, 1000]],
            "rationale_valid_A": True, "rationale_B": [], "rationale_boxes_B": [],
            "rationale_valid_B": False}
    a, b = d.cue_features(pair, "A"), d.cue_features(pair, "B")
    assert (a["n_cues"], a["min_box"], a["text_cue"], a["rationale_valid"]) == (2, .01, True, True)
    assert (b["n_cues"], b["text_cue"], b["rationale_valid"]) == (0, False, False)
    assert np.isnan(b["min_box"])
    assert not d.TEXT_CUE.search("flat rectangular wooden platform")
    assert d.TEXT_CUE.search("SJ winged logo on nose")
