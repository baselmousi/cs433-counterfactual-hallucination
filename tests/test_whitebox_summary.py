"""The dataset-level summary: known-answer metrics, and figures at full-dataset scale."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from interpretability import summary, viz  # noqa: E402
from interpretability.patching import plan_interventions  # noqa: E402


def fake_run(n_pairs, seed=0, top=0.8, random=0.1, n_tokens=256):
    """(examples, patching, single-image patching) of a run where patching the top tokens
    recovers about `top` of the gap and random tokens about `random`. The first tenth of the
    pairs is not aligned (single-image mode only), as pilot pairs on Qwen."""
    rng = np.random.default_rng(seed)
    ex, patch, si = [], [], []
    for i in range(n_pairs):
        aligned = i >= n_pairs // 10
        for d in "AB":
            eid = f"p-{i}__desc{d}__tf_v1"
            mc, mx, mg = rng.normal(2, 2), rng.normal(-1, 2), rng.normal(0, 1)
            row = {"example_id": eid, "pair_id": f"p-{i}", "direction": d, "status": "ok",
                   "set": "batch1" if aligned else "pilot", "category": "unknown",
                   "m_text_only": rng.normal(0.5, 1), "seconds": 20.0 + rng.normal(),
                   "n50_frac": 0.1 if aligned else np.nan}
            for role, m in (("matching", mc), ("other", mx)):
                row |= {f"si_{role}_m_image": m, f"si_{role}_m_grey": mg,
                        f"si_{role}_image_effect": m - mg, f"si_{role}_n50_frac": 0.2,
                        f"si_{role}_evidence_in_own_boxes_frac": 0.4 if not aligned else np.nan,
                        f"si_{role}_own_box_area_frac": 0.3 if not aligned else np.nan}
            if aligned:
                row |= {"m_clean": mc, "m_corr": mx, "delta_m": mc - mx, "patch_seconds": 8.5}

            def rows(m0, m1):
                out = []
                scores = rng.normal(size=n_tokens)
                for iv in plan_interventions(scores, m1 - m0, {"group_fracs": [0.02, 0.05, 0.1]},
                                             eid):
                    share = {"top_group": top, "random_group": random, "all": 1.0}.get(
                        iv["kind"], 0.05) + (0 if iv["kind"] == "all" else rng.normal(0, 0.1))
                    eff = share * (m1 - m0)
                    out.append(iv | {"example_id": eid, "n_tokens": len(iv["tokens"]),
                                     "predicted_effect": eff + rng.normal(0, 0.2),
                                     "m_patched": m0 + eff, "patch_effect": eff,
                                     "recovery": share if abs(m1 - m0) >= 1 else np.nan})
                return out

            ex.append(row)
            if aligned:
                patch += rows(mx, mc)
            for role, m in (("matching", mc), ("other", mx)):
                si += [r | {"image_role": role, "evidence_removed_frac": r["recovery"]}
                       for r in rows(m, mg)]
    return pd.DataFrame(ex), pd.DataFrame(patch), pd.DataFrame(si)


def test_margin_category():
    assert summary.margin_category(1, -1) == "correct"
    assert summary.margin_category(1, 1) == "false_accept"
    assert summary.margin_category(-1, -1) == "false_reject"
    assert summary.margin_category(-1, 1) == "inverted"
    assert summary.margin_category(np.nan, 1) == "unparsed"


def test_estimate_resamples_pairs():
    v = pd.Series([0.0, 0.0, 100.0, 100.0, np.nan])
    e = summary.estimate(v, pd.Series(["a", "a", "b", "b", "c"]), "mean")
    assert e["value"] == 50 and e["n_examples"] == 4 and e["n_pairs"] == 2
    assert (e["ci_low"], e["ci_high"]) == (0, 100)  # only 2 independent pairs: no precision
    empty = summary.estimate(pd.Series([np.nan]), pd.Series(["a"]), "median")
    assert np.isnan(empty["value"]) and empty["n_examples"] == 0


def test_interval_covers_the_truth():
    """95% intervals over simulated datasets contain the true mean about 95% of the time."""
    rng, hits = np.random.default_rng(0), 0
    pairs = pd.Series(np.repeat(np.arange(60), 2))
    for _ in range(200):
        shared = np.repeat(rng.normal(size=60), 2)  # the two statements of a pair correlate
        e = summary.estimate(pd.Series(shared + rng.normal(0, 0.3, 120)), pairs, "mean", 300)
        hits += e["ci_low"] <= 0 <= e["ci_high"]
    assert 0.89 <= hits / 200 <= 0.99


def test_summary_recovers_known_values():
    ex, patch, si = fake_run(60)
    df, metrics = summary.per_example(ex, patch, si)
    table = summary.summarize(df, metrics, n_boot=200)
    by = table[table["group"] == "all"].set_index("metric")
    assert len(df) == 120
    cats = ["correct", "false_accept", "false_reject", "inverted"]
    assert by.loc[cats, "value"].sum() == pytest.approx(100)
    want = 100 * ((ex.si_matching_m_image > 0) & (ex.si_other_m_image < 0)).mean()
    assert by.loc["correct", "value"] == pytest.approx(want)
    for k in ("0.02", "0.05", "0.1"):
        assert by.loc[f"contrastive_{k}_top", "value"] == pytest.approx(80, abs=5)
        assert by.loc[f"contrastive_{k}_random", "value"] == pytest.approx(10, abs=5)
        assert by.loc[f"contrastive_{k}_top_beats_random", "value"] > 95
    # unaligned pairs have no contrastive result but still count for behaviour
    assert by.loc["contrastive_n50", "n_pairs"] == 54 and by.loc["correct", "n_pairs"] == 60
    assert by.loc["matching_box_excess", "value"] == pytest.approx(10)
    assert (by["ci_low"].dropna() <= by["value"].dropna() + 1e-9).all()
    assert {"all", "set:batch1", "set:pilot", "category:correct"} <= set(table["group"])
    assert any("both answers right" in line for line in summary.headline(table))


def test_timing():
    ex, patch, _ = fake_run(10)
    t = summary.timing(ex, 34, 12.0)
    assert t["seconds_per_example_mean"] == pytest.approx(20, abs=1)
    assert t["total_hours"] == pytest.approx(20 * 20 / 3600, rel=0.05)
    assert t["seconds_per_forward_pass"] == pytest.approx(0.25)


def test_random_curve_is_not_the_win_rate():
    import matplotlib.pyplot as plt

    ex, patch, si = fake_run(30)
    table = summary.summarize(*summary.per_example(ex, patch, si), n_boot=50)
    fig, ax = plt.subplots()
    viz._summary_curve(ax, table[table["group"] == "all"], "contrastive", "k", "")
    top, rnd = ax.get_lines()[:2]
    assert len(top.get_xdata()) == len(rnd.get_xdata()) == 4
    assert max(rnd.get_ydata()) < 30 < min(top.get_ydata()[1:])
    plt.close(fig)


@pytest.mark.parametrize("n_pairs", [1, 421])
def test_figures_at_full_scale(n_pairs, tmp_path, monkeypatch):
    """One pair, and the whole dataset (842 examples): nothing overlaps or is cut off, and the
    figures keep a normal size."""
    from test_whitebox_math import _text_problems

    problems, sizes = {}, {}

    def check(fig, path):
        problems[path.name], sizes[path.name] = _text_problems(fig), fig.get_size_inches()
        viz.plt.close(fig)
        return path

    monkeypatch.setattr(viz, "_save", check)
    ex, patch, si = fake_run(n_pairs)
    df, metrics = summary.per_example(ex, patch, si)
    table = summary.summarize(df, metrics, n_boot=50)
    viz.plot_summary(tmp_path, df, table, "all_pairs_qwen2_5_vl_7b")
    viz.plot_aggregate(tmp_path, ex.merge(df[["example_id", "category"]].rename(
        columns={"category": "c"}), on="example_id").assign(category=lambda d: d["c"]), patch, si)
    assert "summary.png" in problems and len(problems) >= 5
    assert {k: v for k, v in problems.items() if v} == {}
    assert max(s.max() for s in sizes.values()) <= 24
