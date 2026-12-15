"""Tests for benchmark.metrics (written before the implementation)."""

import itertools

import pandas as pd
import pytest

from benchmark import metrics as m

ROLES = ("AA", "AB", "BB", "BA")


def results_df(pats: list[str]) -> pd.DataFrame:
    """Long results frame (pair_id, role, parsed) from a list of 4-letter patterns."""
    rows = [
        {"pair_id": f"p{i}", "role": role, "parsed": ans}
        for i, p in enumerate(pats)
        for role, ans in zip(ROLES, p, strict=True)
    ]
    return pd.DataFrame(rows)


def expand(*groups: tuple[str, int]) -> list[str]:
    return [p for p, k in groups for _ in range(k)]


DOC_EXAMPLE = expand(("TFTF", 105), ("TTTF", 45), ("FFFF", 50))  # 200 pairs, 150 covered



def test_patterns_role_order_and_index():
    df = results_df(["TFTT", "FFTF"]).sample(frac=1, random_state=0)  # shuffled rows
    pats = m.patterns(df)
    assert pats.to_dict() == {"p0": "TFTT", "p1": "FFTF"}


def test_patterns_missing_role_raises():
    df = results_df(["TFTF", "TFTF"])
    df = df[~((df.pair_id == "p1") & (df.role == "BA"))]
    with pytest.raises(ValueError, match="p1"):
        m.patterns(df)


def test_patterns_duplicate_row_raises():
    df = results_df(["TFTF"])
    df = pd.concat([df, df.iloc[[0]]])
    with pytest.raises(ValueError, match="duplicate"):
        m.patterns(df)


@pytest.mark.parametrize("bad", ["Y", "t", "", None])
def test_patterns_invalid_answer_raises(bad):
    df = results_df(["TFTF"])
    df.loc[0, "parsed"] = bad
    with pytest.raises(ValueError):
        m.patterns(df)


def test_patterns_unknown_role_raises():
    df = results_df(["TFTF"])
    df.loc[0, "role"] = "XA"
    with pytest.raises(ValueError, match="role"):
        m.patterns(df)

def test_doc_example():
    r = m.pair_metrics(m.patterns(results_df(DOC_EXAMPLE)))
    assert r["n"] == 200
    assert r["coverage"] == pytest.approx(0.75)
    assert r["cfhr"] == pytest.approx(0.30)
    assert r["accuracy"] == pytest.approx(105 / 200)


def test_always_true_model():
    r = m.pair_metrics(["TTTT"] * 10)
    assert r["coverage"] == 1
    assert r["cfhr"] == 1
    assert r["accuracy"] == 0
    assert r["accept_true_rate"] == 1
    assert r["accept_swapped_rate"] == 1


def test_always_false_model():
    r = m.pair_metrics(["FFFF"] * 10)
    assert r["coverage"] == 0
    assert r["cfhr"] is None
    assert r["accuracy"] == 0
    assert r["accept_true_rate"] == 0
    assert r["accept_swapped_rate"] == 0


def test_gold_model():
    r = m.pair_metrics(["TFTF"] * 10)
    assert r["coverage"] == 1
    assert r["cfhr"] == 0
    assert r["accuracy"] == 1
    assert r["accept_true_rate"] == 1
    assert r["accept_swapped_rate"] == 0
    assert r["u_rate"] == 0
    assert r["x_rate"] == 0


def test_u_and_x_count_as_not_accepted():

    r = m.pair_metrics(["UFTF", "TFXF", "TUTF", "TFTX"])
    assert r["coverage"] == 0.5
    assert r["cfhr"] == 0
    assert r["accuracy"] == 0
    assert r["accept_true_rate"] == 6 / 8
    assert r["accept_swapped_rate"] == 0
    assert r["u_rate"] == 2 / 16
    assert r["x_rate"] == 2 / 16


def test_pair_metrics_accepts_series():
    pats = pd.Series(["TFTF", "TTTF"], index=["a", "b"])
    assert m.pair_metrics(pats)["cfhr"] == 0.5


def test_pair_metrics_empty_raises():
    with pytest.raises(ValueError):
        m.pair_metrics([])


@pytest.mark.parametrize("bad", ["TFT", "TFTFT", "TFTY"])
def test_pair_metrics_invalid_pattern_raises(bad):
    with pytest.raises(ValueError):
        m.pair_metrics(["TFTF", bad])


def test_pattern_distribution_has_all_tf_patterns():
    dist = m.pattern_distribution(DOC_EXAMPLE)
    tf = {"".join(t) for t in itertools.product("TF", repeat=4)}
    assert tf <= set(dist.index)
    assert len(dist) == 16
    assert dist.sum() == 200
    assert dist["TFTF"] == 105
    assert dist["TTTF"] == 45
    assert dist["FFFF"] == 50
    assert dist["TTTT"] == 0
    assert list(dist.iloc[:3].index) == ["TFTF", "FFFF", "TTTF"]  # sorted by count


def test_pattern_distribution_includes_u_and_x_patterns():
    dist = m.pattern_distribution(["TFTF", "TUTF", "XFTF"])
    assert len(dist) == 18
    assert dist["TUTF"] == 1
    assert dist["XFTF"] == 1
    assert dist.sum() == 3


def logprob_df(scores: dict[str, dict[str, float]]) -> pd.DataFrame:
    """scores: pair_id -> role -> s; split as logprob_true = s, logprob_false = 0."""
    rows = [
        {"pair_id": pid, "role": role, "parsed": "T", "logprob_true": s, "logprob_false": 0.0}
        for pid, by_role in scores.items()
        for role, s in by_role.items()
    ]
    return pd.DataFrame(rows)


def test_score_discrimination_hand_example():
    df = logprob_df({
        "p0": {"AA": 1.9, "AB": -1.9, "BB": 1.0, "BA": 0.5},   # discriminated
        "p1": {"AA": 0.2, "AB": 0.5, "BB": 1.0, "BA": -1.0},   # AA <= AB
        "p2": {"AA": 1.0, "AB": 1.0, "BB": 1.0, "BA": -1.0},   # tie is not discriminated
        "p3": {"AA": 3.0, "AB": 2.0, "BB": 2.5, "BA": 1.5},    # discriminated (all accepted)
    })
    d = m.pair_discriminated(df)
    assert d.to_dict() == {"p0": True, "p1": False, "p2": False, "p3": True}
    assert m.score_discrimination(df) == 0.5


def test_score_uses_difference_of_logprobs():
    df = logprob_df({"p0": {"AA": 0.0, "AB": 0.0, "BB": 0.0, "BA": 0.0}})
    # AA: s = -0.1 - (-2.0) = 1.9 ; AB: s = -2.0 - (-0.1) = -1.9 ; BB: 0.5 ; BA: -0.5
    df["logprob_true"] = [-0.1, -2.0, -0.5, -1.0]
    df["logprob_false"] = [-2.0, -0.1, -1.0, -0.5]
    assert m.score_discrimination(df) == 1.0


def test_score_discrimination_without_logprobs_is_none():
    df = results_df(["TFTF"])
    assert m.score_discrimination(df) is None
    assert m.pair_discriminated(df) is None
    df["logprob_true"] = None
    df["logprob_false"] = None
    assert m.score_discrimination(df) is None


def test_score_discrimination_partial_logprobs_raises():
    df = logprob_df({"p0": {"AA": 1.0, "AB": 0.0, "BB": 1.0, "BA": 0.0}})
    df.loc[1, "logprob_false"] = None
    with pytest.raises(ValueError, match="log-prob"):
        m.score_discrimination(df)


def test_score_discrimination_missing_role_raises():
    df = logprob_df({"p0": {"AA": 1.0, "AB": 0.0, "BB": 1.0}})
    with pytest.raises(ValueError, match="p0"):
        m.score_discrimination(df)


def coverage(p):
    return m.pair_metrics(p)["coverage"]


def cfhr(p):
    return m.pair_metrics(p)["cfhr"]


def test_bootstrap_is_deterministic_for_a_seed():
    pats = m.patterns(results_df(DOC_EXAMPLE))
    a = m.bootstrap_ci(cfhr, pats, n=200, seed=0)
    b = m.bootstrap_ci(cfhr, pats, n=200, seed=0)
    c = m.bootstrap_ci(cfhr, pats, n=200, seed=1)
    assert a == b
    assert a != c


def test_bootstrap_constant_model_gives_point_interval():
    assert m.bootstrap_ci(lambda p: m.pair_metrics(p)["accuracy"], ["TFTF"] * 30) == (1.0, 1.0)


def test_bootstrap_interval_contains_point_estimate():
    pats = m.patterns(results_df(DOC_EXAMPLE))
    for fn, point in [(coverage, 0.75), (cfhr, 0.30)]:
        lo, hi = m.bootstrap_ci(fn, pats)
        assert lo < point < hi
        assert 0 <= lo and hi <= 1


def test_bootstrap_resamples_pairs():
    pats = m.patterns(results_df(DOC_EXAMPLE))
    seen = []

    def fn(p):
        seen.append(p)
        return 0.0

    m.bootstrap_ci(fn, pats, n=50)
    assert len(seen) == 50
    assert all(len(p) == 200 for p in seen)  # one entry per pair, not per item
    assert all(set(p) <= set(pats) for p in seen)
    assert any(p.index.duplicated().any() for p in seen)  # drawn with replacement


def test_bootstrap_on_per_pair_booleans():
    d = pd.Series([True] * 30 + [False] * 10, index=[f"p{i}" for i in range(40)])
    lo, hi = m.bootstrap_ci(lambda s: s.mean(), d)
    assert lo < 0.75 < hi


def test_bootstrap_drops_none_resamples_with_warning():
    pats = ["TFTF"] + ["FFFF"] * 4  # resamples without the covered pair give CFHR None
    with pytest.warns(UserWarning, match="dropped"):
        lo, hi = m.bootstrap_ci(cfhr, pats, n=200)
    assert (lo, hi) == (0.0, 0.0)


def test_bootstrap_all_none_returns_none():
    with pytest.warns(UserWarning, match="dropped"):
        assert m.bootstrap_ci(cfhr, ["FFFF"] * 5, n=50) == (None, None)


def test_bootstrap_empty_raises():
    with pytest.raises(ValueError):
        m.bootstrap_ci(coverage, [])


# --- control conditions (blank, text_only) --------------------------------------------------


def control_df(answers: dict[str, tuple[str, str]], roles=("XA", "XB")) -> pd.DataFrame:
    rows = [{"pair_id": pid, "role": r, "parsed": a}
            for pid, ans in answers.items() for r, a in zip(roles, ans, strict=True)]
    return pd.DataFrame(rows)


def test_control_metrics():
    df = control_df({"p0": ("T", "F"), "p1": ("F", "F"), "p2": ("T", "T"), "p3": ("U", "X")})
    r = m.control_metrics(m.control_pairs(df))
    assert r["n"] == 4
    assert r["accept_rate"] == 3 / 8
    assert r["reject_rate"] == 3 / 8
    assert r["u_rate"] == 1 / 8
    assert r["x_rate"] == 1 / 8
    assert r["accept_rate"] + r["reject_rate"] + r["u_rate"] + r["x_rate"] == 1


def test_control_reject_rate_counts_only_f():
    df = control_df({"p0": ("F", "F"), "p1": ("U", "U"), "p2": ("F", "X")}, roles=("NA", "NB"))
    pairs = m.control_pairs(df)
    assert pairs.loc["p0", "n_F"] == 2 and pairs.loc["p1", "n_F"] == 0
    r = m.control_metrics(pairs)
    assert r["reject_rate"] == 3 / 6
    assert r["u_rate"] == 2 / 6
    assert r["accept_rate"] == 0


def test_control_text_only_roles():
    df = control_df({"p0": ("T", "F")}, roles=("NA", "NB"))
    r = m.control_metrics(m.control_pairs(df))
    assert r["accept_rate"] == 0.5
    assert r["reject_rate"] == 0.5


def test_control_missing_role_raises():
    df = control_df({"p0": ("T", "F"), "p1": ("F", "F")}).iloc[:-1]
    with pytest.raises(ValueError, match="p1"):
        m.control_pairs(df)


def test_control_mixed_roles_raise():
    df = pd.DataFrame([{"pair_id": "p0", "role": "XA", "parsed": "T"},
                       {"pair_id": "p0", "role": "NB", "parsed": "T"}])
    with pytest.raises(ValueError):
        m.control_pairs(df)


# --- forced choice --------------------------------------------------------------------------


def fc_df(answers: dict[str, str]) -> pd.DataFrame:
    """answers: pair_id -> 4 letters for (A|AB, A|BA, B|AB, B|BA); gold is A, B, B, A."""
    keys = [("A", "AB", "A"), ("A", "BA", "B"), ("B", "AB", "B"), ("B", "BA", "A")]
    rows = [{"pair_id": pid, "role": role, "order": order, "gold": gold, "parsed": a}
            for pid, ans in answers.items()
            for (role, order, gold), a in zip(keys, ans, strict=True)]
    return pd.DataFrame(rows)


def test_fc_metrics_gold():
    r = m.fc_metrics(m.fc_pairs(fc_df({"p0": "ABBA", "p1": "ABBA"})))
    assert r == {"n": 2, "item_accuracy": 1.0, "pair_accuracy": 1.0, "a_rate": 0.5, "x_rate": 0.0}


def test_fc_metrics_always_a():
    r = m.fc_metrics(m.fc_pairs(fc_df({"p0": "AAAA", "p1": "AAAA"})))
    assert r["item_accuracy"] == 0.5
    assert r["pair_accuracy"] == 0.0
    assert r["a_rate"] == 1.0


def test_fc_metrics_mixed():
    # p0 all correct; p1 one X (wrong) and one wrong letter.
    r = m.fc_metrics(m.fc_pairs(fc_df({"p0": "ABBA", "p1": "XBAA"})))
    assert r["item_accuracy"] == 6 / 8
    assert r["pair_accuracy"] == 0.5
    assert r["a_rate"] == 4 / 8
    assert r["x_rate"] == 1 / 8


def test_fc_missing_item_raises():
    df = fc_df({"p0": "ABBA"}).iloc[:3]
    with pytest.raises(ValueError, match="p0"):
        m.fc_pairs(df)


def test_fc_invalid_answer_raises():
    with pytest.raises(ValueError):
        m.fc_pairs(fc_df({"p0": "ABBT"}))


# --- bootstrap on per-pair frames and dict-valued metrics -----------------------------------


def test_bootstrap_accepts_dataframe():
    pairs = m.fc_pairs(fc_df({f"p{i}": "ABBA" if i % 2 else "AAAA" for i in range(20)}))
    lo, hi = m.bootstrap_ci(lambda d: m.fc_metrics(d)["pair_accuracy"], pairs, n=200)
    assert lo < 0.5 < hi


def test_bootstrap_cis_matches_single_metric_calls():
    pats = m.patterns(results_df(DOC_EXAMPLE))
    cis = m.bootstrap_cis(m.pair_metrics, pats, n=200, seed=3)
    assert cis["coverage"] == m.bootstrap_ci(coverage, pats, n=200, seed=3)
    assert cis["cfhr"] == m.bootstrap_ci(cfhr, pats, n=200, seed=3)
    assert "n" not in cis  # counts get no interval


def test_bootstrap_cis_none_values():
    with pytest.warns(UserWarning, match="cfhr"):
        cis = m.bootstrap_cis(m.pair_metrics, ["FFFF"] * 5, n=50)
    assert cis["cfhr"] == (None, None)
    assert cis["coverage"] == (0.0, 0.0)
