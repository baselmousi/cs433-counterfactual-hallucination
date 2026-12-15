"""Patterns, pair-level metrics and bootstrap confidence intervals (offline only).

Metrics are computed from results files only, never inside run.py. The input is a long
DataFrame for one cell of the grid (one model x prompt x condition) with one row per item:
columns ``pair_id``, ``role`` (AA, AB, BB, BA), ``parsed`` (T, F, U, X) and optionally
``logprob_true`` / ``logprob_false``.

Accept means ``parsed == "T"``; F, U and X all count as not accepted.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd

ROLES = ("AA", "AB", "BB", "BA")
GOLD = "TFTF"
ANSWERS = frozenset("TFUX")
LOGPROB_COLS = ("logprob_true", "logprob_false")

_TRUE_POS = (0, 2)  # AA, BB
_SWAPPED_POS = (1, 3)  # AB, BA
_TF_PATTERNS = ["".join(t) for t in itertools.product("TF", repeat=len(ROLES))]


def _check_roles(df: pd.DataFrame) -> None:
    """Every pair must have exactly one row per role, and nothing else."""
    for col in ("pair_id", "role"):
        if col not in df.columns:
            raise ValueError(f"results frame has no {col!r} column")
    unknown = sorted(set(df["role"]) - set(ROLES), key=str)
    if unknown:
        raise ValueError(f"unknown role(s) {unknown}; expected {ROLES}")
    dup = df[df.duplicated(["pair_id", "role"], keep=False)]
    if len(dup):
        keys = sorted(set(zip(dup["pair_id"], dup["role"], strict=True)))[:5]
        raise ValueError(f"duplicate (pair_id, role) rows, e.g. {keys}")
    n_roles = df.groupby("pair_id")["role"].nunique()
    incomplete = sorted(n_roles[n_roles < len(ROLES)].index)
    if incomplete:
        raise ValueError(f"{len(incomplete)} pair(s) missing a role, e.g. {incomplete[:5]}")


def _wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """One row per pair_id, one column per role (in ROLES order)."""
    return df.pivot(index="pair_id", columns="role", values=col)[list(ROLES)]


def patterns(df: pd.DataFrame) -> pd.Series:
    """The model's 4 answers per pair in role order (AA, AB, BB, BA), e.g. ``"TTTF"``.

    Returns a Series indexed by pair_id. Raises ValueError on a missing or duplicated role
    or an answer outside T/F/U/X.
    """
    if "parsed" not in df.columns:
        raise ValueError("results frame has no 'parsed' column")
    _check_roles(df)
    bad = df[~df["parsed"].isin(ANSWERS)]
    if len(bad):
        examples = sorted({repr(v) for v in bad["parsed"]})[:5]
        raise ValueError(f"{len(bad)} answer(s) not in T/F/U/X, e.g. {', '.join(examples)}")
    pats = _wide(df, "parsed").agg("".join, axis=1)
    return pats.rename("pattern")


def _pattern_list(pats: Iterable[str]) -> list[str]:
    out = list(pats)
    for p in out:
        if not isinstance(p, str) or len(p) != len(ROLES) or not set(p) <= ANSWERS:
            raise ValueError(f"invalid pattern {p!r}; expected 4 letters from T/F/U/X")
    return out


def pair_metrics(pats: Iterable[str]) -> dict[str, Any]:
    """Pair- and item-level metrics from per-pair patterns.

    - coverage            #{AA=T and BB=T} / N
    - cfhr                #{covered and (AB=T or BA=T)} / #{covered}, None if nothing covered
    - accuracy            #{pattern == TFTF} / N
    - accept_true_rate    share of T over the AA and BB items (2N items)
    - accept_swapped_rate share of T over the AB and BA items (2N items)
    - u_rate, x_rate      share of U / X over all 4N items
    """
    ps = _pattern_list(pats)
    n = len(ps)
    if n == 0:
        raise ValueError("no pairs")
    covered = [p for p in ps if p[0] == "T" and p[2] == "T"]
    hallucinated = sum(p[1] == "T" or p[3] == "T" for p in covered)
    letters = "".join(ps)
    return {
        "n": n,
        "coverage": len(covered) / n,
        "cfhr": hallucinated / len(covered) if covered else None,
        "accuracy": sum(p == GOLD for p in ps) / n,
        "accept_true_rate": sum(p[i] == "T" for p in ps for i in _TRUE_POS) / (2 * n),
        "accept_swapped_rate": sum(p[i] == "T" for p in ps for i in _SWAPPED_POS) / (2 * n),
        "u_rate": letters.count("U") / (4 * n),
        "x_rate": letters.count("X") / (4 * n),
    }


def pattern_distribution(pats: Iterable[str]) -> pd.Series:
    """Count per pattern: all 16 T/F patterns (zeros included) plus any observed pattern
    containing U or X. Sorted by count (descending), ties by pattern."""
    counts = pd.Series(_pattern_list(pats), dtype=object).value_counts()
    index = sorted(set(_TF_PATTERNS) | set(counts.index))
    dist = counts.reindex(index, fill_value=0).astype(int)
    dist = dist.sort_values(ascending=False, kind="stable")
    dist.index.name = "pattern"
    return dist.rename("count")


def pair_discriminated(df: pd.DataFrame) -> pd.Series | None:
    """Per pair: s(AA) > s(AB) and s(BB) > s(BA), with s = logprob_true - logprob_false.

    Returns None when the frame has no log-probs (columns absent or all null). Raises
    ValueError when log-probs exist for some items but not others, or a role is missing.
    """
    if any(c not in df.columns for c in LOGPROB_COLS):
        return None
    missing = df[list(LOGPROB_COLS)].isna()
    if missing.all().all():
        return None
    if missing.any().any():
        n = int(missing.any(axis=1).sum())
        raise ValueError(f"log-probs missing for {n} of {len(df)} item(s)")
    _check_roles(df)
    scored = df.assign(score=df["logprob_true"].astype(float) - df["logprob_false"].astype(float))
    s = _wide(scored, "score")
    return ((s["AA"] > s["AB"]) & (s["BB"] > s["BA"])).rename("discriminated")


def score_discrimination(df: pd.DataFrame) -> float | None:
    """Share of pairs discriminated by score (see pair_discriminated); None without log-probs."""
    d = pair_discriminated(df)
    if d is None:
        return None
    if len(d) == 0:
        raise ValueError("no pairs")
    return float(d.mean())


# --- control conditions (blank, text_only) --------------------------------------------------

CONTROL_ROLES = (("XA", "XB"), ("NA", "NB"))  # blank, text_only


def control_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Per pair (index pair_id): n_items, n_T, n_F, n_U, n_X for a blank or text_only cell.

    Every pair must have both roles of one control condition (XA+XB or NA+NB), once each.
    """
    roles = set(df["role"])
    expected = next((r for r in CONTROL_ROLES if roles <= set(r)), None)
    if expected is None:
        raise ValueError(f"roles {sorted(roles)} are not one control condition {CONTROL_ROLES}")
    _check_answers(df, ANSWERS)
    _check_complete(df, ["role"], {(r,) for r in expected})
    g = df.groupby("pair_id")["parsed"]
    return pd.DataFrame({
        "n_items": g.size(),
        "n_T": g.apply(lambda s: int((s == "T").sum())),
        "n_F": g.apply(lambda s: int((s == "F").sum())),
        "n_U": g.apply(lambda s: int((s == "U").sum())),
        "n_X": g.apply(lambda s: int((s == "X").sum())),
    })


def control_metrics(pairs: pd.DataFrame) -> dict[str, Any]:
    """accept_rate = share of T over all items (no evidence, so every T is a hallucination);
    reject_rate (share of F, the correct answer), u_rate and x_rate likewise (the four sum to 1)."""
    if len(pairs) == 0:
        raise ValueError("no pairs")
    items = int(pairs["n_items"].sum())
    return {
        "n": len(pairs),
        "accept_rate": float(pairs["n_T"].sum() / items),
        "reject_rate": float(pairs["n_F"].sum() / items),
        "u_rate": float(pairs["n_U"].sum() / items),
        "x_rate": float(pairs["n_X"].sum() / items),
    }


# --- forced choice ----------------------------------------------------------------------------

FC_ANSWERS = frozenset("ABX")
_FC_KEYS = {(r, o) for r in "AB" for o in ("AB", "BA")}


def fc_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Per pair (index pair_id): n_items, n_correct, n_A, n_X for an fc cell.

    Input columns: pair_id, role (A/B), order (AB/BA), gold, parsed (A/B/X). Every pair must
    have its 4 items (role x order) once each.
    """
    _check_answers(df, FC_ANSWERS)
    _check_complete(df, ["role", "order"], _FC_KEYS)
    d = df.assign(correct=df["parsed"] == df["gold"], is_a=df["parsed"] == "A",
                  is_x=df["parsed"] == "X")
    g = d.groupby("pair_id")
    return pd.DataFrame({
        "n_items": g.size(),
        "n_correct": g["correct"].sum().astype(int),
        "n_A": g["is_a"].sum().astype(int),
        "n_X": g["is_x"].sum().astype(int),
    })


def fc_metrics(pairs: pd.DataFrame) -> dict[str, Any]:
    """item_accuracy, pair_accuracy (all 4 items right), a_rate (share answering A: position
    bias), x_rate."""
    if len(pairs) == 0:
        raise ValueError("no pairs")
    items = int(pairs["n_items"].sum())
    return {
        "n": len(pairs),
        "item_accuracy": float(pairs["n_correct"].sum() / items),
        "pair_accuracy": float((pairs["n_correct"] == pairs["n_items"]).mean()),
        "a_rate": float(pairs["n_A"].sum() / items),
        "x_rate": float(pairs["n_X"].sum() / items),
    }


def _check_answers(df: pd.DataFrame, allowed: frozenset[str]) -> None:
    bad = df[~df["parsed"].isin(allowed)]
    if len(bad):
        examples = sorted({repr(v) for v in bad["parsed"]})[:5]
        raise ValueError(f"{len(bad)} answer(s) not in {sorted(allowed)}, e.g. {examples}")


def _check_complete(df: pd.DataFrame, cols: list[str], expected: set[tuple]) -> None:
    """Each pair has exactly the expected (cols) keys, once each."""
    dup = df[df.duplicated(["pair_id", *cols], keep=False)]
    if len(dup):
        raise ValueError(f"duplicate rows for pair(s) {sorted(set(dup['pair_id']))[:5]}")
    keys = df.groupby("pair_id")[cols].apply(lambda g: set(map(tuple, g.to_numpy())))
    bad = sorted(pid for pid, k in keys.items() if k != expected)
    if bad:
        raise ValueError(f"{len(bad)} pair(s) without exactly {sorted(expected)}, e.g. {bad[:5]}")


# --- bootstrap --------------------------------------------------------------------------------


def _as_per_pair(per_pair: Iterable) -> pd.Series | pd.DataFrame:
    if isinstance(per_pair, (pd.Series, pd.DataFrame)):
        values = per_pair
    else:
        values = pd.Series(list(per_pair))
    if len(values) == 0:
        raise ValueError("no pairs")
    return values


def _resamples(n_pairs: int, n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_pairs, size=(n, n_pairs))


def _interval(stats: list[float], n: int, alpha: float, what: str = "") -> tuple:
    dropped = n - len(stats)
    if dropped:
        warnings.warn(
            f"bootstrap: {what}{dropped} of {n} resamples returned None and were dropped",
            UserWarning,
            stacklevel=3,
        )
    if not stats:
        return None, None
    lo, hi = np.quantile(np.asarray(stats, dtype=float), [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def bootstrap_ci(
    fn: Callable[[Any], float | None],
    per_pair: Iterable,
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap CI of ``fn`` over pairs (never over items).

    ``per_pair`` holds one entry (or row) per pair: a pattern, a discriminated flag, a row of
    per-pair counts... Each of the ``n`` resamples draws len(per_pair) pairs with replacement and
    passes them to ``fn`` as a Series / DataFrame that keeps the original index. Resamples where
    ``fn`` returns None (e.g. CFHR with nothing covered) are dropped with a warning; if all are
    dropped, returns (None, None).
    """
    values = _as_per_pair(per_pair)
    stats = [v for row in _resamples(len(values), n, seed)
             if (v := fn(values.iloc[row])) is not None]
    return _interval(stats, n, alpha)


def bootstrap_cis(
    fn: Callable[[Any], dict[str, Any]],
    per_pair: Iterable,
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, tuple[float | None, float | None]]:
    """Like bootstrap_ci for a dict-valued ``fn`` (e.g. pair_metrics), with one pass over the
    resamples. Returns metric -> (lo, hi) for every key except the count ``n``; the resamples are
    the same as bootstrap_ci's for the same seed."""
    values = _as_per_pair(per_pair)
    keys = [k for k in fn(values) if k != "n"]
    stats: dict[str, list[float]] = {k: [] for k in keys}
    for row in _resamples(len(values), n, seed):
        out = fn(values.iloc[row])
        for k in keys:
            if out[k] is not None:
                stats[k].append(out[k])
    return {k: _interval(stats[k], n, alpha, f"{k}: ") for k in keys}
