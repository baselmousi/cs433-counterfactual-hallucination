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


def bootstrap_ci(
    fn: Callable[[pd.Series], float | None],
    per_pair: Iterable,
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap CI of ``fn`` over pairs (never over items).

    ``per_pair`` holds one entry per pair (a pattern, a discriminated flag, ...). Each of the
    ``n`` resamples draws len(per_pair) entries with replacement and passes them to ``fn`` as a
    Series that keeps the original index. Resamples where ``fn`` returns None (e.g. CFHR with
    nothing covered) are dropped with a warning; if all are dropped, returns (None, None).
    """
    values = per_pair if isinstance(per_pair, pd.Series) else pd.Series(list(per_pair))
    if len(values) == 0:
        raise ValueError("no pairs")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    stats = [v for row in idx if (v := fn(values.iloc[row])) is not None]
    dropped = n - len(stats)
    if dropped:
        warnings.warn(
            f"bootstrap: {dropped} of {n} resamples returned None and were dropped",
            UserWarning,
            stacklevel=2,
        )
    if not stats:
        return None, None
    lo, hi = np.quantile(np.asarray(stats, dtype=float), [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
