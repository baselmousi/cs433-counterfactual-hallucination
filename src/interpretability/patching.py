"""Actual activation patching at the same hook point as AtP, on a small set of interventions.

Starting from the corrupted input, the connector output rows of the chosen tokens are replaced by
their clean values (VisualHook "patch"); every other token keeps its corrupted value; the rest of
the model runs as usual. For each intervention:

    patch_effect = m_patched - m_corr
    recovery     = patch_effect / (m_clean - m_corr)    (NaN when |m_clean - m_corr| < min_delta)
    predicted    = sum of the AtP scores of the patched tokens (the first-order estimate)

Interventions (`plan_interventions`), with tokens ranked by s * A_i where s = sign(m_clean -
m_corr) (so "top" means "predicted to move the margin towards the clean value"):

    top_single      the n_top_single best tokens, one at a time
    neg_single      the n_negative_single tokens predicted to move it furthest *away*, one at a time
    top_group_k     the k best tokens together, for k in group_sizes
    random_group_k  k random tokens together (matched-size control), n_random_groups
                    independent draws for each k
    random_single   n_random_single random tokens, one at a time (control)
    low_single      the n_low_single tokens with the smallest |A_i|, one at a time (control)
    all             every visual token (sanity check: m_patched must equal m_clean)

Group sizes are group_sizes (token counts) or, if set, group_fracs (fractions of the image's
tokens), so that models with 256 and ~1000 visual tokens are compared at the same fraction. Random
tokens are drawn from a seed combining opts["seed"] and `key` (the example), so every example gets
its own draws and runs stay reproducible.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from interpretability.adapters import VisualHook
from interpretability.metric import recovery

DEFAULTS = {"n_top_single": 5, "n_negative_single": 2, "group_sizes": [5, 10, 25],
            "group_fracs": None, "n_random_groups": 5, "n_random_single": 5,
            "n_low_single": 3, "seed": 0}


def ranking(scores: np.ndarray, delta: float) -> np.ndarray:
    """Token indices best-first by s * A_i, s = sign(delta) (+1 when delta == 0); ties by index."""
    s = -1.0 if delta < 0 else 1.0
    return np.lexsort((np.arange(len(scores)), -s * np.asarray(scores, dtype=np.float64)))


def group_sizes(n: int, opts: dict[str, Any]) -> list[tuple[int, float]]:
    """[(k, nominal fraction of the n tokens)] of the group interventions."""
    if opts.get("group_fracs"):
        return [(max(1, round(f * n)), f) for f in opts["group_fracs"]]
    return [(k, k / n) for k in opts["group_sizes"] if k <= n]


def plan_interventions(scores: np.ndarray, delta: float, opts: dict[str, Any] | None = None,
                       key: str = "") -> list[dict[str, Any]]:
    o = DEFAULTS | (opts or {})
    n = len(scores)
    order = ranking(scores, delta)
    rng = np.random.default_rng(zlib.crc32(f"{o['seed']}|{key}".encode()))
    out: list[dict[str, Any]] = []

    def add(kind, name, tokens, frac=None):
        out.append({"intervention": name, "kind": kind, "tokens": [int(t) for t in tokens],
                    "frac": frac})

    for r, t in enumerate(order[: min(o["n_top_single"], n)]):
        add("top_single", f"top_single_{r + 1}", [t])
    for r, t in enumerate(order[::-1][: min(o["n_negative_single"], n)]):
        add("neg_single", f"neg_single_{r + 1}", [t])
    for k, frac in group_sizes(n, o):
        add("top_group", f"top_group_{k}", order[:k], frac)
        for d in range(int(o["n_random_groups"])):
            add("random_group", f"random_group_{k}_{d + 1}",
                rng.choice(n, size=k, replace=False), frac)
    top = set(order[: o["n_top_single"]].tolist())
    pool = np.array([t for t in range(n) if t not in top])
    if len(pool):
        for r, t in enumerate(rng.choice(pool, size=min(o["n_random_single"], len(pool)),
                                         replace=False)):
            add("random_single", f"random_single_{r + 1}", [t])
    low = np.lexsort((np.arange(n), np.abs(scores)))
    for r, t in enumerate(low[: min(o["n_low_single"], n)]):
        add("low_single", f"low_single_{r + 1}", [t])
    add("all", "all", range(n))
    return out


def run_patch(forward: Callable[[dict], torch.Tensor], module: torch.nn.Module, enc_corr: dict,
              v_clean: torch.Tensor, tokens: list[int]) -> float:
    with torch.no_grad(), VisualHook(module, "patch", source=v_clean, tokens=tokens):
        return float(forward(enc_corr))


def run_interventions(forward: Callable[[dict], torch.Tensor], module: torch.nn.Module,
                      enc_corr: dict, v_clean: torch.Tensor, scores: np.ndarray,
                      m_clean: float, m_corr: float, min_delta: float,
                      opts: dict[str, Any] | None = None, key: str = ""
                      ) -> list[dict[str, Any]]:
    delta = m_clean - m_corr
    rows = []
    for iv in plan_interventions(scores, delta, opts, key):
        m_p = run_patch(forward, module, enc_corr, v_clean, iv["tokens"])
        effect = m_p - m_corr
        predicted = float(np.sum(np.asarray(scores)[iv["tokens"]]))
        rows.append(iv | {
            "n_tokens": len(iv["tokens"]),
            "predicted_effect": predicted,
            "m_patched": m_p,
            "patch_effect": effect,
            "recovery": recovery(effect, delta, min_delta),
            "predicted_recovery": recovery(predicted, delta, min_delta),
        })
    return rows
