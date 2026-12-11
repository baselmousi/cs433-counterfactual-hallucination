"""The True-versus-False decision margin, differentiable, with the Step 2 answer semantics.

Step 2 (benchmark/backends/hf.py) scores tf items from the raw logits at the first generated
position: log_softmax over the vocabulary, then for each answer word the logsumexp over its
single-token spellings ("True" / " True", "False" / " False"; ids from answer_token_ids()).
Its log-prob difference is therefore

    logprob_true - logprob_false = LSE(z[True ids]) - LSE(z[False ids])

because the log-softmax normaliser cancels. margin() computes exactly this from the logits of
the last prompt position (which are the logits of the first generated position), in float32.
With one spelling per word it reduces to logit(True) - logit(False).
"""

from __future__ import annotations

import math

import torch


def margin(logits_last: torch.Tensor, true_ids: list[int], false_ids: list[int]) -> torch.Tensor:
    """m = LSE(logits[true_ids]) - LSE(logits[false_ids]) for a 1-D logit vector (keeps grad)."""
    z = logits_last.float()
    return torch.logsumexp(z[list(true_ids)], dim=0) - torch.logsumexp(z[list(false_ids)], dim=0)


def recovery(effect: float, delta: float, min_delta: float) -> float:
    """effect / delta, or NaN when |delta| < min_delta (not enough clean/corrupted separation
    for a recovered fraction to mean anything)."""
    if delta is None or not math.isfinite(delta) or delta == 0 or abs(delta) < min_delta:
        return float("nan")
    return effect / delta
