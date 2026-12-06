"""Mock backend (always_true, always_false, random, gold) for plumbing tests.

It answers without looking at the input, as raw text ("True", "False", "A", ...) so the parser
runs too. tf-style items get True/False, fc items get A/B:
    always_true  -> "True" / "A"        always_false -> "False" / "B"
    gold         -> the gold answer     random       -> uniform over the answer set
The random draw is seeded by (seed, item_id), so an item's answer does not depend on batching
or resuming. With supports_logprobs, tf-style items get log-probs that agree with the answer.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

from benchmark.backends.base import Backend
from benchmark.items import Item

MODES = ("always_true", "always_false", "random", "gold")
_RAW = {"T": "True", "F": "False", "U": "Cannot tell", "A": "A", "B": "B"}


class MockBackend(Backend):
    name = "mock"

    def __init__(self, cfg: dict[str, Any]):
        super().__init__(cfg)
        self.mode = cfg.get("mode")
        if self.mode not in MODES:
            raise ValueError(f"mock mode must be one of {MODES}, got {self.mode!r}")
        self.seed = int(cfg.get("seed", 0))

    def _rng(self, item: Item) -> random.Random:
        digest = hashlib.sha256(f"{self.seed}|{item.item_id}".encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def _answer(self, item: Item, rng: random.Random) -> str:
        tf_style = "T" in item.answer_set
        if self.mode == "gold":
            return item.gold
        if self.mode == "always_true":
            return "T" if tf_style else "A"
        if self.mode == "always_false":
            return "F" if tf_style else "B"
        return rng.choice(list(item.answer_set))

    def generate(self, items: list[Item], gen_params: dict[str, Any]) -> list[dict[str, Any]]:
        outs = []
        for item in items:
            rng = self._rng(item)
            answer = self._answer(item, rng)
            lp_true = lp_false = None
            if self.supports_logprobs and "T" in item.answer_set:
                high, low = -rng.uniform(0.05, 0.5), -rng.uniform(2.0, 5.0)
                lp_true, lp_false = (high, low) if answer == "T" else (low, high)
            outs.append(self.output(raw_output=_RAW[answer], logprob_true=lp_true,
                                    logprob_false=lp_false, latency_s=0.0))
        return outs
