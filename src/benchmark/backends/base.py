"""Backend interface shared by all model backends.

A backend turns items into raw outputs. It never parses answers or computes metrics. A failure
on one item is returned as that item's ``error`` (the run goes on and retries it next time);
an exception from ``generate`` stops the run.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from benchmark.items import Item

OUTPUT_FIELDS = ("raw_output", "logprob_true", "logprob_false", "latency_s", "error")
OPTIONAL_FIELDS = ("n_input_tokens", "n_visual_tokens")


class Backend(ABC):
    name = "base"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = dict(cfg)
        self.model_id: str = cfg["model_id"]
        self.revision = str(cfg.get("revision", "none"))
        self.supports_logprobs = bool(cfg.get("supports_logprobs", False))

    @abstractmethod
    def generate(self, items: list[Item], gen_params: dict[str, Any]) -> list[dict[str, Any]]:
        """One output dict per item, in order, with the keys in OUTPUT_FIELDS.

        logprob_true / logprob_false: log-probabilities of the "True" / "False" answer at the
        first generated position, or None when not available. Optional keys (OPTIONAL_FIELDS,
        None when missing): n_input_tokens (prompt length) and n_visual_tokens (image tokens
        in the prompt).
        """

    def versions(self) -> dict[str, Any]:
        """Versions of the libraries this backend uses and other provenance (saved in
        runs.jsonl when the backend is created and again after its items have run)."""
        return {}

    @staticmethod
    def output(
        raw_output: str | None = None,
        logprob_true: float | None = None,
        logprob_false: float | None = None,
        latency_s: float | None = None,
        error: str | None = None,
        n_input_tokens: int | None = None,
        n_visual_tokens: int | None = None,
    ) -> dict[str, Any]:
        return {"raw_output": raw_output, "logprob_true": logprob_true,
                "logprob_false": logprob_false, "latency_s": latency_s, "error": error,
                "n_input_tokens": n_input_tokens, "n_visual_tokens": n_visual_tokens}
