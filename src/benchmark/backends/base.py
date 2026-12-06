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
        first generated position, or None when not available.
        """

    def versions(self) -> dict[str, str]:
        """Versions of the libraries this backend uses (saved with every run)."""
        return {}

    @staticmethod
    def output(
        raw_output: str | None = None,
        logprob_true: float | None = None,
        logprob_false: float | None = None,
        latency_s: float | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        return {"raw_output": raw_output, "logprob_true": logprob_true,
                "logprob_false": logprob_false, "latency_s": latency_s, "error": error}
