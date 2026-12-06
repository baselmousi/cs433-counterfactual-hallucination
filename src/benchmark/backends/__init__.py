"""Model backends; only this subpackage imports model libraries.

get_backend imports a backend's module only when it is used, so the mock never loads torch.
"""

from __future__ import annotations

from typing import Any

from benchmark.backends.base import Backend

_PLANNED = {"vllm", "openai", "gemini", "anthropic"}


def get_backend(cfg: dict[str, Any]) -> Backend:
    """Instantiate the backend named in a model config (configs/models/<name>.yaml)."""
    name = cfg.get("backend")
    if name == "mock":
        from benchmark.backends.mock import MockBackend

        return MockBackend(cfg)
    if name == "hf":
        from benchmark.backends.hf import HFBackend

        return HFBackend(cfg)
    if name in _PLANNED:
        raise NotImplementedError(f"backend {name!r} is not implemented yet")
    raise ValueError(f"unknown backend {name!r}")
