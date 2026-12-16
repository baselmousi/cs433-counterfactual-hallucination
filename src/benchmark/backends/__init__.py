"""Model backends; only this subpackage imports model libraries.

get_backend imports a backend's module only when it is used, so the mock never loads torch.
Two backends exist: mock (tests) and hf (transformers, Mac MPS and server GPU).
"""

from __future__ import annotations

from typing import Any

from benchmark.backends.base import Backend


def get_backend(cfg: dict[str, Any]) -> Backend:
    """Instantiate the backend named in a model config (configs/models/<name>.yaml)."""
    name = cfg.get("backend")
    if name == "mock":
        from benchmark.backends.mock import MockBackend

        return MockBackend(cfg)
    if name == "hf":
        from benchmark.backends.hf import HFBackend

        return HFBackend(cfg)
    raise ValueError(f"unknown backend {name!r}")
