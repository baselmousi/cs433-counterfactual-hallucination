"""Shared fixtures: a tiny synthetic dataset (3 pairs, fake images) in a temporary data root."""

import json

import pytest
import yaml

N_PAIRS = 3  # p-1 and p-2 unanimous, p-3 majority-only


def _pair(i: int) -> dict:
    pid = f"p-{i}"
    p = {"pair_id": pid, "set": "pilot", "in_unanimous_set": i != N_PAIRS}
    for s in "AB":
        p |= {
            f"description_{s}": f"Thing {s} number {i}.",
            f"statement_{s}": f"This image shows thing {s} number {i}.",
            f"image_{s}": f"data/images/{pid}_{s}.jpg",
            f"image_source_{s}": "pilot_original",
        }
    return p


@pytest.fixture
def data_root(tmp_path):
    """tmp root holding data/final/pairs.jsonl and data/images/<pair>_<side>.jpg."""
    root = tmp_path / "repo"
    (root / "data/final").mkdir(parents=True)
    (root / "data/images").mkdir(parents=True)
    pairs = [_pair(i) for i in range(1, N_PAIRS + 1)]
    with (root / "data/final/pairs.jsonl").open("w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
            for s in "AB":
                (root / p[f"image_{s}"]).write_bytes(f"image {p['pair_id']} {s}".encode())
    return root


@pytest.fixture
def make_experiment(data_root):
    """Write an experiment config into the data root and return its path."""

    def make(models, conditions=None, subset="all", run_id="test_run", name="exp.yaml"):
        cfg = {
            "run_id": run_id,
            "dataset": "data/final/pairs.jsonl",
            "subset": subset,
            "models": models,
            "conditions": conditions or {"tf": ["tf_v1"], "blank": ["tf_v1"], "fc": ["fc_v1"]},
        }
        path = data_root / name
        path.write_text(yaml.safe_dump(cfg))
        return path

    return make
