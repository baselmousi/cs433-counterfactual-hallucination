"""The experiment grid is the same for every model: catches copy mistakes in the per-model
configs before they cost GPU hours. No model, data or images needed."""

import re
from pathlib import Path

import pytest
import yaml

from benchmark.run import ROOT, resolve_config

EXPERIMENTS = ROOT / "configs/experiments"
QUEUE = ROOT / "scripts/slurm/queue_models.sh"

# The core grid of every full_<model>.yaml; tf_v0 is optional (the 9 report models have it).
FULL_TF_PROMPTS = ["tf_v1", "tf_v2", "tf_v3"]
FULL_OTHER = {"blank": ["tf_v1"], "text_only": ["tf_v1"], "fc": ["fc_v1"]}
ABSTAIN = {c: ["tf_v1_abstain"] for c in ("tf", "blank", "text_only")}


def _raw(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _full_models() -> list[str]:
    return sorted(p.stem.removeprefix("full_") for p in EXPERIMENTS.glob("full_*.yaml"))


def _tag(model: str) -> str:
    """The run_id of full_<model>.yaml without its 'full_' prefix, e.g. 'qwen3_vl_8b_vt1024'."""
    return _raw(EXPERIMENTS / f"full_{model}.yaml")["run_id"].removeprefix("full_")


def _queue_resources() -> dict[str, str]:
    """model -> clusters column of the RESOURCES table in queue_models.sh."""
    block = re.search(r'RESOURCES="(.*?)"', QUEUE.read_text(), re.S).group(1)
    rows = [line.split() for line in block.splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    return {row[0]: row[1] for row in rows}


@pytest.mark.parametrize("model", _full_models())
def test_full_config_has_the_core_grid(model):
    cfg = resolve_config(EXPERIMENTS / f"full_{model}.yaml")
    assert cfg["run_id"] == f"full_{_tag(model)}"
    assert cfg["run_id"].startswith(f"full_{model}_")
    assert (cfg["dataset"], cfg["subset"], cfg["max_pairs"]) == ("data/final/pairs.jsonl", "all",
                                                                 None)
    assert list(cfg["models"]) == [model]
    assert [p for p in cfg["conditions"]["tf"] if p != "tf_v0"] == FULL_TF_PROMPTS
    assert {c: p for c, p in cfg["conditions"].items() if c != "tf"} == FULL_OTHER


@pytest.mark.parametrize("model", _full_models())
def test_every_full_model_has_a_matching_abstain_config(model):
    path = EXPERIMENTS / f"abstain_{model}.yaml"
    assert path.exists(), f"no {path.name}"
    cfg = resolve_config(path)
    assert cfg["run_id"] == f"abstain_{_tag(model)}"
    assert (cfg["dataset"], cfg["subset"], cfg["max_pairs"]) == ("data/final/pairs.jsonl", "all",
                                                                 None)
    assert list(cfg["models"]) == [model]
    assert cfg["conditions"] == ABSTAIN
    assert cfg["gen_params"] == {}  # 16 new tokens, like tf_v1


@pytest.mark.parametrize("path", sorted(EXPERIMENTS.glob("tf_v0_512_*.yaml")), ids=lambda p: p.stem)
def test_tf_v0_512_configs_match_their_full_run(path):
    model = path.stem.removeprefix("tf_v0_512_")
    assert (EXPERIMENTS / f"full_{model}.yaml").exists()
    cfg = resolve_config(path)
    assert cfg["run_id"] == f"tf_v0_512_{_tag(model)}"
    assert list(cfg["models"]) == [model]
    assert cfg["conditions"] == {"tf": ["tf_v0"]}
    assert cfg["gen_params"] == {"max_new_tokens": 512}


@pytest.mark.parametrize("model", _full_models())
def test_queue_resources_fit_the_model_config(model):
    """Every full_* model has a queue_models.sh row; a row asking for several GPUs on a cluster
    needs device_map: auto, or the model would sit on one GPU."""
    resources = _queue_resources()
    assert model in resources, f"{model}: no row in {QUEUE.name}"
    model_cfg = _raw(ROOT / "configs/models" / f"{model}.yaml")
    for entry in resources[model].split(","):
        n_gpus = int(entry.split(":")[1]) if ":" in entry else 1
        if n_gpus > 1:
            assert model_cfg.get("device_map") == "auto", f"{model}: {entry} needs device_map: auto"
