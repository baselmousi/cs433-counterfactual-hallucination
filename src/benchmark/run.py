"""Expand the experiment grid, call backends with caching, write results.

An experiment config (configs/experiments/<name>.yaml) names a dataset, a subset, model configs
and condition -> prompt ids. Everything lands in results/<run_id>/:

    results.jsonl  one Result per call, append-only (schema in README.md)
    plan.jsonl     the grid of the latest invocation: model_id, cache_key, item fields, gold,
                   in_unanimous_set (the report reads this, so it needs no data files)
    runs.jsonl     one line per invocation: resolved config, library versions, model revisions,
                   backend provenance (backend.versions(), taken after the model's calls),
                   git commit, timestamps, counts of cached / new / errored calls

Resumable: an item whose cache_key already has a non-error result is skipped. Every image is
hashed before the first call, so a missing image fails the run before anything is written.
Metrics are never computed here (see metrics.py / report.py).
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import yaml

from benchmark.backends import get_backend
from benchmark.backends.base import OPTIONAL_FIELDS, OUTPUT_FIELDS, Backend
from benchmark.dataset import load_pairs
from benchmark.items import BLANK, CONDITIONS, Item, build_items, load_prompt
from benchmark.parse import parse

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "configs/models"
RESULTS_DIR = ROOT / "results"
SUBSETS = ("all", "unanimous")
# gen_params an experiment config may set for all its models (greedy decoding stays fixed)
EXPERIMENT_GEN_PARAMS = ("max_new_tokens",)
PACKAGES = ("cs433-cf-benchmark", "numpy", "pandas", "pyyaml")


# --- config -----------------------------------------------------------------------------------


def load_model_config(name: str) -> dict[str, Any]:
    path = MODELS_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no model config {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("backend", "model_id"):
        if key not in cfg:
            raise ValueError(f"{path}: missing {key!r}")
    cfg.setdefault("revision", "none")
    cfg.setdefault("gen_params", {})
    cfg.setdefault("batch_size", 1)
    return cfg


def resolve_config(path: Path, max_pairs: int | None = None) -> dict[str, Any]:
    """Experiment config with model configs inlined and every name checked.

    ``max_pairs`` (first N pairs of the subset) overrides the config's own max_pairs. The
    config's optional ``gen_params`` (only max_new_tokens) override each model's own.
    """
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if max_pairs is None:
        max_pairs = raw.get("max_pairs")
    if max_pairs is not None and (not isinstance(max_pairs, int) or max_pairs < 1):
        raise ValueError(f"{path}: max_pairs must be a positive integer, got {max_pairs!r}")
    subset = raw.get("subset", "all")
    if subset not in SUBSETS:
        raise ValueError(f"{path}: subset must be one of {SUBSETS}, got {subset!r}")
    conditions = raw.get("conditions") or {}
    if not conditions:
        raise ValueError(f"{path}: no conditions")
    for cond, prompt_ids in conditions.items():
        if cond not in CONDITIONS:
            raise ValueError(f"{path}: unknown condition {cond!r}")
        for pid in prompt_ids:
            kind = load_prompt(pid).condition
            if kind != CONDITIONS[cond]:
                raise ValueError(f"{path}: condition {cond!r} needs a {CONDITIONS[cond]!r} "
                                 f"prompt, got {pid!r} ({kind!r})")
    models = {name: load_model_config(name) for name in raw.get("models") or []}
    if not models:
        raise ValueError(f"{path}: no models")
    gen_override = raw.get("gen_params") or {}
    if not isinstance(gen_override, dict):
        raise ValueError(f"{path}: gen_params must be a mapping, got {gen_override!r}")
    for key, val in gen_override.items():
        if key not in EXPERIMENT_GEN_PARAMS:
            raise ValueError(f"{path}: gen_params may only set {EXPERIMENT_GEN_PARAMS}, "
                             f"got {key!r}")
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            raise ValueError(f"{path}: gen_params {key} must be a positive integer, got {val!r}")
    for m in models.values():  # part of each model's gen_params, so part of every cache key
        m["gen_params"] = m["gen_params"] | gen_override
    ids = [m["model_id"] for m in models.values()]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: two model configs share a model_id: {ids}")
    return {
        "run_id": raw.get("run_id") or path.stem,
        "config_file": path.name,
        "dataset": raw["dataset"],
        "subset": subset,
        "max_pairs": max_pairs,
        "gen_params": dict(gen_override),
        "models": models,
        "conditions": {c: list(p) for c, p in conditions.items()},
    }


def build_grid(cfg: dict[str, Any], data_root: Path = ROOT) -> tuple[list[dict], list[Item]]:
    """(pairs, items) for the config: every condition x prompt over the subset's pairs (the
    first max_pairs of them when set)."""
    pairs = load_pairs(data_root / cfg["dataset"], unanimous_only=cfg["subset"] == "unanimous")
    if cfg.get("max_pairs"):
        pairs = pairs[: cfg["max_pairs"]]
    items = []
    for cond, prompt_ids in cfg["conditions"].items():
        for pid in prompt_ids:
            items += build_items(pairs, cond, load_prompt(pid))
    return pairs, items


# --- cache keys -------------------------------------------------------------------------------


def _file_sha(rel: str, data_root: Path, cache: dict[str, str]) -> str:
    if rel not in cache:
        path = data_root / rel
        if not path.exists():
            raise FileNotFoundError(f"missing image {rel}")
        cache[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return cache[rel]


def image_hashes(item: Item, data_root: Path = ROOT, cache: dict | None = None) -> list[str]:
    """sha256 of every image sent; a blank image is keyed by the image whose size it copies."""
    cache = {} if cache is None else cache
    return [
        "blank:" + _file_sha(item.meta["blank_like"], data_root, cache) if img == BLANK
        else _file_sha(img, data_root, cache)
        for img in item.images
    ]


def cache_key(
    model_cfg: dict[str, Any], item: Item, gen_params: dict[str, Any],
    data_root: Path = ROOT, hash_cache: dict | None = None,
) -> str:
    """sha256 over model_id, backend, revision, item_id, rendered text, image hashes, gen_params."""
    payload = {
        "model_id": model_cfg["model_id"],
        "backend": model_cfg["backend"],
        "revision": str(model_cfg.get("revision", "none")),
        "item_id": item.item_id,
        "text": item.text,
        "images": image_hashes(item, data_root, hash_cache),
        "gen_params": gen_params,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


# --- provenance -------------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _package_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for pkg in PACKAGES:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def _git() -> dict[str, Any]:
    def git(*args):
        res = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return res.stdout.strip() if res.returncode == 0 else None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def _done_keys(path: Path) -> set[str]:
    done = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec["error"] is None:
                    done.add(rec["cache_key"])
    return done


def _append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# --- the run ----------------------------------------------------------------------------------


def _record(run_id: str, key: str, item: Item, model_cfg: dict, gen_params: dict,
            out: dict) -> dict[str, Any]:
    missing = set(OUTPUT_FIELDS) - set(out)
    if missing:
        raise ValueError(f"backend output for {item.item_id} lacks {sorted(missing)}")
    ok = out["error"] is None
    return {
        "run_id": run_id,
        "cache_key": key,
        "item_id": item.item_id,
        "model_id": model_cfg["model_id"],
        "backend": model_cfg["backend"],
        "gen_params": gen_params,
        "raw_output": out["raw_output"],
        "parsed": parse(out["raw_output"], item.answer_set, item.meta.get("options")) if ok
        else None,
        "logprob_true": out["logprob_true"],
        "logprob_false": out["logprob_false"],
        "latency_s": out["latency_s"],
        **{k: out.get(k) for k in OPTIONAL_FIELDS},
        "timestamp": _now(),
        "error": out["error"],
    }


def run_experiment(
    config_path: Path,
    results_root: Path = RESULTS_DIR,
    data_root: Path = ROOT,
    backend_factory: Callable[[dict], Backend] = get_backend,
    log: Callable[[str], None] = lambda msg: None,
    max_pairs: int | None = None,
) -> dict[str, Any]:
    """Run (or resume) an experiment; returns {run_id, run_dir, counts per model_id}."""
    started = _now()
    cfg = resolve_config(config_path, max_pairs)
    pairs, items = build_grid(cfg, data_root)
    unanimous = {p["pair_id"]: bool(p["in_unanimous_set"]) for p in pairs}

    # Hash every image and compute every key before the first call.
    hash_cache: dict[str, str] = {}
    plan = {
        name: [(it, cache_key(m, it, m["gen_params"], data_root, hash_cache)) for it in items]
        for name, m in cfg["models"].items()
    }

    run_dir = Path(results_root) / cfg["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "plan.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for name, m in cfg["models"].items():
            for it, key in plan[name]:
                f.write(json.dumps({
                    "model_id": m["model_id"], "cache_key": key, "item_id": it.item_id,
                    "condition": it.condition, "prompt_id": it.prompt_id,
                    "pair_id": it.pair_id, "role": it.role, "order": it.meta.get("order"),
                    "gold": it.gold, "in_unanimous_set": unanimous[it.pair_id],
                }, ensure_ascii=False) + "\n")

    results_path = run_dir / "results.jsonl"
    done = _done_keys(results_path)
    counts: dict[str, dict[str, int]] = {}
    backend_versions: dict[str, dict] = {}
    status = "failed"
    try:
        for name, m in cfg["models"].items():
            todo = [(it, k) for it, k in plan[name] if k not in done]
            c = {"items": len(plan[name]), "cached": len(plan[name]) - len(todo), "new": 0,
                 "errors": 0}
            counts[m["model_id"]] = c
            log(f"{m['model_id']}: {c['items']} items, {c['cached']} cached, {len(todo)} to run")
            if not todo:
                continue
            backend = backend_factory(m)
            backend_versions[m["model_id"]] = backend.versions()
            batch_size = max(1, int(m["batch_size"]))
            for start in range(0, len(todo), batch_size):
                batch = todo[start:start + batch_size]
                outs = backend.generate([it for it, _ in batch], m["gen_params"])
                if len(outs) != len(batch):
                    raise RuntimeError(f"{m['model_id']}: {len(outs)} outputs for "
                                       f"{len(batch)} items")
                with results_path.open("a", encoding="utf-8", newline="\n") as f:
                    for (it, key), out in zip(batch, outs, strict=True):
                        rec = _record(cfg["run_id"], key, it, m, m["gen_params"], out)
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        c["new"] += 1
                        if rec["error"] is None:
                            done.add(key)
                        else:
                            c["errors"] += 1
            # again after the calls: backends may add what they saw (e.g. example prompts)
            backend_versions[m["model_id"]] = backend.versions()
        status = "ok"
    finally:
        _append_jsonl(run_dir / "runs.jsonl", {
            "run_id": cfg["run_id"],
            "status": status,
            "started_at": started,
            "finished_at": _now(),
            "config": cfg,
            "versions": _package_versions() | {"backends": backend_versions},
            "git": _git(),
            "counts": counts,
        })
    return {"run_id": cfg["run_id"], "run_dir": run_dir, "counts": counts}
