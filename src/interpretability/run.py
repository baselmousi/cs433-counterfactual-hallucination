"""Run a white-box experiment from a config (configs/whitebox/<name>.yaml).

Everything goes to results/whitebox/<run_id>/ (gitignored, like Step 2's results/<run_id>/):

    runs.jsonl                one line per invocation: config, model/processor provenance,
                              library versions, git commit, localisation probe, status, counts
    whitebox.log              the log of every invocation (warnings included)
    selection.csv             every candidate example, its Step 2 behaviour, selected or why not
    examples.csv              one row per selected example: provenance, baseline margins,
                              consistency check with the Step 2 scoring path, flags, status
    token_attributions.csv    one row per example x visual token: AtP score, rank, grid cell,
                              ||V_clean - V_corr||, ||grad||, rationale-box coverage
    patching.csv              one row per example x intervention: tokens, predicted and actual
                              effect, recovery
    figures/                  aggregate figures
    examples/<example_id>/    summary.json, token_attributions.csv, patching.csv,
                              activations.npz (optional), figures; done.json when finished

A run directory that exists is never overwritten: pass --resume to continue it (finished
examples are skipped; aggregate files are rebuilt from the per-example files).
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from benchmark.dataset import load_pairs
from benchmark.run import _git, _package_versions
from interpretability import viz
from interpretability.adapters import VisualHook, check_pair_alignment, connector_mapping_check
from interpretability.atp import run_atp
from interpretability.model import (
    LoadedModel,
    chat_prompt,
    encode_item,
    encode_messages,
    forward_margin,
    generate_margin,
    load_model,
)
from interpretability.patching import DEFAULTS as PATCH_DEFAULTS
from interpretability.patching import ranking, run_interventions
from interpretability.selection import Example, select_examples

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "whitebox"
ANALYSIS_DEFAULTS = {"min_delta": 1.0, "save_activations": False, "check_generate": True,
                     "figures": True, "full_patch_tol": 0.05, "consistency_tol": 0.05,
                     "patching": {}}

log = logging.getLogger("whitebox")


# --- config & bookkeeping ---------------------------------------------------------------------


def load_config(path: Path) -> dict[str, Any]:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("model", "dataset", "selection"):
        if key not in cfg:
            raise ValueError(f"{path}: missing {key!r}")
    cfg.setdefault("run_id", path.stem)
    cfg.setdefault("prompt_id", "tf_v1")
    cfg.setdefault("model_overrides", {})
    cfg["analysis"] = ANALYSIS_DEFAULTS | (cfg.get("analysis") or {})
    cfg["analysis"]["patching"] = PATCH_DEFAULTS | (cfg["analysis"].get("patching") or {})
    cfg["config_file"] = str(path)
    return cfg


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _setup_logging(run_dir: Path, echo) -> logging.Handler:
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "whitebox.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(fh)
    logging.captureWarnings(True)
    logging.getLogger("py.warnings").addHandler(fh)
    if echo:
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        log.addHandler(sh)
    return fh


def _teardown_logging() -> None:
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    for h in list(logging.getLogger("py.warnings").handlers):
        logging.getLogger("py.warnings").removeHandler(h)
    logging.captureWarnings(False)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default),
                    encoding="utf-8")


# --- localisation probe -----------------------------------------------------------------------


def localisation_probe(lm: LoadedModel) -> dict[str, Any]:
    """Check the token -> grid-cell mapping on the real model, twice:

    connector  exact: one-hot encoder patches through the connector (connector_mapping_check)
    end_to_end a random-noise image vs the same image with a red block at normalised
               x in [0.5, 0.75), y in [0, 0.25) (asymmetric, so a transposed or flipped order
               would show), through processor + vision encoder + connector. Passes if the token
               whose connector output changes most lies in the block. (A flat grey background
               is not used: the encoder's global attention then spreads the change everywhere.)
    """
    a = lm.adapter
    conn = connector_mapping_check(a, lm.model) if a.encoder_side else {"passed": None}
    w, h = 640, 480
    rng = np.random.default_rng(0)
    base = Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    probe = base.copy()
    probe.paste((220, 30, 30), (int(0.5 * w), 0, int(0.75 * w), int(0.25 * h)))
    messages = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": "Describe the image."}]}]
    vals = []
    for img in (base, probe):
        enc = encode_messages(lm, messages, [img])
        with torch.no_grad(), VisualHook(a.get_module(lm.model), "capture") as hk:
            lm.model(**enc, use_cache=False, logits_to_keep=1)
        vals.append(hk.value.float()[0])
    diff = (vals[1] - vals[0]).norm(dim=-1).cpu().numpy()
    expected = [i for i in range(a.n_tokens)
                if 0.5 <= a.cell_box(i)[0] < 0.75 and a.cell_box(i)[1] < 0.25]
    top = int(diff.argmax())
    frac = float(diff[expected].sum() / diff.sum()) if diff.sum() > 0 else float("nan")
    n_top = len(expected)
    top_set = set(np.argsort(-diff)[:n_top].tolist())
    overlap = len(top_set & set(expected)) / n_top
    e2e = {"expected_tokens": expected, "argmax_token": top, "argmax_cell": a.token_cell(top),
           "diff_fraction_in_block": frac, "block_area_fraction": n_top / a.n_tokens,
           "top_n_overlap": overlap, "passed": top in expected}
    return {"connector": conn, "end_to_end": e2e,
            "passed": bool(conn["passed"] is not False and e2e["passed"])}


# --- one example ------------------------------------------------------------------------------


def run_example(lm: LoadedModel, ex: Example, cfg: dict[str, Any], ex_dir: Path,
                root: Path) -> dict[str, Any]:
    an = cfg["analysis"]
    a = lm.adapter
    info: dict[str, Any] = ex.provenance() | {f: ex.step2.get(f) for f in (
        "step2_clean_parsed", "step2_corrupted_parsed", "step2_m_clean", "step2_m_corrupted")}
    flags: list[str] = []
    for tag in ("clean", "corrupted"):
        p = root / info[f"{tag}_image"]
        if not p.exists():
            raise FileNotFoundError(f"missing image {p}")
        if info[f"{tag}_image_sha256"] and _sha(p) != info[f"{tag}_image_sha256"]:
            flags.append(f"{tag}_image_sha256_mismatch")
    info["chat_prompt"] = chat_prompt(lm, ex.clean, root)
    enc_c = encode_item(lm, ex.clean, root)
    enc_x = encode_item(lm, ex.corrupted, root)
    problems = check_pair_alignment(a, enc_c, enc_x, lm.image_token_id)
    info["n_input_tokens"] = int(enc_c["input_ids"].shape[1])
    if problems:
        info |= {"status": "not_aligned", "flags": ";".join(flags + ["not_aligned"]),
                 "alignment_problems": " | ".join(problems)}
        log.warning("%s: not aligned, skipped: %s", ex.example_id, problems)
        return info

    def fwd(enc):
        return forward_margin(lm, enc)

    module = a.get_module(lm.model)
    t0 = time.perf_counter()
    res = run_atp(fwd, module, enc_c, enc_x)
    scores = res.scores.numpy().astype(np.float64)
    delta = res.delta
    info |= {"m_clean": res.m_clean, "m_corr": res.m_corr, "delta_m": delta,
             "atp_sum": float(scores.sum()), "grad_norm_total": float(res.grad.norm()),
             "atp_seconds": time.perf_counter() - t0}
    if abs(delta) < an["min_delta"]:
        flags.append("low_separation")
        log.warning("%s: |delta_m| = %.3f < min_delta %.3f: recovery fractions are NaN",
                    ex.example_id, abs(delta), an["min_delta"])
    if delta < 0:
        flags.append("corrupted_favoured")

    # Consistency with the Step 2 scoring path (generate + first-step logits)
    if an["check_generate"]:
        for tag, enc, m in (("clean", enc_c, res.m_clean), ("corr", enc_x, res.m_corr)):
            g = generate_margin(lm, enc)
            info[f"gen_m_{tag}"] = g["margin"]
            info[f"gen_raw_{tag}"] = g["raw_output"]
            if abs(g["margin"] - m) > an["consistency_tol"] * max(1.0, abs(m)):
                flags.append(f"forward_vs_generate_margin_{tag}")
                log.warning("%s: forward margin %.4f vs generate margin %.4f (%s)",
                            ex.example_id, m, g["margin"], tag)
    for tag, s2 in (("clean", info.get("step2_m_clean")), ("corr", info.get("step2_m_corrupted"))):
        m = res.m_clean if tag == "clean" else res.m_corr
        if s2 is not None and not (isinstance(s2, float) and math.isnan(s2)):
            info[f"step2_minus_step3_m_{tag}"] = s2 - m

    # Actual activation patching
    t0 = time.perf_counter()
    patch_rows = run_interventions(fwd, module, enc_x, res.v_clean, scores, res.m_clean,
                                   res.m_corr, an["min_delta"], an["patching"])
    info["patch_seconds"] = time.perf_counter() - t0
    full = next(r for r in patch_rows if r["kind"] == "all")
    info["full_patch_m"] = full["m_patched"]
    if abs(full["m_patched"] - res.m_clean) > an["full_patch_tol"] * max(1.0, abs(res.m_clean)):
        flags.append("full_patch_mismatch")
        log.warning("%s: patching all tokens gives %.4f, clean margin is %.4f",
                    ex.example_id, full["m_patched"], res.m_clean)
    info["atp_vs_full_patch_error"] = info["atp_sum"] - full["patch_effect"]

    # Per-token table
    order = ranking(scores, delta)
    rank = np.empty_like(order)
    rank[order] = np.arange(1, len(order) + 1)
    abs_rank = np.empty_like(order)
    abs_rank[np.argsort(-np.abs(scores), kind="stable")] = np.arange(1, len(order) + 1)
    pair = ex.pair
    cov = None
    if viz.boxes_usable(pair, ex.clean_side):
        cov = viz.rationale_coverage(pair[f"rationale_boxes_{ex.clean_side}"], a)
        s = -1.0 if delta < 0 else 1.0
        pos = np.clip(s * scores, 0, None)
        info["rationale_area_frac"] = float(cov.mean())
        info["pos_attr_in_rationale_frac"] = float((pos * cov).sum() / pos.sum()) \
            if pos.sum() > 0 else float("nan")
    tok = pd.DataFrame({
        "example_id": ex.example_id, "token": np.arange(a.n_tokens),
        "row": [a.token_cell(i)[0] for i in range(a.n_tokens)],
        "col": [a.token_cell(i)[1] for i in range(a.n_tokens)],
        "atp_score": scores, "rank": rank, "abs_rank": abs_rank,
        "diff_norm": res.diff_norm.numpy(), "grad_norm": res.grad_norm.numpy(),
        "rationale_coverage": cov if cov is not None else np.nan,
    })
    patch = pd.DataFrame(patch_rows)
    patch.insert(0, "example_id", ex.example_id)
    patch["tokens"] = patch["tokens"].map(lambda t: " ".join(map(str, t)) if len(t) <= 32
                                          else f"{len(t)} tokens")
    tok.to_csv(ex_dir / "token_attributions.csv", index=False)
    patch.to_csv(ex_dir / "patching.csv", index=False)
    if an["save_activations"]:
        np.savez_compressed(ex_dir / "activations.npz",
                            v_clean=res.v_clean.float().cpu().numpy().astype(np.float16),
                            v_corr=res.v_corr.float().cpu().numpy().astype(np.float16),
                            grad=res.grad.cpu().numpy().astype(np.float32),
                            atp_scores=scores)
    info |= {"status": "ok", "flags": ";".join(flags)}
    if an["figures"]:
        try:
            viz.plot_example(ex_dir, root, info, pair, a, scores, order, res.diff_norm.numpy())
            viz.plot_ranked_tokens(ex_dir, info, a, scores)
            viz.plot_patching(ex_dir, info, patch)
        except Exception as e:  # a figure must not lose the numbers
            log.warning("%s: figure failed: %s: %s", ex.example_id, type(e).__name__, e)
    del res, enc_c, enc_x
    return info


# --- the run ----------------------------------------------------------------------------------


def _collect(run_dir: Path, ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    infos, toks, patches = [], [], []
    for eid in ids:
        d = run_dir / "examples" / eid
        if (d / "summary.json").exists():
            infos.append(json.loads((d / "summary.json").read_text(encoding="utf-8")))
        if (d / "token_attributions.csv").exists():
            toks.append(pd.read_csv(d / "token_attributions.csv"))
        if (d / "patching.csv").exists():
            patches.append(pd.read_csv(d / "patching.csv"))
    ex = pd.DataFrame(infos)
    return (ex, pd.concat(toks) if toks else pd.DataFrame(),
            pd.concat(patches) if patches else pd.DataFrame())


def run_whitebox(config_path: Path, resume: bool = False, max_examples: int | None = None,
                 device: str | None = None, results_root: Path = RESULTS_DIR,
                 root: Path = ROOT, echo: bool = True) -> dict[str, Any]:
    started = _now()
    cfg = load_config(config_path)
    if device:
        cfg["model_overrides"]["device"] = device
    run_dir = Path(results_root) / cfg["run_id"]
    if run_dir.exists() and not resume:
        raise FileExistsError(f"{run_dir} exists: pass --resume to continue it, or change run_id")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "examples").mkdir(exist_ok=True)
    _setup_logging(run_dir, echo)
    status, counts, provenance, probe = "failed", {}, {}, None
    try:
        log.info("white-box run %s (config %s, resume=%s)", cfg["run_id"], config_path, resume)
        pairs = load_pairs(root / cfg["dataset"])
        from benchmark.run import load_model_config
        model_id = load_model_config(cfg["model"])["model_id"]
        examples, table = select_examples(pairs, cfg["selection"], cfg["prompt_id"], model_id,
                                          root)
        if max_examples is not None:
            examples = examples[:max_examples]
            keep = {e.example_id for e in examples}
            table.loc[table["selected"] & ~table["example_id"].isin(keep), "reason"] = \
                "cut by --max-examples"
            table["selected"] = table["example_id"].isin(keep)
        table.to_csv(run_dir / "selection.csv", index=False)
        log.info("%d examples selected", len(examples))

        with warnings.catch_warnings():
            warnings.simplefilter("default")
            lm = load_model(cfg["model"], cfg["model_overrides"])
        provenance = lm.provenance()
        log.info("model %s on %s (%s), adapter %s (%dx%d tokens at %s), loaded in %.0fs",
                 lm.cfg["model_id"], lm.device, lm.dtype_name, lm.adapter.name, lm.adapter.rows,
                 lm.adapter.cols, lm.adapter.module_path, lm.load_seconds)
        probe = localisation_probe(lm)
        log.info("localisation probe: %s", probe)
        if not probe["passed"]:
            log.warning("localisation probe FAILED: token -> cell mapping may be wrong; spatial "
                        "maps and rationale-box statistics are not trustworthy")

        done = skipped = failed = 0
        for k, ex in enumerate(examples, 1):
            ex_dir = run_dir / "examples" / ex.example_id
            ex_dir.mkdir(exist_ok=True)
            if (ex_dir / "done.json").exists():
                skipped += 1
                continue
            log.info("[%d/%d] %s (%s)", k, len(examples), ex.example_id, ex.category)
            try:
                info = run_example(lm, ex, cfg, ex_dir, root)
            except Exception as e:
                failed += 1
                log.exception("%s failed", ex.example_id)
                info = ex.provenance() | {"status": "error", "error": f"{type(e).__name__}: {e}"}
            _write_json(ex_dir / "summary.json", info)
            if info.get("status") in ("ok", "not_aligned"):
                _write_json(ex_dir / "done.json", {"finished_at": _now()})
                done += 1
                if info.get("status") == "ok":
                    log.info("  m_clean %+.3f  m_corr %+.3f  delta %+.3f  AtP sum %+.3f  "
                             "full patch effect %+.3f  flags [%s]", info["m_clean"],
                             info["m_corr"], info["delta_m"], info["atp_sum"],
                             info["full_patch_m"] - info["m_corr"], info["flags"])
            gc.collect()
            if lm.device == "cuda":
                torch.cuda.empty_cache()
        counts = {"selected": len(examples), "run": done, "skipped_done": skipped,
                  "errors": failed}

        ex_df, tok_df, patch_df = _collect(run_dir, [e.example_id for e in examples])
        ex_df.to_csv(run_dir / "examples.csv", index=False)
        tok_df.to_csv(run_dir / "token_attributions.csv", index=False)
        patch_df.to_csv(run_dir / "patching.csv", index=False)
        if cfg["analysis"]["figures"] and not ex_df.empty and "status" in ex_df:
            viz.plot_aggregate(run_dir / "figures", ex_df, patch_df)
        status = "ok" if failed == 0 else "partial"
        log.info("finished: %s", counts)
    finally:
        with (run_dir / "runs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "run_id": cfg["run_id"], "status": status, "started_at": started,
                "finished_at": _now(), "resume": resume, "max_examples": max_examples,
                "config": cfg, "model": provenance, "localisation_probe": probe,
                "versions": _package_versions() | {
                    "torch": torch.__version__,
                    "transformers": __import__("transformers").__version__},
                "git": _git(), "counts": counts,
            }, ensure_ascii=False, default=_json_default) + "\n")
        _teardown_logging()
    return {"run_id": cfg["run_id"], "run_dir": run_dir, "counts": counts, "status": status}
