"""Run a white-box experiment from a config (configs/whitebox/<name>.yaml).

Everything goes to results/whitebox/<run_id>/ (gitignored, like Step 2's results/<run_id>/):

    runs.jsonl                one line per invocation: config, model/processor provenance,
                              library versions, git commit, localisation probe, status, counts
    whitebox.log              the log of every invocation (warnings included)
    selection.csv             every candidate example, its Step 2 behaviour, selected or why not
    examples.csv              one row per selected example: provenance, baseline margins,
                              consistency check with the Step 2 scoring path, flags, status
    token_attributions.csv    contrastive mode: one row per example x visual token: AtP score,
                              rank, grid cell, ||V_clean - V_corr||, ||grad||, box coverage
    patching.csv              contrastive mode: one row per example x intervention: tokens,
                              predicted and actual effect, recovery
    single_image_tokens.csv   single-image mode: example x image (matching / other) x token:
                              support score vs a grey image, rank, cell, own-box coverage
    single_image_patching.csv single-image mode: example x image x intervention (tokens greyed
                              out): predicted and actual effect, fraction of image effect removed
    summary.csv               dataset-level metrics with 95% intervals (summary.py)
    timing.json               seconds per example, total hours, peak GPU memory
    figures/                  aggregate figures (summary.png: the whole dataset on one page)
    examples/<example_id>/    summary.json, the per-example CSVs, activations.npz (optional),
                              figures; done.json when finished

Modes (analysis.modes): "contrastive" (other image <- matching image tokens, same statement) and
"single_image" (each image <- grey-image tokens, same statement; independent of the other image).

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
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from benchmark.dataset import load_pairs
from benchmark.items import BLANK, Item
from benchmark.run import _git, _package_versions
from interpretability import summary, viz
from interpretability.adapters import (
    VisualAdapter,
    VisualHook,
    check_pair_alignment,
    connector_mapping_check,
)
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
ANALYSIS_DEFAULTS = {"modes": ["contrastive", "single_image"], "min_delta": 1.0,
                     "save_activations": False, "check_generate": True, "figures": True,
                     "example_figures": None, "full_patch_tol": 0.05, "consistency_tol": 0.05,
                     "patching": {}}

MAX_TOKEN_TABLE = 100  # runs with more examples keep their token tables per example only

log = logging.getLogger("whitebox")


# --- config & bookkeeping ---------------------------------------------------------------------


def load_config(path: Path, model: str | None = None) -> dict[str, Any]:
    """A white-box config. `model` (the --model option) replaces the config's model; "{model}"
    in run_id and selection.step2_run "auto:full" / "auto:pilot" (the run_id of that model's
    Step 2 experiment config) make one config serve every model."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if model:
        if "{model}" not in str(cfg.get("run_id")):
            raise ValueError(f"{path}: --model needs a run_id containing {{model}}")
        cfg["model"] = model
    if not cfg.get("model"):
        raise ValueError(f"{path}: no model (pass --model <configs/models name>)")
    for key in ("model", "dataset", "selection"):
        if key not in cfg:
            raise ValueError(f"{path}: missing {key!r}")
    cfg["run_id"] = str(cfg.get("run_id") or path.stem).replace("{model}", cfg["model"])
    step2 = str(cfg["selection"].get("step2_run") or "")
    if step2.startswith("auto:"):
        prefix = {"full": "full", "pilot": "pilot_full"}[step2.removeprefix("auto:")]
        exp = ROOT / f"configs/experiments/{prefix}_{cfg['model']}.yaml"
        run_id = yaml.safe_load(exp.read_text(encoding="utf-8"))["run_id"]
        cfg["selection"]["step2_run"] = f"results/{run_id}"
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
    a = a.for_inputs(enc)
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

ROLE_ITEM = {"matching": "clean", "other": "corrupted"}  # single-image role -> Example attribute


def _concentration(scores: np.ndarray, share: float = 0.5) -> float:
    """Fraction of the tokens needed to hold `share` of sum |score| (small = localised)."""
    a = np.sort(np.abs(scores))[::-1]
    if a.sum() <= 0:
        return float("nan")
    k = int(np.searchsorted(np.cumsum(a) / a.sum(), share) + 1)
    return k / len(a)


def _ranks(scores: np.ndarray, delta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = ranking(scores, delta)
    rank = np.empty_like(order)
    rank[order] = np.arange(1, len(order) + 1)
    abs_rank = np.empty_like(order)
    abs_rank[np.argsort(-np.abs(scores), kind="stable")] = np.arange(1, len(order) + 1)
    return order, rank, abs_rank


def _box_stats(pair: dict, side: str, a, oriented: np.ndarray) -> tuple[Any, float, float]:
    """(per-token coverage or None, box area fraction, share of the positive oriented score
    inside the boxes of image `side`); NaNs when the boxes are not usable."""
    if not viz.boxes_usable(pair, side):
        return None, float("nan"), float("nan")
    cov = viz.rationale_coverage(pair[f"rationale_boxes_{side}"], a)
    pos = np.clip(oriented, 0, None)
    frac = float((pos * cov).sum() / pos.sum()) if pos.sum() > 0 else float("nan")
    return cov, float(cov.mean()), frac


def _patch_frame(rows: list[dict], example_id: str, **cols) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df.insert(0, "example_id", example_id)
    for i, (k, v) in enumerate(cols.items(), 1):
        df.insert(i, k, v)
    df["tokens"] = df["tokens"].map(lambda t: " ".join(map(str, t)) if len(t) <= 32
                                    else f"{len(t)} tokens")
    return df


def grey_item(item: Item) -> Item:
    """The item with its image replaced by a grey image of the same size (as Step 2's blank
    condition: benchmark.backends.hf.GREY, meta blank_like), same text."""
    return Item(item_id="grey|" + item.item_id, condition="blank", prompt_id=item.prompt_id,
                pair_id=item.pair_id, role=item.role, images=[BLANK], text=item.text, gold="F",
                answer_set=list(item.answer_set), meta={"blank_like": item.images[0]})


def text_only_item(item: Item) -> Item:
    return Item(item_id="text|" + item.item_id, condition="text_only", prompt_id=item.prompt_id,
                pair_id=item.pair_id, role=item.role, images=[], text=item.text, gold="F",
                answer_set=list(item.answer_set), meta={})


def run_contrastive(lm, fwd, module, ex: Example, enc_c, enc_x, an, info, flags, ex_dir: Path
                    ) -> dict[str, Any] | None:
    """AtP + activation patching, corrupted (other image) <- clean (matching image) tokens."""
    a = lm.adapter.for_inputs(enc_x)
    t0 = time.perf_counter()
    res = run_atp(fwd, module, enc_c, enc_x)
    scores = res.scores.numpy().astype(np.float64)
    delta = res.delta
    info |= {"m_clean": res.m_clean, "m_corr": res.m_corr, "delta_m": delta,
             "atp_sum": float(scores.sum()), "grad_norm_total": float(res.grad.norm()),
             "atp_seconds": time.perf_counter() - t0, "n50_frac": _concentration(scores)}
    if abs(delta) < an["min_delta"]:
        flags.append("low_separation")
        log.warning("%s: |delta_m| = %.3f < min_delta %.3f: recovery fractions are NaN",
                    ex.example_id, abs(delta), an["min_delta"])
    if delta < 0:
        flags.append("corrupted_favoured")
    for tag, s2 in (("clean", info.get("step2_m_clean")), ("corr", info.get("step2_m_corrupted"))):
        m = res.m_clean if tag == "clean" else res.m_corr
        if s2 is not None and not (isinstance(s2, float) and math.isnan(s2)):
            info[f"step2_minus_step3_m_{tag}"] = s2 - m

    t0 = time.perf_counter()
    rows = run_interventions(fwd, module, enc_x, res.v_clean, scores, res.m_clean, res.m_corr,
                             an["min_delta"], an["patching"], key=ex.example_id)
    info["patch_seconds"] = time.perf_counter() - t0
    full = next(r for r in rows if r["kind"] == "all")
    info["full_patch_m"] = full["m_patched"]
    if abs(full["m_patched"] - res.m_clean) > an["full_patch_tol"] * max(1.0, abs(res.m_clean)):
        flags.append("full_patch_mismatch")
        log.warning("%s: patching all tokens gives %.4f, clean margin is %.4f",
                    ex.example_id, full["m_patched"], res.m_clean)
    info["atp_vs_full_patch_error"] = info["atp_sum"] - full["patch_effect"]

    order, rank, abs_rank = _ranks(scores, delta)
    s = -1.0 if delta < 0 else 1.0
    cov, area, frac = _box_stats(ex.pair, ex.clean_side, a, s * scores)
    info |= {"rationale_area_frac": area, "pos_attr_in_rationale_frac": frac}
    tok = pd.DataFrame({
        "example_id": ex.example_id, "token": np.arange(a.n_tokens),
        "row": [a.token_cell(i)[0] for i in range(a.n_tokens)],
        "col": [a.token_cell(i)[1] for i in range(a.n_tokens)],
        "atp_score": scores, "rank": rank, "abs_rank": abs_rank,
        "diff_norm": res.diff_norm.numpy(), "grad_norm": res.grad_norm.numpy(),
        "rationale_coverage": cov if cov is not None else np.nan,
    })
    patch = _patch_frame(rows, ex.example_id)
    tok.to_csv(ex_dir / "token_attributions.csv", index=False)
    patch.to_csv(ex_dir / "patching.csv", index=False)
    arrays = {"v_clean": res.v_clean.float().cpu().numpy().astype(np.float16),
              "v_corr": res.v_corr.float().cpu().numpy().astype(np.float16),
              "grad": res.grad.cpu().numpy().astype(np.float32), "atp_scores": scores}
    return {"scores": scores, "order": order, "patch": patch, "arrays": arrays}


def run_single_image(lm, fwd, module, ex: Example, role: str, enc_img, an, info, flags,
                     root: Path) -> dict[str, Any] | None:
    """Single-image AtP + ablation patching for one image (role "matching" or "other") with the
    example's statement, against a grey image of the same size.

    Base run = the real image (the decision we explain), source = grey-image tokens. run_atp's
    scores are then the predicted change of m when token i is greyed out (A_abl); the reported
    support score is S_i = -A_abl = g_img,i . (V_img,i - V_grey,i): the first-order
    contribution of this token's image content, relative to grey, to m. The same interventions
    as the contrastive mode replace real tokens by grey ones (ablation); 'recovery' there is the
    fraction of the image effect (m_image - m_grey) removed."""
    a = lm.adapter.for_inputs(enc_img)
    item = getattr(ex, ROLE_ITEM[role])
    p = f"si_{role}_"
    enc_g = encode_item(lm, grey_item(item), root)
    problems = check_pair_alignment(a, enc_img, enc_g, lm.image_token_id)
    if problems:
        flags.append(f"{p}not_aligned")
        info[f"{p}alignment_problems"] = " | ".join(problems)
        log.warning("%s %s: grey reference not aligned, skipped: %s", ex.example_id, role,
                    problems)
        return None
    res = run_atp(fwd, module, enc_g, enc_img)   # "clean" = grey source, "corr" = real image
    a_abl = res.scores.numpy().astype(np.float64)
    support = -a_abl
    m_img, m_grey = res.m_corr, res.m_clean
    effect = m_img - m_grey
    rows = run_interventions(fwd, module, enc_img, res.v_clean, a_abl, m_grey, m_img,
                             an["min_delta"], an["patching"], key=f"{ex.example_id}|{role}")
    full = next(r for r in rows if r["kind"] == "all")
    if abs(full["m_patched"] - m_grey) > an["full_patch_tol"] * max(1.0, abs(m_grey)):
        flags.append(f"{p}full_ablation_mismatch")
    if abs(effect) < an["min_delta"]:
        flags.append(f"{p}small_image_effect")
    order, rank, abs_rank = _ranks(a_abl, m_grey - m_img)
    side = ex.clean_side if role == "matching" else ex.corrupted_side
    cov, area, frac = _box_stats(ex.pair, side, a, np.sign(effect or 1.0) * support)
    info |= {f"{p}image": item.images[0], f"{p}item_id": item.item_id,
             f"{p}m_image": m_img, f"{p}m_grey": m_grey, f"{p}image_effect": effect,
             f"{p}support_sum": float(support.sum()), f"{p}full_ablation_m": full["m_patched"],
             f"{p}n50_frac": _concentration(support), f"{p}own_box_area_frac": area,
             f"{p}evidence_in_own_boxes_frac": frac}
    tok = pd.DataFrame({
        "example_id": ex.example_id, "image_role": role, "image": item.images[0],
        "token": np.arange(a.n_tokens),
        "row": [a.token_cell(i)[0] for i in range(a.n_tokens)],
        "col": [a.token_cell(i)[1] for i in range(a.n_tokens)],
        "support_score": support, "rank": rank, "abs_rank": abs_rank,
        "diff_norm": res.diff_norm.numpy(), "grad_norm": res.grad_norm.numpy(),
        "own_box_coverage": cov if cov is not None else np.nan,
    })
    patch = _patch_frame(rows, ex.example_id, image_role=role, image=item.images[0])
    patch = patch.rename(columns={"m_patched": "m_ablated", "recovery": "evidence_removed_frac",
                                  "predicted_recovery": "predicted_evidence_removed_frac"})
    arrays = {f"{role}_v_image": res.v_corr.float().cpu().numpy().astype(np.float16),
              f"{role}_v_grey": res.v_clean.float().cpu().numpy().astype(np.float16),
              f"{role}_grad": res.grad.cpu().numpy().astype(np.float32),
              f"{role}_support": support}
    return {"support": support, "order": order, "patch": patch, "tok": tok, "m_image": m_img,
            "m_grey": m_grey, "effect": effect, "side": side, "arrays": arrays, "adapter": a}


def run_example(lm: LoadedModel, ex: Example, cfg: dict[str, Any], ex_dir: Path,
                root: Path, figures: bool = True) -> dict[str, Any]:
    an = cfg["analysis"]
    modes = an["modes"]
    info: dict[str, Any] = ex.provenance() | {f: ex.step2.get(f) for f in (
        "step2_clean_parsed", "step2_corrupted_parsed", "step2_m_clean", "step2_m_corrupted",
        "step2_m_blank", "step2_m_text_only")}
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
    info["n_input_tokens"] = int(enc_c["input_ids"].shape[1])
    a = lm.adapter.for_inputs(enc_c)
    info["grid_matching"] = f"{a.rows}x{a.cols}"

    def fwd(enc):
        return forward_margin(lm, enc)

    module = a.get_module(lm.model)
    arrays: dict[str, np.ndarray] = {}

    # Language prior: the statement without any image (as Step 2's text_only condition)
    with torch.no_grad():
        info["m_text_only"] = float(fwd(encode_item(lm, text_only_item(ex.clean), root)))

    # Consistency with the Step 2 scoring path (generate + first-step logits)
    if an["check_generate"]:
        for tag, enc in (("clean", enc_c), ("corr", enc_x)):
            g = generate_margin(lm, enc)
            info[f"gen_m_{tag}"] = g["margin"]
            info[f"gen_raw_{tag}"] = g["raw_output"]

    contrastive = None
    if "contrastive" in modes:
        problems = check_pair_alignment(a, enc_c, enc_x, lm.image_token_id)
        if problems:
            flags.append("not_aligned")
            info["alignment_problems"] = " | ".join(problems)
            log.warning("%s: clean/corrupted not aligned, contrastive skipped: %s",
                        ex.example_id, problems)
        else:
            contrastive = run_contrastive(lm, fwd, module, ex, enc_c, enc_x, an, info, flags,
                                          ex_dir)
            arrays |= contrastive["arrays"]

    single: dict[str, dict] = {}
    if "single_image" in modes:
        for role, enc in (("matching", enc_c), ("other", enc_x)):
            r = run_single_image(lm, fwd, module, ex, role, enc, an, info, flags, root)
            if r is not None:
                single[role] = r
                arrays |= r["arrays"]
        if single:
            pd.concat([r["tok"] for r in single.values()]).to_csv(
                ex_dir / "single_image_tokens.csv", index=False)
            pd.concat([r["patch"] for r in single.values()]).to_csv(
                ex_dir / "single_image_patching.csv", index=False)

    # Forward margins vs the generate path (Step 2 scoring)
    if an["check_generate"]:
        for tag, key in (("clean", "m_clean"), ("corr", "m_corr")):
            m = info.get(key, info.get("si_matching_m_image" if tag == "clean"
                                       else "si_other_m_image"))
            g = info[f"gen_m_{tag}"]
            if m is not None and abs(g - m) > an["consistency_tol"] * max(1.0, abs(m)):
                flags.append(f"forward_vs_generate_margin_{tag}")
                log.warning("%s: forward margin %.4f vs generate margin %.4f (%s)",
                            ex.example_id, m, g, tag)

    if an["save_activations"] and arrays:
        np.savez_compressed(ex_dir / "activations.npz", **arrays)
    ran = contrastive is not None or bool(single)
    info |= {"status": "ok" if ran else "not_aligned", "flags": ";".join(flags)}
    if figures and ran:
        try:
            if contrastive is not None:
                viz.plot_contrastive(ex_dir, root, info, ex.pair, a, contrastive["scores"],
                                     contrastive["order"], contrastive["patch"])
            if single:
                viz.plot_single_image(ex_dir, root, info, ex.pair, a, single)
        except Exception as e:  # a figure must not lose the numbers
            log.exception("%s: figure failed: %s: %s", ex.example_id, type(e).__name__, e)
    del enc_c, enc_x, contrastive, single
    return info


# --- the run ----------------------------------------------------------------------------------


def _collect(run_dir: Path, ids: list[str]) -> dict[str, pd.DataFrame]:
    files = {"tokens": "token_attributions.csv", "patching": "patching.csv",
             "si_tokens": "single_image_tokens.csv", "si_patching": "single_image_patching.csv"}
    infos, parts = [], {k: [] for k in files}
    for eid in ids:
        d = run_dir / "examples" / eid
        if (d / "summary.json").exists():
            infos.append(json.loads((d / "summary.json").read_text(encoding="utf-8")))
        for k, name in files.items():
            if (d / name).exists():
                parts[k].append(pd.read_csv(d / name))
    out = {"examples": pd.DataFrame(infos)}
    out |= {k: pd.concat(v) if v else pd.DataFrame() for k, v in parts.items()}
    return out


def write_tables(run_dir: Path, ids: list[str] | None = None, figures: bool = True
                 ) -> list[Path]:
    """Rebuild the run-level tables, summary.csv, timing.json and aggregate figures from the
    per-example files (no model needed; also works on a run that was cut short)."""
    run_dir = Path(run_dir)
    if ids is None:
        ids = sorted(d.name for d in (run_dir / "examples").iterdir() if d.is_dir())
    t = _collect(run_dir, ids)
    ex = t["examples"]
    if ex.empty:
        return []
    for key, name in (("tokens", "token_attributions.csv"), ("patching", "patching.csv"),
                      ("si_tokens", "single_image_tokens.csv"),
                      ("si_patching", "single_image_patching.csv")):
        if key.endswith("tokens") and len(ids) > MAX_TOKEN_TABLE:
            continue  # hundreds of MB: kept per example only
        if not t[key].empty:
            t[key].to_csv(run_dir / name, index=False)
    ex.to_csv(run_dir / "examples.csv", index=False)
    if "status" not in ex or not (ex["status"] == "ok").any():
        return []
    df, metrics = summary.per_example(ex, t["patching"], t["si_patching"])
    ex = ex.merge(df[["example_id", "category"]].rename(
        columns={"category": "margin_category"}), on="example_id", how="left")
    ex.to_csv(run_dir / "examples.csv", index=False)
    table = summary.summarize(df, metrics)
    table.to_csv(run_dir / "summary.csv", index=False)
    runs = run_dir / "runs.jsonl"
    lines = runs.read_text(encoding="utf-8").splitlines() if runs.exists() else []
    load = [r["model"]["load_seconds"] for r in map(json.loads, lines) if r.get("model")]
    n_iv = int(t["patching"].groupby("example_id").size().median()) \
        if not t["patching"].empty else 0
    _write_json(run_dir / "timing.json", summary.timing(ex, n_iv, load[-1] if load else None))
    if not figures:
        return []
    cat = ex["category"].where(ex["category"] != "unknown", ex["margin_category"])
    return [viz.plot_summary(run_dir / "figures", df, table, run_dir.name),
            *viz.plot_aggregate(run_dir / "figures", ex.assign(category=cat), t["patching"],
                                t["si_patching"])]


def render_figures(run_dir: Path, root: Path = ROOT) -> list[Path]:
    """Redraw every figure of a finished run from its saved CSV/JSON files (no model needed):
    the grid comes from runs.jsonl, the pairs (for images and boxes) from the run's dataset."""
    run_dir = Path(run_dir)
    runs = [json.loads(line) for line in (run_dir / "runs.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    last = next(r for r in reversed(runs) if r.get("model"))
    ad = last["model"]["adapter"]
    base = VisualAdapter(ad["name"], ad["module"], ad["rows"], ad["cols"], ad.get("notes", ""),
                         merge=ad.get("merge", 0))

    def grid_of(tok):  # the grid differs between images for Qwen
        return replace(base, rows=int(tok["row"].max()) + 1, cols=int(tok["col"].max()) + 1)

    pairs = {p["pair_id"]: p for p in load_pairs(root / last["config"]["dataset"])}
    ids = sorted(d.name for d in (run_dir / "examples").iterdir() if d.is_dir())
    paths: list[Path] = []
    for eid in ids:
        d = run_dir / "examples" / eid
        if not (d / "summary.json").exists():
            continue
        info = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        if info.get("status") != "ok":
            continue
        pair = pairs[info["pair_id"]]
        if (d / "token_attributions.csv").exists() and "delta_m" in info:
            tok = pd.read_csv(d / "token_attributions.csv").sort_values("token")
            scores = tok["atp_score"].to_numpy()
            paths += viz.plot_contrastive(d, root, info, pair, grid_of(tok), scores,
                                          ranking(scores, info["delta_m"]),
                                          pd.read_csv(d / "patching.csv"))
        if (d / "single_image_tokens.csv").exists():
            tok = pd.read_csv(d / "single_image_tokens.csv")
            pat = pd.read_csv(d / "single_image_patching.csv")
            single = {}
            for role, g in tok.groupby("image_role"):
                g = g.sort_values("token")
                p = f"si_{role}_"
                support = g["support_score"].to_numpy()
                m_img, m_grey = info[f"{p}m_image"], info[f"{p}m_grey"]
                single[role] = {"support": support, "adapter": grid_of(g),
                                "order": ranking(-support, m_grey - m_img),
                                "patch": pat[pat["image_role"] == role], "m_image": m_img,
                                "m_grey": m_grey, "effect": m_img - m_grey,
                                "side": info["direction"] if role == "matching"
                                else ("B" if info["direction"] == "A" else "A")}
            single = {r: single[r] for r in ("matching", "other") if r in single}
            paths += viz.plot_single_image(d, root, info, pair, base, single)
    return paths + write_tables(run_dir, ids)


def run_whitebox(config_path: Path, resume: bool = False, max_examples: int | None = None,
                 device: str | None = None, model: str | None = None,
                 results_root: Path = RESULTS_DIR,
                 root: Path = ROOT, echo: bool = True) -> dict[str, Any]:
    started = _now()
    cfg = load_config(config_path, model)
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
        log.info("model %s on %s (%s), adapter %s at %s, loaded in %.0fs",
                 lm.cfg["model_id"], lm.device, lm.dtype_name, lm.adapter.name,
                 lm.adapter.module_path, lm.load_seconds)
        probe = localisation_probe(lm)
        log.info("localisation probe: %s", probe)
        if not probe["passed"]:
            log.warning("localisation probe FAILED: token -> cell mapping may be wrong; spatial "
                        "maps and rationale-box statistics are not trustworthy")

        n_fig = cfg["analysis"]["example_figures"]
        n_fig = len(examples) if n_fig is None else min(int(n_fig), len(examples))
        drawn = set(np.linspace(0, len(examples) - 1, n_fig).round().astype(int).tolist()) \
            if cfg["analysis"]["figures"] and n_fig else set()
        times: list[float] = []
        done = skipped = failed = 0
        for k, ex in enumerate(examples, 1):
            ex_dir = run_dir / "examples" / ex.example_id
            ex_dir.mkdir(exist_ok=True)
            if (ex_dir / "done.json").exists():
                skipped += 1
                continue
            log.info("[%d/%d] %s (%s)", k, len(examples), ex.example_id, ex.category)
            t0 = time.perf_counter()
            try:
                info = run_example(lm, ex, cfg, ex_dir, root, (k - 1) in drawn)
                info["seconds"] = time.perf_counter() - t0
                if lm.device == "cuda":
                    info["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
                times.append(info["seconds"])
                if len(times) in (1, 10) or len(times) % 50 == 0:
                    log.info("  timing: %.1f s per example, about %.1f h left", np.mean(times),
                             np.mean(times) * (len(examples) - k) / 3600)
            except Exception as e:
                failed += 1
                log.exception("%s failed", ex.example_id)
                info = ex.provenance() | {"status": "error", "error": f"{type(e).__name__}: {e}"}
            _write_json(ex_dir / "summary.json", info)
            if info.get("status") in ("ok", "not_aligned"):
                _write_json(ex_dir / "done.json", {"finished_at": _now()})
                done += 1
                if "delta_m" in info:
                    log.info("  contrastive: m_clean %+.3f  m_corr %+.3f  delta %+.3f  AtP sum "
                             "%+.3f  full patch effect %+.3f", info["m_clean"], info["m_corr"],
                             info["delta_m"], info["atp_sum"],
                             info["full_patch_m"] - info["m_corr"])
                for role in ("matching", "other"):
                    if f"si_{role}_m_image" in info:
                        log.info("  single image (%s): m_image %+.3f  m_grey %+.3f  support sum "
                                 "%+.3f  full ablation %+.3f", role, info[f"si_{role}_m_image"],
                                 info[f"si_{role}_m_grey"], info[f"si_{role}_support_sum"],
                                 info[f"si_{role}_full_ablation_m"])
                log.info("  flags [%s]", info.get("flags", ""))
            gc.collect()
            if lm.device == "cuda":
                torch.cuda.empty_cache()
        counts = {"selected": len(examples), "run": done, "skipped_done": skipped,
                  "errors": failed}

        try:
            write_tables(run_dir, [e.example_id for e in examples], cfg["analysis"]["figures"])
        except Exception as e:  # the per-example results are safe: rebuild with --summary
            log.exception("run-level tables or figures failed: %s", e)
        status = "ok" if failed == 0 else "partial"
        log.info("finished: %s", counts)
        if (run_dir / "summary.csv").exists():
            for line in summary.headline(pd.read_csv(run_dir / "summary.csv")):
                log.info("  %s", line)
            log.info("timing: %s", json.loads((run_dir / "timing.json").read_text()))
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
