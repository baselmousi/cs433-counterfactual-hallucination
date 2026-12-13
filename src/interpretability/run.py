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
    results.csv               the main results (evidence.py), behind figures/results.png
    figures/                  results.png: the run in plain language; technical/: the rest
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
import time
import warnings
from dataclasses import replace
from datetime import UTC, datetime
from functools import lru_cache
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
from interpretability import evidence, story, summary, viz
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
    encode_blurred,
    encode_item,
    encode_messages,
    forward_margin,
    generate_margin,
    load_model,
)
from interpretability.patching import DEFAULTS as PATCH_DEFAULTS
from interpretability.patching import ranking, run_interventions, run_patch
from interpretability.selection import Example, select_examples
from interpretability.vision import FastVision, PixelVision, Vision

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "whitebox"
ANALYSIS_DEFAULTS = {"modes": ["contrastive", "single_image"], "min_delta": 1.0,
                     "method": "occlusion", "level": "pixels", "reference": "blur",
                     "ig_steps": 5, "regions": 60,
                     "save_activations": False, "check_generate": True, "figures": True,
                     "example_figures": None, "full_patch_tol": 0.05, "consistency_tol": 0.05,
                     "patching": {}}

BF16_STEP = 0.3  # Step 2 margins come from bfloat16 logits: allow for their rounding
MAX_TOKEN_ROWS = 500_000  # larger token tables are kept per example only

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
        # some models have no Step 2 config here: then no Step 2 categories
        cfg["selection"]["step2_run"] = None if not exp.exists() else "results/" + yaml.safe_load(
            exp.read_text(encoding="utf-8"))["run_id"]
    cfg.setdefault("prompt_id", "tf_v1")
    cfg.setdefault("model_overrides", {})
    cfg["analysis"] = ANALYSIS_DEFAULTS | (cfg.get("analysis") or {})
    cfg["analysis"]["patching"] = PATCH_DEFAULTS | (cfg["analysis"].get("patching") or {})
    cfg["config_file"] = str(path)
    return cfg


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _setup_logging(run_dir: Path, echo, name: str = "whitebox.log") -> logging.Handler:
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / name, encoding="utf-8")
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
    x, y = a.centers()
    expected = np.flatnonzero((0.5 <= x) & (x < 0.75) & (y < 0.25)).tolist()
    top = int(diff.argmax())
    frac = float(diff[expected].sum() / diff.sum()) if diff.sum() > 0 else float("nan")
    n_top = len(expected)
    top_set = set(np.argsort(-diff)[:n_top].tolist())
    overlap = len(top_set & set(expected)) / n_top
    e2e = {"expected_tokens": expected, "argmax_token": top,
           "argmax_position": [float(x[top]), float(y[top])],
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


def _box_stats(pair: dict, side: str, a, oriented: np.ndarray, root: Path
               ) -> tuple[Any, float, float]:
    """(per-token coverage or None, box area fraction, share of the positive oriented score
    inside the boxes of image `side`); NaNs when the boxes are not usable."""
    boxes = evidence.boxes(pair, side, root)
    if not boxes:
        return None, float("nan"), float("nan")
    cov = evidence.coverage(boxes, a)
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


@lru_cache(maxsize=64)
def _padding_mask(path: Path, grid: VisualAdapter) -> np.ndarray:
    """Cells of the grid lying wholly in the grey bars (236, 236, 236) that the Batch 1 display
    copies add around an image: blank by construction, so they hold no visual evidence."""
    with Image.open(path) as im:
        x = np.asarray(im.convert("RGB")).astype(int)
    content = np.abs(x - 236).max(-1) > 14
    r = np.flatnonzero(content.mean(1) > 0.02)
    c = np.flatnonzero(content.mean(0) > 0.02)
    out = np.zeros(grid.n_tokens, dtype=bool)
    if not len(r) or not len(c):
        return out
    h, w = content.shape
    for i in range(grid.n_tokens):
        x0, y0, x1, y1 = grid.cell_box(i)
        out[i] = (y1 * h <= r[0] or y0 * h >= r[-1] + 1 or x1 * w <= c[0]
                  or x0 * w >= c[-1] + 1)
    return out


def _padding_stats(mask: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """(share of the image that is padding, share of sum |score| on it); NaN under 3%."""
    total = np.abs(scores).sum()
    if mask.mean() < 0.03 or total <= 0:
        return float("nan"), float("nan")
    return float(mask.mean()), float(np.abs(scores)[mask].sum() / total)


def _attribute(lm, vision: Vision, base: dict, source: dict, an, key: str,
               sign: float | None = None) -> dict[str, Any]:
    """Score the image regions of `base` against `source` (dicts of enc, m, v), then measure
    the effect of patching some of them. Regions are groups of neighbouring tokens."""
    t0 = time.perf_counter()
    grid, region_of = lm.adapter.for_inputs(base["enc"]).regions(an["regions"])

    def pool(x):
        return np.bincount(region_of, weights=x.numpy().astype(np.float64),
                           minlength=grid.n_tokens)

    diff = (source["v"].float() - base["v"].float()).norm(dim=-1)[0].cpu()
    grad_norm = np.full(grid.n_tokens, np.nan)
    arrays = {}
    if an["method"] == "occlusion":  # measured: patch every region on its own
        scores = np.array([run_patch(vision, base["enc"], base["v"], source["v"],
                                     np.flatnonzero(region_of == k)) - base["m"]
                           for k in range(grid.n_tokens)])
    elif an["method"] == "gradient":  # estimated (atp.py)
        res = run_atp(vision, source["enc"], base["enc"], int(an["ig_steps"]),
                      (source["m"], source["v"]), (base["m"], base["v"]))
        scores = pool(res.scores)
        grad_norm = np.sqrt(pool(res.grad_norm**2))
        arrays = {"grad": res.grad.cpu().numpy(), "token_scores": res.scores.numpy()}
    else:
        raise ValueError(f"analysis.method must be occlusion or gradient, got {an['method']!r}")
    delta = source["m"] - base["m"]
    arrays |= {k: v["v"].float().cpu().numpy().astype(np.float16)
               for k, v in (("v_source", source), ("v_base", base))} \
        if an["save_activations"] else {}
    t1 = time.perf_counter()
    rows = run_interventions(vision, base["enc"], base["v"], source["v"], scores, source["m"],
                             base["m"], an["min_delta"], an["patching"], key, region_of, sign)
    return {"grid": grid, "scores": scores, "rows": rows, "arrays": arrays,
            "completeness": float(scores.sum()) / delta if delta else float("nan"),
            "diff_norm": np.sqrt(pool(diff**2)), "grad_norm": grad_norm,
            "atp_seconds": t1 - t0, "patch_seconds": time.perf_counter() - t1,
            "full": next(r["m_patched"] for r in rows if r["kind"] == "all")}


def _score_table(example_id: str, grid: VisualAdapter, column: str, scores, rank, abs_rank, at,
                 **cols) -> pd.DataFrame:
    n = grid.n_tokens
    cells = [grid.token_cell(i) for i in range(n)]
    return pd.DataFrame({"example_id": example_id, **cols, "token": np.arange(n),
                         "row": [r for r, _ in cells], "col": [c for _, c in cells],
                         column: scores, "rank": rank, "abs_rank": abs_rank,
                         "diff_norm": at["diff_norm"], "grad_norm": at["grad_norm"]})


def run_contrastive(lm, vision, ex: Example, caps: dict, an, info, flags, ex_dir: Path,
                    root: Path) -> dict[str, Any]:
    """AtP + activation patching, other image (corrupted) <- matching image (clean) tokens."""
    clean, corr = caps["matching"], caps["other"]
    at = _attribute(lm, vision, corr, clean, an, ex.example_id)
    grid, scores, delta = at["grid"], at["scores"], clean["m"] - corr["m"]
    info |= {"m_clean": clean["m"], "m_corr": corr["m"], "delta_m": delta,
             "atp_sum": float(scores.sum()), "completeness": at["completeness"],
             "atp_seconds": at["atp_seconds"],
             "patch_seconds": at["patch_seconds"], "n50_frac": _concentration(scores),
             "full_patch_m": at["full"], "grid_regions": f"{grid.rows}x{grid.cols}"}
    if abs(delta) < an["min_delta"]:
        flags.append("low_separation")
        log.warning("%s: |delta_m| = %.3f < min_delta %.3f: recovery fractions are NaN",
                    ex.example_id, abs(delta), an["min_delta"])
    if delta < 0:
        flags.append("corrupted_favoured")
    if abs(at["full"] - clean["m"]) > an["full_patch_tol"] * max(1.0, abs(clean["m"])):
        flags.append("full_patch_mismatch")
        log.warning("%s: patching all tokens gives %.4f, clean margin is %.4f",
                    ex.example_id, at["full"], clean["m"])

    order, rank, abs_rank = _ranks(scores, delta)
    s = -1.0 if delta < 0 else 1.0
    cov, area, frac = _box_stats(ex.pair, ex.clean_side, grid, s * scores, root)
    both = (_padding_mask(root / info["clean_image"], grid)
            & _padding_mask(root / info["corrupted_image"], grid))
    pad_area, pad_score = _padding_stats(both, scores)
    info |= {"rationale_area_frac": area, "pos_attr_in_rationale_frac": frac,
             "pad_area_frac": pad_area, "pad_score_frac": pad_score}
    tok = _score_table(ex.example_id, grid, "atp_score", scores, rank, abs_rank, at)
    tok["rationale_coverage"] = cov if cov is not None else np.nan
    tok["padding"] = both
    patch = _patch_frame(at["rows"], ex.example_id)
    tok.to_csv(ex_dir / "token_attributions.csv", index=False)
    patch.to_csv(ex_dir / "patching.csv", index=False)
    return {"scores": scores, "order": order, "patch": patch, "grid": grid,
            "arrays": {f"contrastive_{k}": v for k, v in at["arrays"].items()}}


def run_single_image(lm, vision, ex: Example, role: str, caps: dict, ref: dict, m_grey: float,
                     an, info, flags, root: Path) -> dict[str, Any]:
    """What supports the model's answer to one image (role "matching" or "other") with the
    example's statement, independently of the other image.

    Base run = the real image, source = a reference without the information: the image blurred
    (analysis.reference: blur) or a grey image. A region's support score is the opposite of the
    change of m when that region alone is replaced by the reference: its contribution to m.
    'recovery' / 'evidence removed' is the fraction of the image effect (m_image - m_ref)."""
    img = caps[role]
    item = getattr(ex, ROLE_ITEM[role])
    p = f"si_{role}_"
    # "top" regions: those that support "True" most, whose removal should lower m most
    at = _attribute(lm, vision, img, ref, an, f"{ex.example_id}|{role}", sign=-1.0)
    grid, removed = at["grid"], at["scores"]
    support, effect = -removed, img["m"] - ref["m"]
    if abs(at["full"] - ref["m"]) > an["full_patch_tol"] * max(1.0, abs(ref["m"])):
        flags.append(f"{p}full_ablation_mismatch")
    if abs(effect) < an["min_delta"]:
        flags.append(f"{p}small_image_effect")
    order, rank, abs_rank = _ranks(removed, -1.0)
    side = ex.clean_side if role == "matching" else ex.corrupted_side
    # the boxes mark the cues of the image's own culture: evidence for "True" under its own
    # statement, for "False" under the other culture's
    toward = support if role == "matching" else -support
    cov, area, frac = _box_stats(ex.pair, side, grid, toward, root)
    pad = _padding_mask(root / item.images[0], grid)
    pad_area, pad_score = _padding_stats(pad, support)
    info |= {f"{p}image": item.images[0], f"{p}item_id": item.item_id,
             f"{p}m_image": img["m"], f"{p}m_grey": m_grey, f"{p}m_ref": ref["m"],
             f"{p}reference": an["reference"], f"{p}image_effect": effect,
             f"{p}support_sum": float(support.sum()), f"{p}completeness":
             at["completeness"], f"{p}full_ablation_m": at["full"],
             f"{p}n50_frac": _concentration(support), f"{p}own_box_area_frac": area,
             f"{p}evidence_in_own_boxes_frac": frac, f"{p}pad_area_frac": pad_area,
             f"{p}pad_score_frac": pad_score}
    tok = _score_table(ex.example_id, grid, "support_score", support, rank, abs_rank, at,
                       image_role=role, image=item.images[0])
    tok["own_box_coverage"] = cov if cov is not None else np.nan
    tok["padding"] = pad
    patch = _patch_frame(at["rows"], ex.example_id, image_role=role, image=item.images[0])
    patch = patch.rename(columns={"m_patched": "m_ablated", "recovery": "evidence_removed_frac",
                                  "predicted_recovery": "predicted_evidence_removed_frac"})
    return {"support": support, "order": order, "patch": patch, "tok": tok, "m_image": img["m"],
            "m_grey": m_grey, "m_ref": ref["m"], "effect": effect, "side": side,
            "adapter": grid, "arrays": {f"{role}_{k}": v for k, v in at["arrays"].items()}}


def _technical(d: Path) -> Path:
    (d / "technical").mkdir(parents=True, exist_ok=True)
    return d / "technical"


def _explain(d: Path, root: Path, info: dict, pair: dict, single: dict, model: str) -> Path:
    """The plain-language figure of an example."""
    maps = {r: {"values": s["support"], "adapter": s["adapter"], "side": s["side"],
                "m": s["m_image"], "boxes": evidence.boxes(pair, s["side"], root)}
            for r, s in single.items()}
    return story.plot_example(d / "explained.png", root, info, pair, maps, model)


def run_example(lm: LoadedModel, ex: Example, cfg: dict[str, Any], ex_dir: Path,
                root: Path, figures: bool = True, check: bool = True) -> dict[str, Any]:
    """figures: draw this example's figures; check: compare its margins with Step 2's own
    scoring path."""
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

    def fwd(enc):
        return forward_margin(lm, enc)

    if an["level"] == "pixels":
        vision = PixelVision(fwd, lm.adapter)
    elif an["level"] == "tokens":
        vision = FastVision(fwd, lm.adapter.get_module(lm.model), lm.model.model)
    else:
        raise ValueError(f"analysis.level must be pixels or tokens, got {an['level']!r}")

    def capture(item, blur=False):
        enc = encode_blurred(lm, item, root) if blur else encode_item(lm, item, root)
        m, v = vision.capture(enc)
        return {"enc": enc, "m": m, "v": v}

    # every margin and visual token the analysis needs, computed once
    caps = {role: capture(getattr(ex, ROLE_ITEM[role])) for role in ROLE_ITEM}
    enc_c, enc_x = caps["matching"]["enc"], caps["other"]["enc"]
    info["n_input_tokens"] = int(enc_c["input_ids"].shape[1])
    a = lm.adapter.for_inputs(enc_c)
    info["grid_matching"] = f"{a.rows}x{a.cols}"

    # Language prior: the statement without any image (as Step 2's text_only condition)
    with torch.no_grad():
        info["m_text_only"] = float(fwd(encode_item(lm, text_only_item(ex.clean), root)))

    # Consistency with Step 2: its own scoring path, and its stored margins
    for tag, role, s2 in (("clean", "matching", "step2_m_clean"),
                          ("corr", "other", "step2_m_corrupted")):
        m = caps[role]["m"]
        if check:
            g = generate_margin(lm, caps[role]["enc"])
            info[f"gen_m_{tag}"], info[f"gen_raw_{tag}"] = g["margin"], g["raw_output"]
            if abs(g["margin"] - m) > max(BF16_STEP, an["consistency_tol"] * abs(m)):
                flags.append(f"forward_vs_generate_margin_{tag}")
                log.warning("%s: forward margin %.4f vs generate margin %.4f (%s)",
                            ex.example_id, m, g["margin"], tag)
        if info.get(s2) is not None and np.isfinite(info[s2]):
            info[f"step2_minus_step3_m_{tag}"] = info[s2] - m

    contrastive = None
    if "contrastive" in modes:
        problems = check_pair_alignment(a, enc_c, enc_x, lm.image_token_id)
        if problems:
            flags.append("not_aligned")
            info["alignment_problems"] = " | ".join(problems)
            log.warning("%s: clean/corrupted not aligned, contrastive skipped: %s",
                        ex.example_id, problems)
        else:
            contrastive = run_contrastive(lm, vision, ex, caps, an, info, flags, ex_dir, root)

    single: dict[str, dict] = {}
    if "single_image" in modes:
        for role in ROLE_ITEM:
            enc, item = caps[role]["enc"], getattr(ex, ROLE_ITEM[role])
            here = lm.adapter.for_inputs(enc)
            grey = capture(grey_item(item))
            ref = capture(item, blur=True) if an["reference"] == "blur" else grey
            problems = check_pair_alignment(here, enc, ref["enc"], lm.image_token_id)
            if problems:
                flags.append(f"si_{role}_not_aligned")
                info[f"si_{role}_alignment_problems"] = " | ".join(problems)
                log.warning("%s %s: reference not aligned, skipped: %s", ex.example_id,
                            role, problems)
                continue
            single[role] = run_single_image(lm, vision, ex, role, caps, ref, grey["m"], an, info,
                                            flags, root)
        if single:
            pd.concat([r["tok"] for r in single.values()]).to_csv(
                ex_dir / "single_image_tokens.csv", index=False)
            pd.concat([r["patch"] for r in single.values()]).to_csv(
                ex_dir / "single_image_patching.csv", index=False)

    ran = [r for r in (contrastive, *single.values()) if r is not None]
    if an["save_activations"] and ran:
        np.savez_compressed(ex_dir / "activations.npz",
                            **{k: v for r in ran for k, v in r["arrays"].items()})
    info |= {"status": "ok" if ran else "not_aligned", "flags": ";".join(flags)}
    if figures and ran:
        try:
            if contrastive is not None:
                viz.plot_contrastive(_technical(ex_dir), root, info, ex.pair, contrastive["grid"],
                                     contrastive["scores"], contrastive["order"],
                                     contrastive["patch"])
            if single:
                _explain(ex_dir, root, info, ex.pair, single, cfg.get("model", ""))
                viz.plot_single_image(_technical(ex_dir), root, info, ex.pair, a, single)
        except Exception as e:  # a figure must not lose the numbers
            log.exception("%s: figure failed: %s: %s", ex.example_id, type(e).__name__, e)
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


def write_tables(run_dir: Path, ids: list[str] | None = None, figures: bool = True,
                 root: Path = ROOT, dataset: str = "data/final/pairs.jsonl") -> list[Path]:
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
        if key.endswith("tokens") and len(t[key]) > MAX_TOKEN_ROWS:
            continue  # hundreds of MB: kept per example only
        if not t[key].empty:
            t[key].to_csv(run_dir / name, index=False)
    ex.to_csv(run_dir / "examples.csv", index=False)
    if "status" not in ex or not (ex["status"] == "ok").any():
        return []
    if not t["si_tokens"].empty:
        ex["same_image_map_corr"] = ex["example_id"].map(summary.same_image_maps(t["si_tokens"]))
    df, metrics = summary.per_example(ex, t["patching"], t["si_patching"])
    ex = ex.merge(df[["example_id", "category"]].rename(
        columns={"category": "margin_category"}), on="example_id", how="left")
    ex.to_csv(run_dir / "examples.csv", index=False)
    table = summary.summarize(df, metrics)
    table.to_csv(run_dir / "summary.csv", index=False)
    pairs = {p["pair_id"]: p for p in load_pairs(root / dataset)}
    results = evidence.run_metrics(run_dir, pairs, root)
    results.to_csv(run_dir / "results.csv", index=False)
    runs = run_dir / "runs.jsonl"
    lines = runs.read_text(encoding="utf-8").splitlines() if runs.exists() else []
    load = [r["model"]["load_seconds"] for r in map(json.loads, lines) if r.get("model")]
    n_iv = int(t["patching"].groupby("example_id").size().median()) \
        if not t["patching"].empty else 0
    _write_json(run_dir / "timing.json", summary.timing(ex, n_iv, load[-1] if load else None))
    if not figures:
        return []
    cat = ex["category"].where(ex["category"] != "unknown", ex["margin_category"])
    tech = _technical(run_dir / "figures")
    return [story.plot_run(results, run_dir.name, len(df), run_dir / "figures/results.png"),
            viz.plot_summary(tech, df, table, run_dir.name),
            *viz.plot_aggregate(tech, ex.assign(category=cat), t["patching"],
                                t["si_patching"])]


TABLES = ("token_attributions.csv", "patching.csv", "single_image_tokens.csv",
          "single_image_patching.csv")


def restore_examples(run_dir: Path, wanted: list[str]) -> list[str]:
    """Rebuild the per-example files (summary.json and CSVs) of some examples from the run's
    tables, e.g. of a run copied without them. wanted: example ids, pair ids, or ["all"].
    Returns the example ids."""
    run_dir = Path(run_dir)
    ex = pd.read_csv(run_dir / "examples.csv")
    keep = ex["example_id"].isin(wanted) | ex["pair_id"].isin(wanted) | ("all" in wanted)
    ex = ex[keep & (ex["status"] == "ok")]
    ids = ex["example_id"].tolist()
    tables = {n: pd.read_csv(run_dir / n) for n in TABLES if (run_dir / n).exists()}
    tables = {n: t[t["example_id"].isin(ids)] for n, t in tables.items()}
    for _, row in ex.iterrows():
        d = run_dir / "examples" / row["example_id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "summary.json").write_text(row.dropna().to_json(force_ascii=False), encoding="utf-8")
        for name, t in tables.items():
            part = t[t["example_id"] == row["example_id"]]
            if len(part):
                part.to_csv(d / name, index=False)
    return ids


def render_figures(run_dir: Path, root: Path = ROOT, only: list[str] | None = None
                   ) -> list[Path]:
    """Redraw the figures of a finished run from its saved CSV/JSON files (no model needed):
    the grid comes from runs.jsonl, the pairs (for images and boxes) from the run's dataset.
    only: just these examples (example or pair ids, or ["all"]), rebuilt from the run's tables
    if their own files are missing; the run's tables and summary are then left as they are."""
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
    (run_dir / "examples").mkdir(exist_ok=True)
    ids = sorted(d.name for d in (run_dir / "examples").iterdir() if d.is_dir())
    if only:
        ids = restore_examples(run_dir, only) if (run_dir / "examples.csv").exists() else [
            i for i in ids if "all" in only or i in only or i.split("__")[0] in only]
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
            paths += viz.plot_contrastive(_technical(d), root, info, pair, grid_of(tok), scores,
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
                m_ref = info.get(f"{p}m_ref", m_grey)
                single[role] = {"support": support, "adapter": grid_of(g),
                                "order": ranking(support, 1.0),
                                "patch": pat[pat["image_role"] == role], "m_image": m_img,
                                "m_grey": m_grey, "m_ref": m_ref, "effect": m_img - m_ref,
                                "side": info["direction"] if role == "matching"
                                else ("B" if info["direction"] == "A" else "A")}
            single = {r: single[r] for r in ("matching", "other") if r in single}
            paths.append(_explain(d, root, info, pair, single, last["config"]["model"]))
            paths += viz.plot_single_image(_technical(d), root, info, pair, base, single)
    if only:
        return paths
    return paths + write_tables(run_dir, ids, root=root, dataset=last["config"]["dataset"])


def run_whitebox(config_path: Path, resume: bool = False, max_examples: int | None = None,
                 device: str | None = None, model: str | None = None,
                 shard: str | None = None,
                 results_root: Path = RESULTS_DIR,
                 root: Path = ROOT, echo: bool = True) -> dict[str, Any]:
    """shard "i/n" (1-based): only every n-th example, so that n jobs share one run directory
    (needs resume=True). The job that finishes last writes the run-level tables and figures."""
    started = _now()
    cfg = load_config(config_path, model)
    part, n_parts = (int(x) for x in (shard or "1/1").split("/"))
    if not 1 <= part <= n_parts:
        raise ValueError(f"shard {shard!r}: expected i/n with 1 <= i <= n")
    if device:
        cfg["model_overrides"]["device"] = device
    run_dir = Path(results_root) / cfg["run_id"]
    if run_dir.exists() and not resume:
        raise FileExistsError(f"{run_dir} exists: pass --resume to continue it, or change run_id")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "examples").mkdir(exist_ok=True)
    _setup_logging(run_dir, echo, "whitebox.log" if n_parts == 1
                   else f"whitebox_{part}of{n_parts}.log")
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
        check = cfg["analysis"]["check_generate"]  # True, False, or the first N examples
        n_check = len(examples) if check is True else int(check)
        mine = len(range(part - 1, len(examples), n_parts))
        for k, ex in enumerate(examples, 1):
            if (k - 1) % n_parts != part - 1:
                continue
            ex_dir = run_dir / "examples" / ex.example_id
            ex_dir.mkdir(parents=True, exist_ok=True)
            if (ex_dir / "done.json").exists():
                skipped += 1
                continue
            log.info("[%d/%d] %s (%s)", k, len(examples), ex.example_id, ex.category)
            t0 = time.perf_counter()
            try:
                info = run_example(lm, ex, cfg, ex_dir, root, (k - 1) in drawn,
                                   k <= n_check)
                info["seconds"] = time.perf_counter() - t0
                if lm.device == "cuda":
                    info["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
                times.append(info["seconds"])
                if len(times) in (1, 10) or len(times) % 50 == 0:
                    log.info("  timing: %.1f s per example, about %.1f h left", np.mean(times),
                             np.mean(times) * (mine - done - skipped - failed - 1) / 3600)
            except Exception as e:
                failed += 1
                log.exception("%s failed", ex.example_id)
                info = ex.provenance() | {"status": "error", "error": f"{type(e).__name__}: {e}"}
            _write_json(ex_dir / "summary.json", info)
            if info.get("status") in ("ok", "not_aligned"):
                _write_json(ex_dir / "done.json", {"finished_at": _now()})
                done += 1
                if "delta_m" in info:
                    log.info("  contrastive: m_matching %+.3f  m_corr %+.3f  delta %+.3f  AtP sum "
                             "%+.3f  full patch effect %+.3f", info["m_clean"], info["m_corr"],
                             info["delta_m"], info["atp_sum"],
                             info["full_patch_m"] - info["m_corr"])
                for role in ("matching", "other"):
                    if f"si_{role}_m_image" in info:
                        log.info("  single image (%s): m_image %+.3f  m_ref %+.3f  support sum "
                                 "%+.3f  full ablation %+.3f", role, info[f"si_{role}_m_image"],
                                 info[f"si_{role}_m_ref"], info[f"si_{role}_support_sum"],
                                 info[f"si_{role}_full_ablation_m"])
                log.info("  flags [%s]", info.get("flags", ""))
            gc.collect()
            if lm.device == "cuda":
                torch.cuda.empty_cache()
        counts = {"selected": mine, "run": done, "skipped_done": skipped,
                  "errors": failed}

        ids = [e.example_id for e in examples]
        try:
            if all((run_dir / "examples" / i / "summary.json").exists() for i in ids):
                write_tables(run_dir, ids, cfg["analysis"]["figures"], root, cfg["dataset"])
            else:
                log.info("other parts of this run are unfinished: the last one to finish "
                         "writes the summary (or use --summary)")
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
