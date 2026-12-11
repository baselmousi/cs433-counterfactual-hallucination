"""The white-box code on the REAL transformers code of every supported architecture, with tiny
random weights (no download): hooks, gradients, patching, token order, whole examples, figures.

They show the mechanics are right for each architecture, not that the released weights fit a GPU
or give meaningful maps.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from PIL import Image  # noqa: E402

from interpretability import run as wb  # noqa: E402
from interpretability.adapters import (  # noqa: E402
    VisualHook,
    adapter_for,
    check_pair_alignment,
    connector_mapping_check,
)
from interpretability.atp import run_atp  # noqa: E402
from interpretability.metric import margin  # noqa: E402
from interpretability.model import checkpoint_layers, load_model_config  # noqa: E402
from interpretability.patching import run_patch  # noqa: E402
from interpretability.selection import build_examples  # noqa: E402

IMG, VSTART, VEND, VOCAB = 90, 91, 92, 100
TRUE, FALSE = [5, 6], [7]
QWEN = ["qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe"]
ARCHS = ["gemma3", *QWEN]


def tiny(arch, depth=2):
    """A tiny random model of the architecture, set up as load_model does."""
    torch.manual_seed(0)
    text = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
                num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, bos_token_id=1,
                eos_token_id=2)
    rope = {"rope_type": "default", "mrope_section": [2, 1, 1], "rope_theta": 1e4}
    ids = dict(image_token_id=IMG, video_token_id=93, vision_start_token_id=VSTART,
               vision_end_token_id=VEND)
    if arch == "gemma3":
        cfg = transformers.Gemma3Config(
            text_config=text | dict(head_dim=8),
            vision_config=dict(hidden_size=16, intermediate_size=16, num_hidden_layers=depth,
                               num_attention_heads=2, image_size=32, patch_size=4),
            mm_tokens_per_image=16, image_token_id=IMG, boi_token_id=VSTART, eoi_token_id=VEND)
        model = transformers.Gemma3ForConditionalGeneration(cfg)
        proj = model.model.multi_modal_projector  # zero until trained: give it values
        with torch.no_grad():
            proj.mm_input_projection_weight.normal_(std=0.2)
    elif arch == "qwen2_5_vl":
        cfg = transformers.Qwen2_5_VLConfig(
            text_config=text | dict(rope_parameters=rope),
            vision_config=dict(depth=depth, hidden_size=16, intermediate_size=16, num_heads=2,
                               out_hidden_size=32, fullatt_block_indexes=[1]), **ids)
        model = transformers.Qwen2_5_VLForConditionalGeneration(cfg)
    else:
        vis = dict(depth=depth, hidden_size=16, intermediate_size=16, num_heads=2,
                   out_hidden_size=32, deepstack_visual_indexes=[0, 1] if depth else [],
                   num_position_embeddings=64)
        rope = rope | {"mrope_interleaved": True}
        if arch == "qwen3_vl":
            cfg = transformers.Qwen3VLConfig(
                text_config=text | dict(head_dim=8, rope_parameters=rope), vision_config=vis,
                **ids)
            model = transformers.Qwen3VLForConditionalGeneration(cfg)
        else:
            cfg = transformers.Qwen3VLMoeConfig(
                text_config=text | dict(head_dim=8, rope_parameters=rope, num_experts=4,
                                        num_experts_per_tok=2, moe_intermediate_size=16,
                                        decoder_sparse_step=1),
                vision_config=vis, **ids)
            model = transformers.Qwen3VLMoeForConditionalGeneration(cfg)
    # float64 for tight comparisons; the MoE kernels have no float64 version
    model = model.float() if arch == "qwen3_vl_moe" else model.double()
    return model.eval().requires_grad_(False)


class FakeProcessor:
    """Stands in for AutoProcessor: the real image preprocessing, a hash for a tokenizer."""

    def __init__(self, model):
        self.model, self.adapter = model, adapter_for(model)
        self.tokenizer = SimpleNamespace(decode=lambda ids, **k: "True",
                                         convert_ids_to_tokens=lambda ids: list(map(str, ids)))
        if self.adapter.merge:
            from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
                Qwen2VLImageProcessor,
            )

            p = model.config.vision_config.patch_size
            self.image_processor = Qwen2VLImageProcessor(
                patch_size=p, merge_size=2, min_pixels=(2 * p) ** 2 * 16,
                max_pixels=(2 * p) ** 2 * 64)

    def apply_chat_template(self, messages, tokenize=False, **_):
        parts = messages[0]["content"]
        text = next(p["text"] for p in parts if p["type"] == "text")
        if not tokenize:
            return text
        enc, vis = {}, []
        for p in parts:
            if p["type"] != "image":
                continue
            img = p["image"].convert("RGB")
            if self.adapter.merge:
                enc |= dict(self.image_processor(images=[img], return_tensors="pt"))
                enc["pixel_values"] = enc["pixel_values"].to(self.model.dtype)
                n = self.adapter.for_inputs(enc).n_tokens
            else:
                x = np.asarray(img.resize((32, 32))) / 127.5 - 1
                enc["pixel_values"] = torch.tensor(x).permute(2, 0, 1)[None].double()
                n = self.adapter.n_tokens
            vis = [VSTART, *[IMG] * n, VEND]
        ids = torch.tensor([[1, *vis, *[10 + sum(map(ord, w)) % 70 for w in text.split()]]])
        enc |= {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        kind = (ids == IMG).int()
        enc["mm_token_type_ids" if self.adapter.merge else "token_type_ids"] = kind
        out = transformers.BatchFeature(enc)
        return out


def encode(proc, img, text="is this a Welsh coracle true or false"):
    return proc.apply_chat_template([{"role": "user", "content": [
        {"type": "image", "image": img}, {"type": "text", "text": text}]}], tokenize=True)


def noise(seed, size=(160, 120)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def setup(arch, depth=2):
    model = tiny(arch, depth)
    proc = FakeProcessor(model)

    def fwd(enc):
        out = model(**enc, use_cache=False, logits_to_keep=1)
        z = out.logits[0, -1]  # float64 margin, for finite differences
        return torch.logsumexp(z[TRUE], 0) - torch.logsumexp(z[FALSE], 0)

    return model, proc, proc.adapter.get_module(model), fwd


@pytest.mark.parametrize("arch", ARCHS)
def test_full_patch_and_gradient(arch):
    model, proc, module, fwd = setup(arch)
    clean, corr = encode(proc, noise(0)), encode(proc, noise(1))
    a = proc.adapter.for_inputs(clean)
    assert check_pair_alignment(a, clean, corr, IMG) == []
    res = run_atp(fwd, module, clean, corr)
    assert res.scores.shape == (a.n_tokens,) and abs(res.delta) > 1e-9
    # patching every token reproduces the clean run; patching none leaves the corrupted run
    everything = list(range(a.n_tokens))
    assert run_patch(fwd, module, corr, res.v_clean, everything) == pytest.approx(
        res.m_clean, abs=1e-6)
    assert run_patch(fwd, module, corr, res.v_clean, []) == pytest.approx(res.m_corr, abs=1e-6)
    # A_i is the derivative along (clean - corrupted): compare with finite differences
    # (a step of 0.02: transformers computes the norms and softmax in float32 even here)
    eps = 0.02
    for i in (0, a.n_tokens // 2, a.n_tokens - 1):
        hi, lo = (run_patch(fwd, module, corr,
                            res.v_corr + s * eps * (res.v_clean - res.v_corr), [i])
                  for s in (1, -1))
        assert (hi - lo) / (2 * eps) == pytest.approx(float(res.scores[i]), rel=2e-2,
                                                          abs=2e-4)
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("arch", ARCHS)
def test_checkpointing_changes_no_number(arch):
    model, proc, module, fwd = setup(arch)
    clean, corr = encode(proc, noise(0)), encode(proc, noise(1))
    before = run_atp(fwd, module, clean, corr)
    assert checkpoint_layers(model) == 4
    after = run_atp(fwd, module, clean, corr)
    assert torch.allclose(before.grad, after.grad, atol=1e-7)
    assert before.m_corr == pytest.approx(after.m_corr, abs=1e-7)
    assert not any(m.training for m in model.modules())


@pytest.mark.parametrize("arch", ["qwen3_vl", "qwen3_vl_moe"])
def test_deepstack_copies_are_patched_together(arch):
    model, proc, module, fwd = setup(arch)
    enc = encode(proc, noise(0))
    with torch.no_grad(), VisualHook(module, "capture") as h:
        fwd(enc)
    n = proc.adapter.for_inputs(enc).n_tokens
    assert h.value.shape == (1, n, 32 * 3)  # main stream + 2 DeepStack streams
    # zeroing only a DeepStack stream through the hook must reach the language model
    z = h.value.clone()
    z[..., 32:64] = 0
    assert run_patch(fwd, module, enc, z, list(range(n))) != pytest.approx(
        run_patch(fwd, module, enc, h.value, []), abs=1e-9)


@pytest.mark.parametrize("arch", QWEN)
def test_qwen_tokens_are_in_image_order(arch):
    """Without vision layers a token only sees its own pixels, so changing one cell of the image
    must change exactly that token (processor patch order + window reordering + merger)."""
    model, proc, module, _ = setup(arch, depth=0)
    cell = 2 * model.config.vision_config.patch_size
    rows, cols = 5, 7
    base = np.full((rows * cell, cols * cell, 3), 128, dtype=np.uint8)
    for r, c in ((0, 0), (0, 6), (4, 0), (2, 3), (4, 5)):
        img = base.copy()
        img[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = (220, 30, 30)
        values = []
        for x in (base, img):
            enc = encode(proc, Image.fromarray(x))
            a = proc.adapter.for_inputs(enc)
            assert (a.rows, a.cols) == (rows, cols)
            with torch.no_grad(), VisualHook(module, "capture") as h:
                model(**enc, use_cache=False, logits_to_keep=1)
            values.append(h.value[0])
        changed = ((values[0] - values[1]).abs().sum(-1) > 1e-9).nonzero().flatten().tolist()
        assert [a.token_cell(t) for t in changed] == [(r, c)]


def test_gemma_connector_mapping():
    model = tiny("gemma3")
    assert connector_mapping_check(adapter_for(model), model)["passed"]


@pytest.mark.parametrize("arch", QWEN)
def test_different_shapes_are_refused(arch):
    _, proc, _, _ = setup(arch)
    wide, tall = encode(proc, noise(0, (320, 160))), encode(proc, noise(1, (160, 320)))
    a = proc.adapter.for_inputs(wide)
    assert any("grids differ" in p for p in check_pair_alignment(a, wide, tall, IMG))


@pytest.mark.parametrize("sizes", [((320, 240), (320, 240)), ((320, 160), (160, 320))])
@pytest.mark.parametrize("arch", ARCHS)
def test_whole_example(arch, sizes, tmp_path):
    """run_example end to end, with figures: same-shape images (both modes) and images of
    different shapes (Qwen: single-image mode only)."""
    model, proc, _, _ = setup(arch)
    checkpoint_layers(model)
    model.generation_config.pad_token_id = 0
    lm = SimpleNamespace(model=model, processor=proc, tokenizer=proc.tokenizer, device="cpu",
                         image_token_id=IMG, adapter=proc.adapter, true_ids=TRUE, false_ids=FALSE)
    pair = {"pair_id": "p-1", "in_unanimous_set": True, "set": "batch1"}
    (tmp_path / "data/images").mkdir(parents=True)
    for k, s in enumerate("AB"):
        noise(k, sizes[k]).save(tmp_path / f"data/images/p-1_{s}.png")
        pair |= {f"description_{s}": f"Thing {s}.", f"statement_{s}": f"This shows thing {s}.",
                 f"image_{s}": f"data/images/p-1_{s}.png", f"image_source_{s}": "labelstudio",
                 f"rationale_valid_{s}": True}
    ex = build_examples([pair], "tf_v1")[("p-1", "A")]
    cfg = {"analysis": wb.ANALYSIS_DEFAULTS | {
        "min_delta": 0.0, "patching": wb.PATCH_DEFAULTS | {"group_fracs": [0.1, 0.25]}}}
    info = wb.run_example(lm, ex, cfg, tmp_path, tmp_path)
    aligned = sizes[0] == sizes[1] or arch == "gemma3"
    assert info["status"] == "ok"
    assert ("not_aligned" in info["flags"]) is (not aligned)
    assert "mismatch" not in info["flags"] and "generate" not in info["flags"]
    made = {p.name for p in tmp_path.glob("*.png")}
    want = {"single_image_map.png", "single_image_validation.png"}
    assert made == want | ({"contrastive_map.png", "contrastive_validation.png"} if aligned
                           else set())
    json.dumps(info, default=wb._json_default)


@pytest.mark.parametrize("arch", ["qwen2_5_vl", "gemma3"])
def test_all_pairs_run(arch, tmp_path, monkeypatch):
    """A whole all-pairs run through run_whitebox: an interrupted start, --resume, every table,
    the summary, the timing and the figures."""
    import pandas as pd
    import yaml

    from interpretability.model import LoadedModel

    model, proc, _, _ = setup(arch)
    model.generation_config.pad_token_id = 0
    lm = LoadedModel(name="tiny", cfg={"model_id": "tiny"}, model=model, processor=proc,
                     tokenizer=proc.tokenizer, device="cpu", dtype_name="float64",
                     image_token_id=IMG, answer_ids={"True": TRUE, "False": FALSE},
                     adapter=proc.adapter)
    monkeypatch.setattr(wb, "load_model", lambda *a: lm)
    (tmp_path / "data/final").mkdir(parents=True)
    (tmp_path / "data/images").mkdir(parents=True)
    records = []
    for i in range(4):  # pair 0: two shapes (a pilot pair); the others: one shape
        p = {"pair_id": f"p-{i}", "in_unanimous_set": True, "set": "batch1" if i else "pilot"}
        for k, s in enumerate("AB"):
            size = (160, 320) if i == 0 and s == "B" else (320, 240)
            noise(10 * i + k, size).save(tmp_path / f"data/images/p-{i}_{s}.png")
            p |= {f"description_{s}": f"Thing {s}{i}.", f"statement_{s}": f"Shows {s}{i}.",
                  f"image_{s}": f"data/images/p-{i}_{s}.png", f"image_source_{s}": "x",
                  f"rationale_valid_{s}": True}
        records.append(json.dumps(p))
    (tmp_path / "data/final/pairs.jsonl").write_text("\n".join(records), encoding="utf-8")
    cfg = yaml.safe_load((wb.ROOT / "configs/whitebox/all_pairs.yaml").read_text(
        encoding="utf-8"))
    cfg["selection"].pop("step2_run")
    cfg["analysis"] |= {"min_delta": 0.0, "example_figures": 2}
    path = tmp_path / "all_pairs.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    kw = dict(model="qwen2_5_vl_7b", results_root=tmp_path / "out", root=tmp_path, echo=False)
    first = wb.run_whitebox(path, max_examples=3, **kw)
    assert first["counts"]["run"] == 3
    done = wb.run_whitebox(path, resume=True, **kw)
    assert done["status"] == "ok"
    assert done["counts"] == {"selected": 8, "run": 5, "skipped_done": 3, "errors": 0}
    run = done["run_dir"]
    assert run.name == "all_pairs_qwen2_5_vl_7b"
    ex = pd.read_csv(run / "examples.csv")
    assert len(ex) == 8 and (ex["status"] == "ok").all()
    contrastive = 8 if arch == "gemma3" else 6  # Qwen skips it for the two-shape pair
    assert ex["m_clean"].notna().sum() == contrastive
    table = pd.read_csv(run / "summary.csv")
    top = table[(table["group"] == "all")].set_index("metric")
    assert top.loc["correct", "n_examples"] == 8 and top.loc["gap", "n_pairs"] == 4
    assert top.loc["contrastive_0.05_top", "n_examples"] == contrastive
    timing = json.loads((run / "timing.json").read_text())
    assert timing["examples_timed"] == 8 and timing["seconds_per_forward_pass"] > 0
    assert (run / "figures/summary.png").stat().st_size > 10_000
    with_figures = [d for d in (run / "examples").iterdir()
                    if (d / "single_image_map.png").exists()]
    assert 2 <= len(with_figures) < 8
    # rebuilt from the per-example files alone, as after a job that hit its time limit
    for name in ("summary.csv", "timing.json", "examples.csv", "figures/summary.png"):
        (run / name).unlink()
    wb.write_tables(run)
    pd.testing.assert_frame_equal(pd.read_csv(run / "summary.csv"), table)
    assert (run / "figures/summary.png").exists()


@pytest.mark.parametrize("name", ["all_models_manual", "all_models_step2", "all_pairs"])
def test_one_config_serves_every_model(name):
    path = wb.ROOT / f"configs/whitebox/{name}.yaml"
    models = ["gemma3_12b", "qwen2_5_vl_3b", "qwen2_5_vl_7b", "qwen2_5_vl_32b", "qwen3_vl_4b",
              "qwen3_vl_8b", "qwen3_vl_32b", "qwen3_vl_30b_a3b"]
    cfgs = [wb.load_config(path, m) for m in models]
    assert len({c["run_id"] for c in cfgs}) == len(models)
    assert all(c["prompt_id"] == "tf_v1" for c in cfgs)
    for m, c in zip(models, cfgs, strict=True):
        assert load_model_config(m) and c["model"] == m
        assert m in c["selection"]["step2_run"]
    with pytest.raises(ValueError):
        wb.load_config(path)  # no --model
    assert margin(torch.zeros(10), [1], [2]) == 0
