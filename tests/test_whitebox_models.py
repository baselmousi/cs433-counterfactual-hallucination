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
from interpretability.vision import FastVision, PixelVision, Vision  # noqa: E402

IMG, VSTART, VEND, VOCAB = 90, 91, 92, 100
TRUE, FALSE = [5, 6], [7]
QWEN = ["qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe"]
ARCHS = ["gemma3", "internvl", *QWEN]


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
    elif arch == "internvl":
        cfg = transformers.InternVLConfig(
            text_config=text | dict(model_type="qwen3", head_dim=8),
            vision_config=dict(hidden_size=16, intermediate_size=16, num_hidden_layers=depth,
                               num_attention_heads=2, image_size=[32, 32], patch_size=[4, 4]),
            downsample_ratio=0.5, image_token_id=IMG)
        model = transformers.InternVLForConditionalGeneration(cfg)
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
        if self.adapter.tile:
            from transformers.models.got_ocr2.image_processing_got_ocr2 import (
                GotOcr2ImageProcessor,
            )

            self.image_processor = GotOcr2ImageProcessor(
                size={"height": 32, "width": 32}, crop_to_patches=True, max_patches=4)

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
            elif self.adapter.tile:
                enc["pixel_values"] = self.image_processor(
                    images=[img], return_tensors="pt")["pixel_values"].double()
                n = len(enc["pixel_values"]) * self.adapter.tile**2
                tiles = self.adapter.tile_grid(self, img.size)
            else:
                x = np.asarray(img.resize((32, 32))) / 127.5 - 1
                enc["pixel_values"] = torch.tensor(x).permute(2, 0, 1)[None].double()
                n = self.adapter.n_tokens
            vis = [VSTART, *[IMG] * n, VEND]
        ids = torch.tensor([[1, *vis, *[10 + sum(map(ord, w)) % 70 for w in text.split()]]])
        enc |= {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        if not self.adapter.tile:
            key = "mm_token_type_ids" if self.adapter.merge else "token_type_ids"
            enc[key] = (ids == IMG).int()
        out = transformers.BatchFeature(enc)
        if self.adapter.tile and vis:
            out.tiles = tiles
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


def vision(model, module, fwd):
    """The slow, general path: the connector runs and the hook replaces its output."""
    return Vision(fwd, module)


@pytest.mark.parametrize("steps", [1, 3])
@pytest.mark.parametrize("arch", ARCHS)
def test_fast_vision_changes_no_number(arch, steps):
    """Skipping the vision encoder gives the same margins, tokens and scores."""
    model, proc, module, fwd = setup(arch)
    clean, corr = encode(proc, noise(0)), encode(proc, noise(1))
    slow = run_atp(Vision(fwd, module), clean, corr, steps)
    calls = []
    handle = module.register_forward_hook(lambda *a: calls.append(1))
    quick = FastVision(fwd, module, model.model)
    fast = run_atp(quick, clean, corr, steps)
    assert len(calls) == 2  # the two captures only
    handle.remove()
    assert fast.m_clean == pytest.approx(slow.m_clean, abs=1e-6)
    assert torch.allclose(fast.scores, slow.scores, atol=1e-6)
    some = [0, 3, 5]
    assert run_patch(quick, corr, fast.v_corr, fast.v_clean, some) == pytest.approx(
        run_patch(Vision(fwd, module), corr, slow.v_corr, slow.v_clean, some), abs=1e-6)
    assert "get_image_features" not in vars(model.model)  # nothing left behind


@pytest.mark.parametrize("arch", ARCHS)
def test_pixel_level(arch):
    """Pixel blocks: changing one cell of the image changes exactly that block; patching all
    blocks gives the other image's margin; scores match finite differences and, summed, account
    for the gap."""
    model, proc, _, fwd = setup(arch)
    vis = PixelVision(fwd, proc.adapter)
    img = np.asarray(noise(0, (160, 160) if arch != "gemma3" else (32, 32))).copy()
    a = proc.adapter.for_inputs(encode(proc, Image.fromarray(img)))
    h, w = img.shape[0] // a.rows, img.shape[1] // a.cols
    if h * a.rows == img.shape[0] and (arch == "gemma3" or h == 2 * (
            model.config.vision_config.patch_size)):  # no resizing: cells are exact
        r, c = 1, 2
        img2 = img.copy()
        img2[r * h:(r + 1) * h, c * w:(c + 1) * w] = 7
        v1, v2 = (vis.capture(encode(proc, Image.fromarray(x)))[1] for x in (img, img2))
        changed = ((v1 - v2).abs().sum(-1) > 1e-6).nonzero()[:, 1].tolist()
        assert changed == [r * a.cols + c]
    clean, corr = encode(proc, noise(0)), encode(proc, noise(1))
    a = proc.adapter.for_inputs(clean)
    m, v = vis.capture(corr)
    assert v.shape[:2] == (1, a.n_tokens)
    with torch.no_grad():
        assert float(vis.margin(corr, v)) == m  # splitting and reassembling changes nothing
    res = run_atp(vis, clean, corr)
    assert run_patch(vis, corr, res.v_corr, res.v_clean, range(a.n_tokens)) == pytest.approx(
        res.m_clean, abs=1e-6)
    i, eps = a.n_tokens // 2, 0.02
    hi, lo = (run_patch(vis, corr, res.v_corr, res.v_corr + s * eps * (
        res.v_clean - res.v_corr), [i]) for s in (1, -1))
    assert (hi - lo) / (2 * eps) == pytest.approx(float(res.scores[i]), rel=0.05, abs=5e-4)
    if arch != "qwen3_vl_moe":  # expert routing switches along the path
        many = run_atp(vis, clean, corr, 60)
        assert float(many.scores.sum()) == pytest.approx(many.delta, rel=0.05, abs=1e-3)
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("arch", QWEN)
def test_qwen_pixel_blocks_are_in_image_order(arch):
    """The k-th pixel block is the k-th cell of the image, row by row."""
    _, proc, _, fwd = setup(arch)
    vis = PixelVision(fwd, proc.adapter)
    cell = 2 * proc.model.config.vision_config.patch_size
    rows, cols = 5, 7
    base = np.full((rows * cell, cols * cell, 3), 128, dtype=np.uint8)
    for r, c in ((0, 0), (0, 6), (4, 0), (2, 3)):
        img = base.copy()
        img[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = (220, 30, 30)
        v1, v2 = (vis.capture(encode(proc, Image.fromarray(x)))[1] for x in (base, img))
        changed = ((v1 - v2).abs().sum(-1) > 1e-6).nonzero()[:, 1].tolist()
        assert changed == [r * cols + c]


@pytest.mark.parametrize("arch", ARCHS)
def test_exact_margin_equals_the_full_logits(arch):
    from interpretability.model import forward_margin

    model, proc, _, _ = setup(arch)
    lm = SimpleNamespace(model=model, true_ids=TRUE, false_ids=FALSE)
    enc = encode(proc, noise(0))
    with torch.no_grad():
        want = margin(model(**enc, use_cache=False).logits[0, -1], TRUE, FALSE)
        got = forward_margin(lm, enc)
    assert float(got) == pytest.approx(float(want), abs=1e-5)


@pytest.mark.parametrize("arch", ARCHS)
def test_full_patch_and_gradient(arch):
    model, proc, module, fwd = setup(arch)
    clean, corr = encode(proc, noise(0)), encode(proc, noise(1))
    a = proc.adapter.for_inputs(clean)
    assert check_pair_alignment(a, clean, corr, IMG) == []
    res = run_atp(vision(model, module, fwd), clean, corr)
    assert res.scores.shape == (a.n_tokens,) and abs(res.delta) > 1e-9
    # patching every token reproduces the clean run; patching none leaves the corrupted run
    everything = list(range(a.n_tokens))
    vis = vision(model, module, fwd)
    assert run_patch(vis, corr, res.v_corr, res.v_clean, everything) == pytest.approx(
        res.m_clean, abs=1e-6)
    assert run_patch(vis, corr, res.v_corr, res.v_clean, []) == pytest.approx(
        res.m_corr, abs=1e-6)
    # A_i is the derivative along (clean - corrupted): compare with finite differences
    # (a step of 0.02: transformers computes the norms and softmax in float32 even here)
    eps = 0.02
    for i in (0, a.n_tokens // 2, a.n_tokens - 1):
        hi, lo = (run_patch(vision(model, module, fwd), corr, res.v_corr,
                            res.v_corr + s * eps * (res.v_clean - res.v_corr), [i])
                  for s in (1, -1))
        assert (hi - lo) / (2 * eps) == pytest.approx(float(res.scores[i]), rel=2e-2,
                                                          abs=2e-4)
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("arch", ARCHS)
def test_checkpointing_changes_no_number(arch):
    model, proc, module, fwd = setup(arch)
    clean, corr = encode(proc, noise(0)), encode(proc, noise(1))
    before = run_atp(vision(model, module, fwd), clean, corr)
    assert checkpoint_layers(model) == 4
    after = run_atp(vision(model, module, fwd), clean, corr)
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
    assert run_patch(vision(model, module, fwd), enc, h.value, z, list(range(n))) != pytest.approx(
        run_patch(vision(model, module, fwd), enc, h.value, h.value, []), abs=1e-9)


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


@pytest.mark.parametrize("level", ["tokens", "pixels"])
@pytest.mark.parametrize("size,tiles", [((64, 64), (2, 2)), ((96, 32), (1, 3)),
                                        ((32, 64), (2, 1)), ((20, 20), (1, 1))])
def test_internvl_places_are_found_in_tiles_and_thumbnail(level, size, tiles):
    """Changing one place of the image changes tokens (or pixel blocks) that all belong to the
    region of that place, in its tile and in the thumbnail, and to no other region."""
    model, proc, module, fwd = setup("internvl", depth=0)
    vis = PixelVision(fwd, proc.adapter) if level == "pixels" else Vision(fwd, module)
    w, h = (max(32, s) for s in size)
    base = np.full((h, w, 3), 128, dtype=np.uint8)
    if size == (20, 20):
        base = base[:20, :20]
    h, w = base.shape[:2]
    R, C = (2, 2) if 1 not in tiles or tiles == (1, 1) else tiles
    for r in range(R):
        for c in range(C):
            img = base.copy()
            y, x = int((r + 0.5) / R * h), int((c + 0.5) / C * w)
            img[y - 2:y + 2, x - 2:x + 2] = (220, 30, 30)
            e1, e2 = (encode(proc, Image.fromarray(v)) for v in (base, img))
            a = proc.adapter.for_inputs(e1)
            assert a.tiles == tiles
            assert a.n_tokens == 16 * (np.prod(tiles) + (np.prod(tiles) > 1))
            v1, v2 = vis.capture(e1)[1], vis.capture(e2)[1]
            assert v1.shape[:2] == (1, a.n_tokens)
            changed = ((v1 - v2).abs().sum(-1)[0] > 1e-3).nonzero().flatten().numpy()
            grid, of = a.regions(R * C)
            assert (grid.rows, grid.cols) == (R, C) and set(of) == set(range(R * C))
            assert len(changed) and set(of[changed]) == {r * C + c}
            if np.prod(tiles) > 1:  # in a tile and in the thumbnail
                assert (changed < a.n_tokens - 16).any() and (changed >= a.n_tokens - 16).any()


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
@pytest.mark.parametrize("method,level,reference", [
    ("occlusion", "pixels", "blur"), ("gradient", "tokens", "grey")])
@pytest.mark.parametrize("arch", ARCHS)
def test_whole_example(arch, method, level, reference, sizes, tmp_path):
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
        "min_delta": 0.0, "method": method, "level": level, "reference": reference,
        "patching": wb.PATCH_DEFAULTS | {"group_fracs": [0.1, 0.25]}}}
    info = wb.run_example(lm, ex, cfg, tmp_path, tmp_path)
    aligned = sizes[0] == sizes[1] or arch == "gemma3"
    assert info["status"] == "ok"
    assert ("not_aligned" in info["flags"]) is (not aligned)
    assert "mismatch" not in info["flags"] and "generate" not in info["flags"]
    assert (tmp_path / "explained.png").exists()
    made = {p.name for p in (tmp_path / "technical").glob("*.png")}
    want = {"single_image_map.png", "single_image_validation.png"}
    assert made == want | ({"contrastive_map.png", "contrastive_validation.png"} if aligned
                           else set())
    json.dumps(info, default=wb._json_default)


def make_dataset(tmp_path):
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


def test_occlusion_measures_each_region(tmp_path):
    """The support of a region is exactly the margin lost when it alone is replaced by the
    reference, and a region where image and reference agree gets no support."""
    model, proc, _, fwd = setup("qwen2_5_vl")
    lm = SimpleNamespace(adapter=proc.adapter)
    vis = PixelVision(fwd, proc.adapter)
    img = np.asarray(noise(0, (320, 240))).copy()
    img[:, :100] = 236  # a blank bar
    ref = img.copy()
    ref[:, 130:] = 128  # the reference differs from the image on the right only
    base, source = ({"enc": e, "m": vis.capture(e)[0], "v": vis.capture(e)[1]} for e in (
        encode(proc, Image.fromarray(x)) for x in (img, ref)))
    an = wb.ANALYSIS_DEFAULTS | {"regions": 8, "patching": wb.PATCH_DEFAULTS | {
        "group_fracs": [0.25]}}
    at = wb._attribute(lm, vis, base, source, an, "k")
    grid, of = proc.adapter.for_inputs(base["enc"]).regions(8)
    for k in range(grid.n_tokens):
        want = run_patch(vis, base["enc"], base["v"], source["v"],
                         np.flatnonzero(of == k)) - base["m"]
        assert at["scores"][k] == pytest.approx(want, abs=1e-9)
    blank = [k for k in range(grid.n_tokens) if grid.cell_box(k)[2] < 0.36]
    assert blank and np.abs(at["scores"][blank]).max() < 1e-6 < np.abs(at["scores"]).max()
    assert at["full"] == pytest.approx(source["m"], abs=1e-9)


@pytest.mark.parametrize("arch", ["qwen2_5_vl", "gemma3", "internvl"])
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
    make_dataset(tmp_path)
    cfg = yaml.safe_load((wb.ROOT / "configs/whitebox/all_pairs.yaml").read_text(
        encoding="utf-8"))
    cfg["selection"].pop("step2_run")
    cfg["analysis"] |= {"min_delta": 0.0, "example_figures": 2, "regions": 8,
                        "modes": ["contrastive", "single_image"]}
    path = tmp_path / "all_pairs.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    kw = dict(model="qwen2_5_vl_7b", results_root=tmp_path / "out", root=tmp_path, echo=False)
    first = wb.run_whitebox(path, max_examples=3, **kw)
    assert first["counts"]["run"] == 3
    done = wb.run_whitebox(path, resume=True, **kw)
    assert done["status"] == "ok"
    assert done["counts"] == {"selected": 8, "run": 5, "skipped_done": 3, "errors": 0}
    run = done["run_dir"]
    assert run.name == "all_pairs_v2_qwen2_5_vl_7b"
    ex = pd.read_csv(run / "examples.csv")
    assert len(ex) == 8 and (ex["status"] == "ok").all()
    contrastive = 8 if arch == "gemma3" else 6  # Qwen skips it for the two-shape pair
    assert ex["m_clean"].notna().sum() == contrastive
    table = pd.read_csv(run / "summary.csv")
    top = table[(table["group"] == "all")].set_index("metric")
    assert top.loc["correct", "n_examples"] == 8 and top.loc["gap", "n_pairs"] == 4
    assert top.loc["contrastive_0.1_top", "n_examples"] == contrastive
    timing = json.loads((run / "timing.json").read_text())
    assert timing["examples_timed"] == 8 and timing["seconds_per_forward_pass"] > 0
    assert (run / "figures/technical/summary.png").stat().st_size > 10_000
    # one map per image and statement, and the comparison of an image's two maps
    assert top.loc["same_image_map_corr", "n_examples"] == 8
    tok = pd.read_csv(run / "single_image_tokens.csv")
    assert tok.groupby(["example_id", "image_role"]).ngroups == 16
    with_figures = [d for d in (run / "examples").iterdir()
                    if (d / "explained.png").exists()]
    assert 2 <= len(with_figures) < 8
    # rebuilt from the per-example files alone, as after a job that hit its time limit
    for name in ("summary.csv", "timing.json", "examples.csv", "figures/results.png"):
        (run / name).unlink()
    wb.write_tables(run)
    pd.testing.assert_frame_equal(pd.read_csv(run / "summary.csv"), table)
    assert (run / "figures/results.png").exists() and (run / "results.csv").exists()
    # a run copied without its example folders: figures of chosen examples from its tables
    import shutil

    shutil.copytree(run, tmp_path / "copy", ignore=shutil.ignore_patterns("examples"))
    copy = tmp_path / "copy"
    paths = wb.render_figures(copy, tmp_path, only=["p-1", "p-2__descA__tf_v1"])
    assert sorted(d.name for d in (copy / "examples").iterdir()) == [
        "p-1__descA__tf_v1", "p-1__descB__tf_v1", "p-2__descA__tf_v1"]
    assert sum(p.name == "explained.png" for p in paths) == 3
    for name in ("single_image_tokens.csv", "single_image_patching.csv"):
        mine = pd.read_csv(copy / "examples/p-1__descA__tf_v1" / name)
        pd.testing.assert_frame_equal(
            mine, pd.read_csv(run / "examples/p-1__descA__tf_v1" / name), check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_csv(copy / "summary.csv"), table)  # untouched


def test_split_run_gives_the_same_results(tmp_path, monkeypatch):
    """Three jobs sharing one run directory: every example once, the summary written by the
    last one, and the same numbers as a single job."""
    import pandas as pd
    import yaml

    from interpretability.model import LoadedModel

    model, proc, _, _ = setup("qwen2_5_vl")
    model.generation_config.pad_token_id = 0
    lm = LoadedModel(name="tiny", cfg={"model_id": "tiny"}, model=model, processor=proc,
                     tokenizer=proc.tokenizer, device="cpu", dtype_name="float64",
                     image_token_id=IMG, answer_ids={"True": TRUE, "False": FALSE},
                     adapter=proc.adapter)
    monkeypatch.setattr(wb, "load_model", lambda *a: lm)
    make_dataset(tmp_path)
    cfg = yaml.safe_load((wb.ROOT / "configs/whitebox/all_pairs.yaml").read_text(
        encoding="utf-8"))
    cfg["selection"].pop("step2_run")
    cfg["analysis"] |= {"min_delta": 0.0, "example_figures": 0, "regions": 8}
    path = tmp_path / "all_pairs.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    kw = dict(model="qwen2_5_vl_7b", root=tmp_path, echo=False)
    one = wb.run_whitebox(path, results_root=tmp_path / "one", **kw)
    counts = []
    for k in (2, 3, 1):
        part = wb.run_whitebox(path, results_root=tmp_path / "split", resume=True,
                               shard=f"{k}/3", **kw)
        counts.append(part["counts"]["run"])
        assert (part["run_dir"] / "summary.csv").exists() is (k == 1)  # the last one
    assert sorted(counts) == [2, 3, 3]
    a, b = (pd.read_csv(d / "summary.csv") for d in (one["run_dir"], part["run_dir"]))
    pd.testing.assert_frame_equal(a, b, rtol=1e-4)
    with pytest.raises(ValueError):
        wb.run_whitebox(path, results_root=tmp_path / "x", shard="4/3", **kw)


@pytest.mark.parametrize("name", ["all_models_manual", "all_models_step2", "all_pairs",
                                  "check_40", "sample_200", "check_40_atp",
                                  "sample_200_atp", "compare_blur", "compare_atp"])
def test_one_config_serves_every_model(name):
    path = wb.ROOT / f"configs/whitebox/{name}.yaml"
    models = ["gemma3_12b", "qwen2_5_vl_3b", "qwen2_5_vl_7b", "qwen2_5_vl_32b", "qwen3_vl_4b",
              "qwen3_vl_8b", "qwen3_vl_32b", "qwen3_vl_30b_a3b", "qwen3_vl_2b", "gemma3_4b",
              "internvl3_5_8b", "internvl3_5_14b"]
    cfgs = [wb.load_config(path, m) for m in models]
    assert len({c["run_id"] for c in cfgs}) == len(models)
    assert all(c["prompt_id"] == "tf_v1" for c in cfgs)
    for m, c in zip(models, cfgs, strict=True):
        assert load_model_config(m) and c["model"] == m
        step2 = c["selection"]["step2_run"]
        assert step2 is None if m in ("qwen3_vl_2b", "gemma3_4b") else m in step2
    with pytest.raises(ValueError):
        wb.load_config(path)  # no --model
    assert margin(torch.zeros(10), [1], [2]) == 0
