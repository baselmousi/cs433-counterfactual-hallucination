"""Synthetic tests of the Step 3 white-box maths and bookkeeping (no model download).

These check the formulas, hooks and selection logic on toy tensors/models. They do NOT show that
the hooks work on a real VLM: that is what the CPU smoke run (configs/whitebox/
smoke_smolvlm_cpu.yaml) is for.
"""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from interpretability.adapters import VisualAdapter, VisualHook, check_pair_alignment  # noqa: E402
from interpretability.atp import attribution_scores, check_gradient, run_atp  # noqa: E402
from interpretability.metric import margin, recovery  # noqa: E402
from interpretability.patching import plan_interventions, ranking, run_interventions  # noqa: E402
from interpretability.selection import (  # noqa: E402
    build_examples,
    categorize,
    select_examples,
    step2_table,
)
from interpretability.vision import Vision  # noqa: E402

# --- toy model: "connector" -> visual tokens -> readout ---------------------------------------


class Toy(torch.nn.Module):
    """enc["x"] (1, n, d_in) -> connector Linear -> V (1, n, d) -> margin.
    linear=True: margin = <W, V> (AtP exact); else margin = sum tanh(<W_i, V_i>) + cross terms."""

    def __init__(self, n=6, d_in=4, d=3, linear=True, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.connector = torch.nn.Linear(d_in, d)
        with torch.no_grad():
            self.connector.weight.copy_(torch.randn(d, d_in, generator=g))
            self.connector.bias.copy_(torch.randn(d, generator=g))
        self.W = torch.nn.Parameter(torch.randn(n, d, generator=g))
        self.linear = linear
        self.requires_grad_(False)
        self.eval()

    def forward(self, enc):
        v = self.connector(enc["x"])[0]
        s = (self.W * v).sum(-1)
        if self.linear:
            return s.sum()
        return torch.tanh(s).sum() + 0.5 * torch.tanh(s[0] * s[-1])


def toy_inputs(n=6, d_in=4, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(1, n, d_in, generator=g)}, {"x": torch.randn(1, n, d_in, generator=g)}


# --- metric -----------------------------------------------------------------------------------


def test_margin_equals_step2_logprob_difference():
    z = torch.randn(50, generator=torch.Generator().manual_seed(0))
    t, f = [3, 7], [11]
    lp = torch.log_softmax(z, -1)
    step2 = float(torch.logsumexp(lp[t], 0)) - float(torch.logsumexp(lp[f], 0))
    assert math.isclose(float(margin(z, t, f)), step2, rel_tol=1e-6, abs_tol=1e-6)


def test_margin_single_token_is_logit_difference():
    z = torch.tensor([0.0, 2.0, -1.0])
    assert float(margin(z, [1], [2])) == pytest.approx(3.0)


def test_margin_is_differentiable():
    z = torch.randn(10, requires_grad=True)
    margin(z, [1, 2], [3]).backward()
    assert z.grad is not None and z.grad[1] > 0 and z.grad[3] < 0


def test_recovery_handles_small_denominators():
    assert recovery(1.0, 2.0, 0.5) == 0.5
    assert math.isnan(recovery(1.0, 0.1, 0.5))
    assert math.isnan(recovery(1.0, -0.3, 0.5))
    assert recovery(-1.0, -2.0, 0.5) == 0.5


# --- AtP --------------------------------------------------------------------------------------


def test_attribution_scores_formula():
    g = torch.tensor([[[1.0, 2.0], [0.5, -1.0]]])
    vc = torch.tensor([[[1.0, 1.0], [2.0, 0.0]]])
    vx = torch.tensor([[[0.0, 0.0], [1.0, 1.0]]])
    assert attribution_scores(g, vc, vx).tolist() == [3.0, 1.5]


def test_atp_is_exact_on_a_linear_model():
    model = Toy(linear=True)
    clean, corr = toy_inputs()
    res = run_atp(Vision(model, model.connector), clean, corr)
    with torch.no_grad():
        assert res.m_clean == pytest.approx(float(model(clean)), abs=1e-5)
        assert res.m_corr == pytest.approx(float(model(corr)), abs=1e-5)
    for i in range(6):  # single-token patch effect == A_i
        with torch.no_grad(), VisualHook(model.connector, "patch", res.v_clean, [i]):
            effect = float(model(corr)) - res.m_corr
        assert effect == pytest.approx(float(res.scores[i]), abs=1e-4)
    assert float(res.scores.sum()) == pytest.approx(res.delta, abs=1e-4)


def test_atp_gradient_is_wrt_visual_tokens_on_nonlinear_model():
    model = Toy(linear=False)
    clean, corr = toy_inputs()
    res = run_atp(Vision(model, model.connector), clean, corr)
    leaf = model.connector(corr["x"]).detach().requires_grad_(True)
    s = (model.W * leaf[0]).sum(-1)
    m = torch.tanh(s).sum() + 0.5 * torch.tanh(s[0] * s[-1])
    m.backward()
    assert torch.allclose(res.grad, leaf.grad, atol=1e-6)
    assert not model.W.requires_grad and model.W.grad is None  # parameters stay frozen


def test_check_gradient_rejects_missing_or_zero():
    with pytest.raises(RuntimeError):
        check_gradient(None)
    with pytest.raises(RuntimeError):
        check_gradient(torch.zeros(3))
    with pytest.raises(RuntimeError):
        check_gradient(torch.tensor([float("nan")]))


def test_atp_fails_when_margin_ignores_visual_tokens():
    model = Toy()

    def fwd(enc):
        model.connector(enc["x"])
        return model.W.sum() * 0 + torch.tensor(1.0)

    clean, corr = toy_inputs()
    with pytest.raises(RuntimeError):
        run_atp(Vision(fwd, model.connector), clean, corr)


# --- hooks and patching -----------------------------------------------------------------------


def test_patch_hook_replaces_only_selected_rows():
    model = Toy()
    clean, corr = toy_inputs()
    with torch.no_grad():
        vc = model.connector(clean["x"])
        vx = model.connector(corr["x"])
        with VisualHook(model.connector, "patch", vc, [1, 4]) as h:
            model(corr)
    out = h.value
    assert torch.equal(out[:, [1, 4]], vc[:, [1, 4]])
    keep = [0, 2, 3, 5]
    assert torch.equal(out[:, keep], vx[:, keep])
    assert h.calls == 1


def test_hook_is_removed_after_use():
    model = Toy()
    clean, corr = toy_inputs()
    with torch.no_grad():
        with VisualHook(model.connector, "capture"):
            pass
        assert len(model.connector._forward_hooks) == 0


def test_hook_refuses_two_calls_per_forward():
    model = Toy()
    clean, _ = toy_inputs()
    with torch.no_grad(), VisualHook(model.connector, "capture"):
        model.connector(clean["x"])
        with pytest.raises(RuntimeError):
            model.connector(clean["x"])


def test_ranking_follows_the_sign_of_delta():
    s = np.array([0.5, -2.0, 1.0, 0.0])
    assert ranking(s, +1.0).tolist() == [2, 0, 3, 1]
    assert ranking(s, -1.0).tolist() == [1, 3, 0, 2]


def test_plan_interventions_contents():
    scores = np.arange(30, dtype=float) - 10  # token 29 best, token 10 has |A| = 0
    ivs = plan_interventions(scores, delta=2.0, opts={"group_sizes": [5, 40]})
    kinds = [iv["kind"] for iv in ivs]
    assert kinds.count("top_single") == 5 and kinds.count("neg_single") == 2
    assert ivs[0]["tokens"] == [29]
    assert next(iv for iv in ivs if iv["kind"] == "neg_single")["tokens"] == [0]
    assert next(iv for iv in ivs if iv["intervention"] == "top_group_5")["tokens"] == \
        [29, 28, 27, 26, 25]
    assert "top_group_40" not in [iv["intervention"] for iv in ivs]  # larger than the grid
    assert next(iv for iv in ivs if iv["kind"] == "low_single")["tokens"] == [10]
    rnd = [iv["tokens"][0] for iv in ivs if iv["kind"] == "random_single"]
    assert len(rnd) == 5 and not set(rnd) & {29, 28, 27, 26, 25}
    assert ivs[-1]["kind"] == "all" and len(ivs[-1]["tokens"]) == 30
    again = plan_interventions(scores, delta=2.0, opts={"group_sizes": [5, 40]})
    assert again == ivs  # seeded


def test_averaged_gradient_accounts_for_the_whole_gap():
    """On a nonlinear model one gradient misses part of the gap; the average along the path
    from corrupted to clean accounts for all of it."""
    model = Toy(linear=False)
    clean, corr = toy_inputs()
    vision = Vision(model, model.connector)
    one, many = run_atp(vision, clean, corr, 1), run_atp(vision, clean, corr, 200)
    assert many.completeness == pytest.approx(1, abs=1e-3)
    assert abs(one.completeness - 1) > 0.02
    assert one.delta == pytest.approx(many.delta)


def test_regions_partition_the_image():
    for rows, cols, target in ((27, 36, 100), (16, 16, 100), (39, 26, 100), (8, 8, 100)):
        a = VisualAdapter("toy", "connector", rows, cols, "")
        grid, of = a.regions(target)
        sizes = np.bincount(of, minlength=grid.n_tokens)
        assert len(of) == a.n_tokens and (sizes > 0).all()
        assert 0.4 * target < grid.n_tokens < 2 * target
        for t in range(a.n_tokens):  # the region of a token covers (about) its place
            x0, y0, x1, y1 = a.cell_box(t)
            u0, v0, u1, v1 = grid.cell_box(int(of[t]))
            assert u0 - 1 / cols <= (x0 + x1) / 2 <= u1 + 1 / cols
            assert v0 - 1 / rows <= (y0 + y1) / 2 <= v1 + 1 / rows
    grid, of = VisualAdapter("toy", "connector", 27, 36, "").regions(100)
    assert (grid.rows, grid.cols) == (9, 12) and (np.bincount(of) == 9).all()
    grid, of = VisualAdapter("toy", "connector", 4, 5, "").regions(None)
    assert of.tolist() == list(range(20)) and (grid.rows, grid.cols) == (4, 5)


def test_patching_a_region_patches_all_its_tokens():
    model = Toy(linear=True)
    clean, corr = toy_inputs()
    vision = Vision(model, model.connector)
    res = run_atp(vision, clean, corr)
    region_of = np.array([0, 0, 1, 1, 2, 2])
    scores = np.bincount(region_of, weights=res.scores.numpy())
    rows = run_interventions(vision, corr, res.v_corr, res.v_clean, scores, res.m_clean,
                             res.m_corr, 0.0, {"group_sizes": [2]}, region_of=region_of)
    assert {r["n_tokens"] for r in rows if r["kind"] == "top_single"} == {2}
    for r in rows:  # linear model: the scores are exact, for every group
        assert r["patch_effect"] == pytest.approx(r["predicted_effect"], abs=1e-4)
    assert next(r for r in rows if r["kind"] == "all")["n_tokens"] == 6


def test_padding_mask_finds_the_grey_bars(tmp_path):
    from PIL import Image

    from interpretability.run import _padding_mask, _padding_stats

    img = np.full((120, 160, 3), 236, dtype=np.uint8)
    img[:, 40:120] = np.random.default_rng(0).integers(0, 200, (120, 80, 3))
    Image.fromarray(img).save(tmp_path / "bars.png")
    mask = _padding_mask(tmp_path / "bars.png", VisualAdapter("t", "c", 3, 4, ""))
    assert mask.reshape(3, 4).tolist() == [[True, False, False, True]] * 3
    assert _padding_stats(mask, np.ones(12)) == (0.5, 0.5)
    assert _padding_stats(mask, (~mask).astype(float)) == (0.5, 0.0)
    Image.fromarray(img[:, 40:120]).save(tmp_path / "full.png")
    none = _padding_mask(tmp_path / "full.png", VisualAdapter("t", "c", 3, 4, ""))
    assert not none.any() and np.isnan(_padding_stats(none, np.ones(12))[0])


def test_all_mode_subset(tmp_path):
    pairs = _pairs(10)
    chosen, table = select_examples(pairs, {"mode": "all"}, "tf_v1", None, tmp_path)
    assert len(chosen) == 20 and table["selected"].all()
    chosen, table = select_examples(pairs, {"mode": "all", "n_examples": 6}, "tf_v1", None,
                                    tmp_path)
    assert len(chosen) == 6 == table["selected"].sum()
    assert [e.pair_id for e in chosen[::2]] == [e.pair_id for e in chosen[1::2]]  # both sides
    assert chosen[0].pair_id == "p-1" and chosen[-1].pair_id == "p-10"
    for p in pairs[:4]:
        p["set"] = "batch1"
    chosen, _ = select_examples(pairs, {"mode": "all", "n_examples": {
        "pilot": 4, "batch1": 100}}, "tf_v1", None, tmp_path)
    assert [e.pair["set"] for e in chosen].count("batch1") == 8 and len(chosen) == 12


def test_random_controls_differ_between_examples():
    scores = np.arange(256, dtype=float)

    def draws(key):
        return [tuple(iv["tokens"]) for iv in plan_interventions(
            scores, 1.0, {"group_fracs": [0.02, 0.1]}, key) if iv["kind"] == "random_group"]

    a, b = draws("example-1"), draws("example-2")
    assert len(a) == 10 and {len(t) for t in a} == {5, 26}  # 5 draws of 2% and of 10%
    assert len(set(a)) == 10            # independent draws within an example
    assert not set(a) & set(b)          # and between examples
    assert a == draws("example-1")      # reproducible


def test_full_patch_recovers_clean_margin_on_toy():
    model = Toy(linear=False)
    clean, corr = toy_inputs()
    res = run_atp(Vision(model, model.connector), clean, corr)
    rows = run_interventions(Vision(model, model.connector), corr, res.v_corr,
                             res.v_clean, res.scores.numpy(),
                             res.m_clean, res.m_corr, min_delta=0.0,
                             opts={"group_sizes": [2]})
    full = next(r for r in rows if r["kind"] == "all")
    assert full["m_patched"] == pytest.approx(res.m_clean, abs=1e-5)
    assert full["recovery"] == pytest.approx(1.0, abs=1e-4)


# --- alignment --------------------------------------------------------------------------------


def test_alignment_check():
    a = VisualAdapter("toy", "connector", 2, 2, "")
    ids = torch.tensor([[1, 9, 9, 9, 9, 2]])
    enc = {"input_ids": ids, "pixel_values": torch.zeros(1, 3, 8, 8)}
    assert check_pair_alignment(a, enc, dict(enc), image_token_id=9) == []
    other = {"input_ids": torch.tensor([[1, 9, 9, 9, 9, 3]]),
             "pixel_values": torch.zeros(1, 3, 8, 8)}
    assert check_pair_alignment(a, enc, other, 9)
    bigger = {"input_ids": ids, "pixel_values": torch.zeros(1, 3, 16, 8)}
    assert check_pair_alignment(a, enc, bigger, 9)
    assert check_pair_alignment(VisualAdapter("toy", "c", 3, 3, ""), enc, dict(enc), 9)


def test_adapter_cells():
    a = VisualAdapter("toy", "connector", 4, 4, "")
    assert a.token_cell(6) == (1, 2)
    assert a.cell_box(6) == (0.5, 0.25, 0.75, 0.5)


def test_correlations_without_scipy():
    pytest.importorskip("matplotlib")
    import pandas as pd

    from interpretability.viz import _corr

    r, rho = _corr(pd.Series([1.0, 2, 3, 4]), pd.Series([1.0, 4, 9, 16]))
    assert rho == pytest.approx(1.0) and 0.9 < r < 1.0


def _text_problems(fig):
    """Pairs of texts whose boxes overlap, and texts that leave the figure."""
    import matplotlib.text

    fig.canvas.draw()
    # ticks outside the axis limits exist as invisible-in-practice artists: drop them
    hidden = set()
    for ax in fig.findobj(lambda o: hasattr(o, "get_xticklabels")):
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = sorted(lim)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - 1e-9 <= tick.get_loc() <= hi + 1e-9:
                    hidden |= {id(tick.label1), id(tick.label2)}
    boxes = [(t.get_text(), t.get_window_extent()) for t in fig.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip() and id(t) not in hidden
             and t.get_window_extent().width > 0]
    bad = []
    for i, (ta, a) in enumerate(boxes):
        if a.x0 < -1 or a.y0 < -1 or a.x1 > fig.bbox.x1 + 1 or a.y1 > fig.bbox.y1 + 1:
            bad.append(("cut off", ta))
        for tb, b in boxes[i + 1:]:
            if (min(a.x1, b.x1) - max(a.x0, b.x0) > 1
                    and min(a.y1, b.y1) - max(a.y0, b.y0) > 1):
                bad.append((ta, tb))
    return bad


def test_figures_have_no_overlapping_text(tmp_path, monkeypatch):
    """Gemma-sized grid (16x16), 20 examples, every category: no label overlaps another."""
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    import pandas as pd
    from PIL import Image

    from interpretability import viz

    problems = {}

    def check(fig, path):
        problems[path.name] = _text_problems(fig)
        plt.close(fig)
        return path

    monkeypatch.setattr(viz, "_save", check)
    a = VisualAdapter("toy", "connector", 16, 16, "")
    (tmp_path / "data/images").mkdir(parents=True)
    for s in "AB":
        Image.new("RGB", (60, 40), (90, 90, 90)).save(tmp_path / f"data/images/p-1_{s}.jpg")
    pair = _pairs(1)[0] | {"rationale_boxes_A": [[0, 0, 500, 500]], "rationale_boxes_B": []}
    rng = np.random.default_rng(0)
    cats = ["correct", "false_accept", "false_reject", "inverted", "unparsed"]
    exs, patches, si = [], [], []
    for n in range(20):
        eid, scores = f"web-{1000 + n}__descA__tf_v1", rng.normal(size=256) / 10
        mc, mx, mg = 3 + rng.normal(), -2 + rng.normal(), rng.normal()

        def frame(m0, m1, eid=eid, scores=scores):
            rows = []
            for iv in plan_interventions(scores, m1 - m0):
                pred = float(scores[iv["tokens"]].sum())
                eff = (m1 - m0) if iv["kind"] == "all" else 0.7 * pred + rng.normal() / 5
                rows.append(iv | {"n_tokens": len(iv["tokens"]), "predicted_effect": pred,
                                  "m_patched": m0 + eff, "patch_effect": eff,
                                  "recovery": eff / (m1 - m0)})
            return pd.DataFrame(rows).assign(example_id=eid)

        info = {"example_id": eid, "pair_id": f"web-{1000 + n}", "direction": "A",
                "category": cats[n % 5], "statement": "This image shows a pair of Ottoman "
                "nalın bath clogs.", "m_clean": mc, "m_corr": mx, "delta_m": mc - mx,
                "m_text_only": 0.4, "si_matching_m_grey": mg, "status": "ok", "n50_frac": 0.2,
                "si_matching_n50_frac": 0.25, "si_other_n50_frac": 0.3,
                "pos_attr_in_rationale_frac": 0.5, "rationale_area_frac": 0.25,
                "step2_clean_parsed": "T", "step2_corrupted_parsed": "F"}
        p = frame(mx, mc)
        single = {}
        for role, side, m in (("matching", "A", mc), ("other", "B", mx)):
            single[role] = {"support": scores, "order": ranking(scores, 1.0), "m_image": m,
                            "m_grey": mg, "effect": m - mg, "side": side,
                            "patch": frame(m, mg).assign(image_role=role).rename(columns={
                                "m_patched": "m_ablated",
                                "recovery": "evidence_removed_frac"})}
        exs.append(info)
        patches.append(p)
        si += [single[r]["patch"] for r in single]
    viz.plot_contrastive(tmp_path, tmp_path, info, pair, a, scores, ranking(scores, 1.0), p)
    viz.plot_single_image(tmp_path, tmp_path, info, pair, a, single)
    viz.plot_aggregate(tmp_path, pd.DataFrame(exs), pd.concat(patches), pd.concat(si))
    assert len(problems) == 9
    assert {k: v for k, v in problems.items() if v} == {}


def test_figures_render_on_synthetic_results(tmp_path):
    """Every figure function runs on synthetic data (layout only; not a model test)."""
    pytest.importorskip("matplotlib")
    import pandas as pd
    from PIL import Image

    from interpretability import viz
    from interpretability.patching import plan_interventions

    a = VisualAdapter("toy", "connector", 4, 4, "")
    for s in "AB":
        (tmp_path / "data/images").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (60, 40), (200, 50, 50) if s == "A" else (50, 50, 200)).save(
            tmp_path / f"data/images/p-1_{s}.jpg")
    pair = _pairs(1)[0] | {"rationale_boxes_A": [[0, 0, 500, 500]], "rationale_boxes_B": []}
    rng = np.random.default_rng(0)
    scores = rng.normal(size=16)

    def fake_patch(m0, m1, **cols):
        rows = []
        for iv in plan_interventions(scores, m1 - m0, {"group_sizes": [2, 4]}):
            pred = float(scores[iv["tokens"]].sum())
            eff = (m1 - m0) if iv["kind"] == "all" else 0.8 * pred
            rows.append(iv | {"n_tokens": len(iv["tokens"]), "predicted_effect": pred,
                              "m_patched": m0 + eff, "patch_effect": eff,
                              "recovery": eff / (m1 - m0)} | cols)
        return pd.DataFrame(rows).assign(example_id="p-1__descA__tf_v1")

    info = {"example_id": "p-1__descA__tf_v1", "pair_id": "p-1", "direction": "A",
            "category": "correct",
            "statement": "This shows A1.", "m_clean": 2.0, "m_corr": -1.0, "delta_m": 3.0,
            "m_text_only": 0.5, "si_matching_m_grey": 0.2, "step2_clean_parsed": "T"}
    order = ranking(scores, 3.0)
    patch = fake_patch(-1.0, 2.0)
    assert len(viz.plot_contrastive(tmp_path, tmp_path, info, pair, a, scores, order, patch)) == 2
    single = {}
    for role, side, m in (("matching", "A", 2.0), ("other", "B", -1.0)):
        p = fake_patch(m, 0.2, image_role=role).rename(columns={
            "m_patched": "m_ablated", "recovery": "evidence_removed_frac"})
        single[role] = {"support": scores, "order": order, "patch": p, "m_image": m,
                        "m_grey": 0.2, "effect": m - 0.2, "side": side}
    assert len(viz.plot_single_image(tmp_path, tmp_path, info, pair, a, single)) == 2
    ex = pd.DataFrame([info | {"status": "ok", "n50_frac": 0.3, "si_matching_n50_frac": 0.2,
                               "si_matching_m_image": 2.0, "si_other_m_image": -1.0,
                               "pos_attr_in_rationale_frac": 0.5, "rationale_area_frac": 0.25}])
    si_patch = pd.concat([single[r]["patch"] for r in single])
    out = viz.plot_aggregate(tmp_path / "fig", ex, patch, si_patch)
    assert {p.name for p in out} >= {"baseline_margins.png", "atp_vs_patching.png",
                                     "recovery_vs_k.png", "evidence_concentration.png",
                                     "rationale_box_mass.png"}


def test_rationale_coverage():
    pytest.importorskip("matplotlib")
    from interpretability.evidence import coverage as rationale_coverage

    a = VisualAdapter("toy", "connector", 2, 2, "")
    cov = rationale_coverage([[0, 0, 500, 500]], a, res=100)
    assert cov.tolist() == [1.0, 0.0, 0.0, 0.0]
    cov = rationale_coverage([[0, 0, 1000, 250]], a, res=100)
    assert cov.tolist() == [0.5, 0.5, 0.0, 0.0]


# --- selection from (fake) Step 2 results -----------------------------------------------------


def _pairs(n=3):
    out = []
    for i in range(1, n + 1):
        p = {"pair_id": f"p-{i}", "in_unanimous_set": i != n, "set": "pilot"}
        for s in "AB":
            p |= {f"description_{s}": f"Thing {s}{i}.", f"statement_{s}": f"This shows {s}{i}.",
                  f"image_{s}": f"data/images/p-{i}_{s}.jpg", f"image_source_{s}": "pilot_original",
                  f"rationale_valid_{s}": True}
        out.append(p)
    return out


def test_examples_pair_clean_and_corrupted_items_with_identical_text():
    ex = build_examples(_pairs(), "tf_v1")
    a = ex[("p-1", "A")]
    assert (a.clean.role, a.corrupted.role) == ("AA", "BA")
    assert a.clean.images == ["data/images/p-1_A.jpg"]
    assert a.corrupted.images == ["data/images/p-1_B.jpg"]
    assert a.clean.text == a.corrupted.text and "This shows A1." in a.clean.text
    b = ex[("p-1", "B")]
    assert (b.clean.role, b.corrupted.role) == ("BB", "AB")
    assert b.example_id == "p-1__descB__tf_v1"


def test_categorize():
    assert categorize("T", "F") == "correct"
    assert categorize("T", "T") == "false_accept"
    assert categorize("F", "F") == "false_reject"
    assert categorize("F", "T") == "inverted"
    assert categorize("U", "F") == "unparsed" and categorize(None, "F") == "unparsed"


def _fake_step2(run_dir, answers, model_id="org/model"):
    """answers: {(pair_id, role): parsed}; writes plan.jsonl and results.jsonl like Step 2."""
    run_dir.mkdir(parents=True)
    with (run_dir / "plan.jsonl").open("w") as pf, (run_dir / "results.jsonl").open("w") as rf:
        for k, ((pid, role), parsed) in enumerate(answers.items()):
            key = f"k{k}"
            item_id = f"tf|tf_v1|{pid}|{role}"
            pf.write(json.dumps({"model_id": model_id, "cache_key": key, "item_id": item_id,
                                 "condition": "tf", "prompt_id": "tf_v1", "pair_id": pid,
                                 "role": role, "order": None, "gold": "T" if role in
                                 ("AA", "BB") else "F", "in_unanimous_set": True}) + "\n")
            lt, lf = (-0.1, -2.5) if parsed == "T" else (-2.5, -0.1)
            rf.write(json.dumps({"cache_key": key, "item_id": item_id, "parsed": parsed,
                                 "logprob_true": lt, "logprob_false": lf, "error": None}) + "\n")


def test_step2_table_and_selection(tmp_path):
    answers = {("p-1", "AA"): "T", ("p-1", "BA"): "F", ("p-1", "BB"): "T", ("p-1", "AB"): "T",
               ("p-2", "AA"): "F", ("p-2", "BA"): "F", ("p-2", "BB"): "T", ("p-2", "AB"): "F",
               ("p-3", "AA"): "T", ("p-3", "BA"): "F", ("p-3", "BB"): "X", ("p-3", "AB"): "F"}
    _fake_step2(tmp_path / "results/s2", answers)
    t = step2_table(tmp_path / "results/s2", "tf_v1", "org/model")
    cat = {(r.pair_id, r.direction): r.category for r in t.itertuples()}
    assert cat == {("p-1", "A"): "correct", ("p-1", "B"): "false_accept",
                   ("p-2", "A"): "false_reject", ("p-2", "B"): "correct",
                   ("p-3", "A"): "correct", ("p-3", "B"): "unparsed"}
    row = t[(t.pair_id == "p-1") & (t.direction == "A")].iloc[0]
    assert row.step2_m_clean == pytest.approx(2.4) and row.step2_m_corrupted == pytest.approx(-2.4)
    with pytest.raises(ValueError):
        step2_table(tmp_path / "results/s2", "tf_v1", "other/model")

    sel = {"mode": "step2", "step2_run": "results/s2", "seed": 0,
           "per_category": {"correct": 2, "false_accept": 5}}
    chosen, table = select_examples(_pairs(), sel, "tf_v1", "org/model", tmp_path)
    cats = sorted(e.category for e in chosen)
    assert cats == ["correct", "correct", "false_accept"]
    assert len(table) == 6 and table["selected"].sum() == 3
    assert table["reason"].notna().all()  # every candidate says why (not) selected
    unparsed = table[table.example_id == "p-3__descB__tf_v1"].iloc[0]
    assert not unparsed.selected and "not requested" in unparsed.reason


def test_step2_table_attaches_blank_and_text_only_margins(tmp_path):
    answers = {("p-1", "AA"): "T", ("p-1", "BA"): "F", ("p-1", "BB"): "T", ("p-1", "AB"): "F"}
    run = tmp_path / "results/s2"
    _fake_step2(run, answers)
    with (run / "plan.jsonl").open("a") as pf, (run / "results.jsonl").open("a") as rf:
        for k, (cond, role, parsed) in enumerate([("blank", "XA", "F"),
                                                  ("text_only", "NA", "T")]):
            key, iid = f"c{k}", f"{cond}|tf_v1|p-1|{role}"
            pf.write(json.dumps({"model_id": "org/model", "cache_key": key, "item_id": iid,
                                 "condition": cond, "prompt_id": "tf_v1", "pair_id": "p-1",
                                 "role": role, "order": None, "gold": "F",
                                 "in_unanimous_set": True}) + "\n")
            lt, lf = (-0.1, -2.5) if parsed == "T" else (-2.5, -0.1)
            rf.write(json.dumps({"cache_key": key, "item_id": iid, "parsed": parsed,
                                 "logprob_true": lt, "logprob_false": lf, "error": None}) + "\n")
    t = step2_table(run, "tf_v1", "org/model").set_index("direction")
    assert t.loc["A", "step2_m_blank"] == pytest.approx(-2.4)
    assert t.loc["A", "step2_m_text_only"] == pytest.approx(2.4)
    assert t.loc["A", "step2_blank_item_id"] == "blank|tf_v1|p-1|XA"
    assert t.loc["B", "step2_m_blank"] is None or np.isnan(t.loc["B", "step2_m_blank"])


def test_grey_and_text_only_items_keep_the_text():
    from interpretability.run import grey_item, text_only_item

    ex = build_examples(_pairs(), "tf_v1")[("p-1", "A")]
    g = grey_item(ex.corrupted)
    assert g.images == ["<blank>"] and g.meta["blank_like"] == "data/images/p-1_B.jpg"
    assert g.text == ex.corrupted.text
    t = text_only_item(ex.clean)
    assert t.images == [] and t.text == ex.clean.text


def test_concentration():
    from interpretability.run import _concentration

    assert _concentration(np.array([10.0, 0, 0, 0])) == 0.25
    assert _concentration(np.array([1.0, 1, 1, 1])) == 0.5
    assert math.isnan(_concentration(np.zeros(4)))


def test_single_image_scores_are_gradient_times_image_minus_grey():
    """run_atp with source = grey and base = image gives A_abl; S = -A_abl = g . (V - V_grey),
    exact on a linear model, and greying out every token reaches m(grey)."""
    model = Toy(linear=True)
    grey, img = toy_inputs(seed=3)
    res = run_atp(Vision(model, model.connector), grey, img)
    s = -res.scores
    with torch.no_grad():
        v_img, v_grey = model.connector(img["x"]), model.connector(grey["x"])
    expected = (model.W * (v_img - v_grey)[0]).sum(-1)
    assert torch.allclose(s, expected, atol=1e-5)
    rows = run_interventions(Vision(model, model.connector), img, res.v_corr,
                             res.v_clean, res.scores.numpy(),
                             res.m_clean, res.m_corr, 0.0, {"group_sizes": [2]})
    full = next(r for r in rows if r["kind"] == "all")
    assert full["m_patched"] == pytest.approx(res.m_clean, abs=1e-5)  # = m(grey)
    assert full["recovery"] == pytest.approx(1.0, abs=1e-4)           # all evidence removed


def test_manual_selection_without_step2(tmp_path):
    sel = {"mode": "manual", "step2_run": "results/missing",
           "examples": [{"pair_id": "p-2", "direction": "B"}]}
    chosen, table = select_examples(_pairs(), sel, "tf_v1", "org/model", tmp_path)
    assert [e.example_id for e in chosen] == ["p-2__descB__tf_v1"]
    assert chosen[0].category == "unknown"
    with pytest.raises(FileNotFoundError):
        select_examples(_pairs(), {"mode": "step2", "step2_run": "results/missing"}, "tf_v1",
                        None, tmp_path)
    with pytest.raises(ValueError):
        select_examples(_pairs(), {"mode": "manual", "examples": [{"pair_id": "zz",
                                                                    "direction": "A"}]},
                        "tf_v1", None, tmp_path)
