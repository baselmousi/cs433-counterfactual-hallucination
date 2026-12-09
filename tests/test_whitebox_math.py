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
    res = run_atp(model, model.connector, clean, corr)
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
    res = run_atp(model, model.connector, clean, corr)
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
        run_atp(fwd, model.connector, clean, corr)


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


def test_full_patch_recovers_clean_margin_on_toy():
    model = Toy(linear=False)
    clean, corr = toy_inputs()
    res = run_atp(model, model.connector, clean, corr)
    rows = run_interventions(model, model.connector, corr, res.v_clean, res.scores.numpy(),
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


def test_rationale_coverage():
    pytest.importorskip("matplotlib")
    from interpretability.viz import rationale_coverage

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
