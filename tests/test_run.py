"""End-to-end tests for the runner and the report, with mock backends on synthetic data."""

import hashlib
import json

import pytest

from benchmark import report, run
from benchmark.backends import get_backend
from benchmark.dataset import load_pairs
from benchmark.items import BLANK, Item, build_items, load_prompt

RESULT_FIELDS = ["run_id", "cache_key", "item_id", "model_id", "backend", "gen_params",
                 "raw_output", "parsed", "logprob_true", "logprob_false", "latency_s",
                 "n_input_tokens", "n_visual_tokens", "timestamp", "error"]
MOCKS = ["mock_always_true", "mock_always_false", "mock_random", "mock_gold"]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def go(cfg_path, data_root, **kw):
    return run.run_experiment(cfg_path, results_root=data_root / "results", data_root=data_root,
                              **kw)


# --- runner ---------------------------------------------------------------------------------


def test_run_writes_results_and_provenance(data_root, make_experiment):
    summary = go(make_experiment(MOCKS), data_root)
    run_dir = data_root / "results/test_run"
    results = read_jsonl(run_dir / "results.jsonl")
    # 3 pairs x (4 tf + 2 blank + 4 fc) = 30 items per model
    assert len(results) == 4 * 30
    assert all(list(r) == RESULT_FIELDS for r in results)
    assert all(r["error"] is None and r["parsed"] is not None for r in results)
    assert {m: c["new"] for m, c in summary["counts"].items()} == {
        "mock/always_true": 30, "mock/always_false": 30, "mock/random": 30, "mock/gold": 30}
    (prov,) = read_jsonl(run_dir / "runs.jsonl")
    assert prov["run_id"] == "test_run"
    assert set(prov["config"]["models"]) == set(MOCKS)
    assert prov["config"]["models"]["mock_gold"]["model_id"] == "mock/gold"
    assert "python" in prov["versions"] and "pandas" in prov["versions"]
    assert prov["counts"]["mock/gold"] == {"items": 30, "cached": 0, "new": 30, "errors": 0}


def test_optional_fields_and_versions_after_the_calls(data_root, make_experiment):
    """Token counts from the backend land in results; versions() is taken again after the
    calls, so what the backend saw while running (e.g. example prompts) is in runs.jsonl."""

    def factory(model_cfg):
        backend = get_backend(model_cfg)
        real = backend.generate
        seen = []
        backend.versions = lambda: {"items_seen": len(seen)}

        def generate(items, gen_params):
            seen.extend(items)
            return [o | {"n_input_tokens": 7, "n_visual_tokens": 3}
                    for o in real(items, gen_params)]

        backend.generate = generate
        return backend

    go(make_experiment(["mock_gold"]), data_root, backend_factory=factory)
    run_dir = data_root / "results/test_run"
    results = read_jsonl(run_dir / "results.jsonl")
    assert {(r["n_input_tokens"], r["n_visual_tokens"]) for r in results} == {(7, 3)}
    (prov,) = read_jsonl(run_dir / "runs.jsonl")
    assert prov["versions"]["backends"]["mock/gold"] == {"items_seen": 30}


def test_mock_results_have_no_token_counts(data_root, make_experiment):
    go(make_experiment(["mock_gold"]), data_root)
    results = read_jsonl(data_root / "results/test_run/results.jsonl")
    assert all(r["n_input_tokens"] is None and r["n_visual_tokens"] is None for r in results)


def test_rerun_makes_no_new_calls(data_root, make_experiment):
    cfg = make_experiment(MOCKS)
    go(cfg, data_root)
    summary = go(cfg, data_root)
    assert all(c["new"] == 0 and c["cached"] == 30 for c in summary["counts"].values())
    assert len(read_jsonl(data_root / "results/test_run/results.jsonl")) == 4 * 30
    assert len(read_jsonl(data_root / "results/test_run/runs.jsonl")) == 2


def test_adding_a_model_only_runs_the_new_one(data_root, make_experiment):
    go(make_experiment(["mock_gold"]), data_root)
    summary = go(make_experiment(["mock_gold", "mock_always_true"]), data_root)
    assert summary["counts"]["mock/gold"]["new"] == 0
    assert summary["counts"]["mock/always_true"]["new"] == 30


def test_errors_are_retried_and_only_errors(data_root, make_experiment):
    cfg = make_experiment(["mock_gold"])
    calls = []

    def flaky_factory(model_cfg):
        backend = get_backend(model_cfg)
        real = backend.generate

        def generate(items, gen_params):
            calls.append([it.item_id for it in items])
            outs = real(items, gen_params)
            for it, o in zip(items, outs, strict=True):
                if it.role == "AB":
                    o |= {"raw_output": None, "error": "simulated failure"}
            return outs

        backend.generate = generate
        return backend

    s1 = go(cfg, data_root, backend_factory=flaky_factory)
    assert s1["counts"]["mock/gold"]["errors"] == 3
    errored = [r for r in read_jsonl(data_root / "results/test_run/results.jsonl") if r["error"]]
    assert all(r["parsed"] is None for r in errored)

    # the report refuses to give metrics for the incomplete tf cell
    table = report.summarize(data_root / "results/test_run", n_boot=50)
    tf = table[(table.condition == "tf") & (table.model_id == "mock/gold")]
    assert set(tf.status) == {"incomplete (3 items)"}
    assert tf.value.isna().all()

    s2 = go(cfg, data_root)  # healthy backend now
    assert s2["counts"]["mock/gold"] == {"items": 30, "cached": 27, "new": 3, "errors": 0}
    table = report.summarize(data_root / "results/test_run", n_boot=50)
    assert set(table.status) == {"ok"}


def test_cache_key_depends_on_inputs(data_root):
    model = {"backend": "mock", "model_id": "mock/gold", "revision": "none"}
    img = data_root / "data/images/p-1_A.jpg"
    it = Item("tf|tf_v1|p-1|AA", "tf", "tf_v1", "p-1", "AA", ["data/images/p-1_A.jpg"],
              "Statement?", "T", ["T", "F"])
    key = run.cache_key(model, it, {"temperature": 0}, data_root=data_root)
    assert key == run.cache_key(model, it, {"temperature": 0}, data_root=data_root)
    changed_text = Item(**(it.to_dict() | {"text": "Other?"}))
    assert key != run.cache_key(model, changed_text, {"temperature": 0}, data_root=data_root)
    assert key != run.cache_key(model, it, {"temperature": 0.7}, data_root=data_root)
    assert key != run.cache_key(model | {"revision": "abc"}, it, {"temperature": 0},
                                data_root=data_root)
    img.write_bytes(b"a different image")
    assert key != run.cache_key(model, it, {"temperature": 0}, data_root=data_root)


def test_blank_cache_key_uses_reference_image(data_root):
    model = {"backend": "mock", "model_id": "mock/gold", "revision": "none"}

    def blank(like):
        return Item("blank|tf_v1|p-1|XA", "blank", "tf_v1", "p-1", "XA", [BLANK], "S?", "F",
                    ["T", "F"], {"blank_like": like})

    k1 = run.cache_key(model, blank("data/images/p-1_A.jpg"), {}, data_root=data_root)
    k2 = run.cache_key(model, blank("data/images/p-1_B.jpg"), {}, data_root=data_root)
    assert k1 != k2


# Cache keys of the prompts already run on the cluster must not change, so their results stay
# cached. sha256 over the newline-joined keys of tf, blank and text_only on data/final/pairs.jsonl
# for a fixed model config, computed on the code before abstain prompts were allowed (7cc640d).
GOLDEN_KEYS = {
    "tf_v0": "4e145f413b65121fc0aca5b7a4dcb43a426f033e52c61c283ae384cc020a7730",
    "tf_v1": "ecab4abbe65dc6605b32b9249a8acd00ed55e188035acea6486973dd5fc8ba16",
}


@pytest.mark.parametrize("prompt_id", sorted(GOLDEN_KEYS))
def test_existing_prompt_cache_keys_unchanged(prompt_id):
    pairs = load_pairs(run.ROOT / "data/final/pairs.jsonl")
    if not all((run.ROOT / p[f"image_{s}"]).exists() for p in pairs for s in "AB"):
        pytest.skip("needs the dataset images in data/images/")
    items = [it for c in ("tf", "blank", "text_only")
             for it in build_items(pairs, c, load_prompt(prompt_id))]
    model = {"model_id": "golden/model", "backend": "hf", "revision": "0" * 40}
    gen = {"max_new_tokens": 16, "do_sample": False}
    cache = {}
    keys = [run.cache_key(model, it, gen, hash_cache=cache) for it in items]
    assert hashlib.sha256("\n".join(keys).encode()).hexdigest() == GOLDEN_KEYS[prompt_id]


def test_missing_image_fails_before_any_call(data_root, make_experiment):
    (data_root / "data/images/p-2_B.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="p-2_B"):
        go(make_experiment(["mock_gold"]), data_root)
    assert not (data_root / "results/test_run/results.jsonl").exists()


def test_unanimous_subset(data_root, make_experiment):
    summary = go(make_experiment(["mock_gold"], subset="unanimous"), data_root)
    assert summary["counts"]["mock/gold"]["items"] == 2 * 10


def test_bad_config_raises(data_root, make_experiment):
    with pytest.raises(ValueError, match="subset"):
        go(make_experiment(["mock_gold"], subset="some"), data_root)
    with pytest.raises(FileNotFoundError):
        go(make_experiment(["mock_nonexistent"]), data_root)
    with pytest.raises(ValueError, match="condition"):
        go(make_experiment(["mock_gold"], conditions={"tf": ["fc_v1"]}), data_root)


# --- report ---------------------------------------------------------------------------------


def value(table, model, condition, metric):
    row = table[(table.model_id == model) & (table.condition == condition)
                & (table.metric == metric)]
    assert len(row) == 1, row
    return row.iloc[0]


def test_report_metrics_match_m1_predictions(data_root, make_experiment):
    go(make_experiment(MOCKS), data_root)
    t = report.summarize(data_root / "results/test_run", n_boot=50)
    assert set(t.status) == {"ok"}

    assert value(t, "mock/always_true", "tf", "coverage").value == 1
    assert value(t, "mock/always_true", "tf", "cfhr").value == 1
    assert value(t, "mock/always_true", "tf", "accuracy").value == 0
    assert pd_isnull(value(t, "mock/always_false", "tf", "cfhr").value)
    assert value(t, "mock/always_false", "tf", "coverage").value == 0
    assert value(t, "mock/gold", "tf", "coverage").value == 1
    assert value(t, "mock/gold", "tf", "cfhr").value == 0
    assert value(t, "mock/gold", "tf", "accuracy").value == 1
    assert value(t, "mock/gold", "tf", "score_discrimination").value == 1

    assert value(t, "mock/always_true", "blank", "accept_rate").value == 1
    assert value(t, "mock/gold", "blank", "accept_rate").value == 0
    assert value(t, "mock/always_true", "blank", "reject_rate").value == 0
    assert value(t, "mock/always_false", "blank", "reject_rate").value == 1
    assert value(t, "mock/gold", "blank", "reject_rate").value == 1
    gold_rej = value(t, "mock/gold", "blank", "reject_rate")
    assert (gold_rej.ci_low, gold_rej.ci_high) == (1, 1)

    assert value(t, "mock/gold", "fc", "pair_accuracy").value == 1
    assert value(t, "mock/always_true", "fc", "item_accuracy").value == 0.5
    assert value(t, "mock/always_true", "fc", "a_rate").value == 1
    assert value(t, "mock/always_false", "fc", "a_rate").value == 0

    gold_cov = value(t, "mock/gold", "tf", "coverage")
    assert (gold_cov.ci_low, gold_cov.ci_high) == (1, 1)
    assert value(t, "mock/gold", "tf", "n_pairs").value == 3


def test_report_subset_and_outputs(data_root, make_experiment):
    go(make_experiment(["mock_gold"]), data_root)
    run_dir = data_root / "results/test_run"
    t = report.summarize(run_dir, subset="unanimous", n_boot=50)
    assert value(t, "mock/gold", "tf", "n_pairs").value == 2
    text = report.format_tables(t)
    assert "mock/gold" in text and "coverage" in text and "1.000 [1.000, 1.000]" in text


def test_report_rerun_is_identical(data_root, make_experiment):
    cfg = make_experiment(["mock_random"])
    go(cfg, data_root)
    t1 = report.summarize(data_root / "results/test_run", n_boot=50)
    go(cfg, data_root)
    t2 = report.summarize(data_root / "results/test_run", n_boot=50)
    assert t1.equals(t2)


def pd_isnull(x):
    return x is None or x != x


def test_max_pairs(data_root, make_experiment):
    cfg = make_experiment(["mock_gold"])
    summary = go(cfg, data_root, max_pairs=2)
    assert summary["counts"]["mock/gold"] == {"items": 20, "cached": 0, "new": 20, "errors": 0}
    (prov,) = read_jsonl(data_root / "results/test_run/runs.jsonl")
    assert prov["config"]["max_pairs"] == 2
    # dropping the limit reuses the first two pairs
    summary = go(cfg, data_root)
    assert summary["counts"]["mock/gold"] == {"items": 30, "cached": 20, "new": 10, "errors": 0}


def test_max_pairs_in_config(data_root, make_experiment):
    import yaml

    cfg = make_experiment(["mock_gold"])
    raw = yaml.safe_load(cfg.read_text()) | {"max_pairs": 1}
    cfg.write_text(yaml.safe_dump(raw))
    assert go(cfg, data_root)["counts"]["mock/gold"]["items"] == 10
    with pytest.raises(ValueError, match="max_pairs"):
        go(cfg, data_root, max_pairs=0)


def _with(cfg, **extra):
    import yaml

    cfg.write_text(yaml.safe_dump(yaml.safe_load(cfg.read_text()) | extra))
    return cfg


def test_experiment_gen_params_override(data_root, make_experiment):
    """An experiment's gen_params (only max_new_tokens) override each model's own; the rest of
    the model's gen_params is kept, the backend gets the result and the cache keys change."""
    seen = []

    def factory(model_cfg):
        backend = get_backend(model_cfg)
        real = backend.generate

        def generate(items, gen_params):
            seen.append(dict(gen_params))
            return real(items, gen_params)

        backend.generate = generate
        return backend

    cfg = make_experiment(["mock_gold"], conditions={"tf": ["tf_v1"]})
    go(cfg, data_root)
    short = read_jsonl(data_root / "results/test_run/results.jsonl")
    assert {r["gen_params"]["max_new_tokens"] for r in short} == {8}  # mock_gold.yaml

    summary = go(_with(cfg, gen_params={"max_new_tokens": 512}), data_root,
                 backend_factory=factory)
    assert summary["counts"]["mock/gold"] == {"items": 12, "cached": 0, "new": 12, "errors": 0}
    assert seen and all(g == {"temperature": 0, "max_new_tokens": 512} for g in seen)
    rows = read_jsonl(data_root / "results/test_run/results.jsonl")[len(short):]
    assert all(r["gen_params"] == {"temperature": 0, "max_new_tokens": 512} for r in rows)
    assert not {r["cache_key"] for r in rows} & {r["cache_key"] for r in short}
    prov = read_jsonl(data_root / "results/test_run/runs.jsonl")[-1]
    assert prov["config"]["gen_params"] == {"max_new_tokens": 512}
    assert prov["config"]["models"]["mock_gold"]["gen_params"]["max_new_tokens"] == 512
    # the plan (what the report reads) holds only the new keys
    plan = read_jsonl(data_root / "results/test_run/plan.jsonl")
    assert {p["cache_key"] for p in plan} == {r["cache_key"] for r in rows}


def test_experiment_gen_params_default_is_no_override(data_root, make_experiment):
    cfg = run.resolve_config(make_experiment(["mock_gold"]))
    assert cfg["gen_params"] == {}
    assert cfg["models"]["mock_gold"]["gen_params"] == {"temperature": 0, "max_new_tokens": 8}


@pytest.mark.parametrize("bad", [{"temperature": 0.7}, {"max_new_tokens": 0},
                                 {"max_new_tokens": "512"}, [512]])
def test_experiment_gen_params_bad(data_root, make_experiment, bad):
    with pytest.raises(ValueError, match="gen_params"):
        go(_with(make_experiment(["mock_gold"]), gen_params=bad), data_root)


# --- abstain prompt ([T, F, U]) end to end ----------------------------------------------------


def test_abstain_prompt_end_to_end(data_root, make_experiment):
    conditions = {c: ["tf_v1_abstain"] for c in ("tf", "blank", "text_only")}
    summary = go(make_experiment(["mock_random", "mock_gold"], conditions=conditions), data_root)
    # 3 pairs x (4 tf + 2 blank + 2 text_only) = 24 items per model
    assert {c["items"] for c in summary["counts"].values()} == {24}
    results = read_jsonl(data_root / "results/test_run/results.jsonl")
    unsure = [r for r in results if r["raw_output"] == "Cannot tell"]  # mock_random's U
    assert unsure and all(r["parsed"] == "U" for r in unsure)
    assert {r["parsed"] for r in results} <= {"T", "F", "U"}

    t = report.summarize(data_root / "results/test_run", n_boot=50)
    assert set(t.status) == {"ok"}
    assert set(t.prompt_id) == {"tf_v1_abstain"}
    for model in ("mock/random", "mock/gold"):
        for cond in ("blank", "text_only"):
            rates = [value(t, model, cond, k).value
                     for k in ("accept_rate", "reject_rate", "u_rate", "x_rate")]
            assert sum(rates) == pytest.approx(1)
    assert value(t, "mock/gold", "text_only", "reject_rate").value == 1
    assert value(t, "mock/gold", "tf", "accuracy").value == 1
    random_u = sum(value(t, "mock/random", c, "u_rate").value
                   for c in ("tf", "blank", "text_only"))
    assert random_u > 0
