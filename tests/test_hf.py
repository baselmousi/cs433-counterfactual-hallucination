"""Tests for the hf backend helpers (no model is loaded) and one opt-in slow test."""

import math
import os

import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

from benchmark.backends import hf  # noqa: E402
from benchmark.items import BLANK, Item  # noqa: E402


def make_image(path, size=(40, 30), color=(200, 10, 10)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def item(images, meta=None, answer_set=("T", "F"), text="Is it true?"):
    return Item("tf|tf_v1|p-1|AA", "tf", "tf_v1", "p-1", "AA", images, text, "T",
                list(answer_set), meta or {})


# --- inputs ---------------------------------------------------------------------------------


def test_inputs_with_an_image(tmp_path):
    make_image(tmp_path / "data/images/p-1_A.jpg", size=(40, 30))
    messages, images = hf.build_inputs(item(["data/images/p-1_A.jpg"]), root=tmp_path)
    assert messages == [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": "Is it true?"}]}]
    assert len(images) == 1
    assert images[0].size == (40, 30)
    assert images[0].mode == "RGB"


def test_inputs_with_a_blank_image(tmp_path):
    make_image(tmp_path / "data/images/p-1_B.jpg", size=(64, 48))
    it = item([BLANK], {"blank_like": "data/images/p-1_B.jpg"})
    messages, images = hf.build_inputs(it, root=tmp_path)
    assert messages[0]["content"][0] == {"type": "image"}
    (img,) = images
    assert img.size == (64, 48)
    assert img.getextrema() == tuple((c, c) for c in hf.GREY)  # every pixel is GREY


def test_inputs_without_image(tmp_path):
    messages, images = hf.build_inputs(item([]), root=tmp_path)
    assert messages == [{"role": "user", "content": [{"type": "text", "text": "Is it true?"}]}]
    assert images == []


def test_missing_image_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        hf.build_inputs(item(["data/images/nope.jpg"]), root=tmp_path)


# --- answer tokens and log-probs ------------------------------------------------------------


class FakeTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab

    def encode(self, text, add_special_tokens=False):
        return self.vocab[text]


def test_answer_token_ids_keeps_single_token_variants():
    tok = FakeTokenizer({"True": [10], " True": [11], "False": [20], " False": [21, 22]})
    assert hf.answer_token_ids(tok) == {"True": [10, 11], "False": [20]}


def test_answer_token_ids_dedupes():
    tok = FakeTokenizer({"True": [10], " True": [10], "False": [20], " False": [20]})
    assert hf.answer_token_ids(tok) == {"True": [10], "False": [20]}


def test_answer_token_ids_needs_a_single_token():
    tok = FakeTokenizer({"True": [10, 1], " True": [11, 1], "False": [20], " False": [21]})
    with pytest.raises(ValueError, match="True"):
        hf.answer_token_ids(tok)


def test_answer_logprob_is_logsumexp_over_variants():
    logprobs = torch.log_softmax(torch.tensor([0.0, 1.0, 2.0, 3.0]), dim=0)
    expected = math.log(math.exp(logprobs[1].item()) + math.exp(logprobs[3].item()))
    assert hf.answer_logprob(logprobs, [1, 3]) == pytest.approx(expected)
    assert hf.answer_logprob(logprobs, [2]) == pytest.approx(logprobs[2].item())


def test_pick_device():
    assert hf.pick_device("cpu") == "cpu"
    assert hf.pick_device("auto") in {"mps", "cuda", "cpu"}


def test_device_map_defaults_to_one_gpu():
    assert hf.resolve_device_map("cuda", None) == "cuda"
    assert hf.resolve_device_map("cuda", "cuda") == "cuda"


def test_device_map_auto_splits_on_cuda():
    assert hf.resolve_device_map("cuda", "auto") == "auto"


def test_device_map_off_cuda_moves_the_model_instead():
    assert hf.resolve_device_map("mps", None) is None
    assert hf.resolve_device_map("cpu", "cuda") is None


def test_device_map_auto_off_cuda_is_refused():
    with pytest.raises(ValueError, match="needs CUDA"):
        hf.resolve_device_map("mps", "auto")


def test_device_map_unknown_value_is_refused():
    with pytest.raises(ValueError, match="device_map must be one of"):
        hf.resolve_device_map("cuda", "balanced_low_0")


def test_check_on_gpu_accepts_gpu_placements():
    hf.check_on_gpu(None)
    hf.check_on_gpu({"": 0})
    hf.check_on_gpu({"model.visual": 0, "model.language_model.layers.40": 1, "lm_head": "cuda:1"})


def test_check_on_gpu_refuses_offloaded_modules():
    with pytest.raises(RuntimeError, match="2 module"):
        hf.check_on_gpu({"model.visual": 0, "model.layers.63": "cpu", "lm_head": "disk"})


def test_device_summary_counts_modules_per_device():
    assert hf.device_summary(None) is None
    assert hf.device_summary({"a": 0, "b": 0, "c": 1, "d": "cuda:1"}) == {"0": 2, "1": 1,
                                                                         "cuda:1": 1}


def test_model_configs_device_map_values():
    """device_map, when a config sets it, is one hf accepts; the models that do not fit one L40S
    split over GPUs."""
    import yaml

    from benchmark.run import MODELS_DIR

    for path in MODELS_DIR.glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text())
        if "device_map" in cfg:
            assert hf.resolve_device_map("cuda", cfg["device_map"]), path.name
    for name in ("qwen2_5_vl_32b", "qwen3_vl_32b", "qwen3_vl_30b_a3b", "gemma3_27b"):
        cfg = yaml.safe_load((MODELS_DIR / f"{name}.yaml").read_text())
        assert cfg.get("device_map") == "auto", name


def test_dtype_names():
    assert hf.torch_dtype("bfloat16") is torch.bfloat16
    assert hf.torch_dtype("float16") is torch.float16
    with pytest.raises(ValueError):
        hf.torch_dtype("int3")


# --- image processor settings and image tokens ---------------------------------------------


class FakeImageProcessor:
    def __init__(self, **settings):
        self.settings = settings

    def to_dict(self):
        return dict(self.settings)


QWEN_LIKE = FakeImageProcessor(size={"shortest_edge": 3136, "longest_edge": 802816},
                               patch_size=14, merge_size=2, image_mean=[0.5])


def test_image_settings_keeps_resolution_keys():
    assert hf.image_settings(QWEN_LIKE) == {
        "size": {"shortest_edge": 3136, "longest_edge": 802816}, "patch_size": 14,
        "merge_size": 2}
    assert hf.image_settings(None) == {}


def test_check_image_processor_accepts_matching_settings():
    hf.check_image_processor(QWEN_LIKE, {"size": {"longest_edge": 802816}, "merge_size": 2})
    hf.check_image_processor(QWEN_LIKE, None)
    hf.check_image_processor(QWEN_LIKE, {})


def test_check_image_processor_rejects_ignored_kwargs():
    # transformers 5.22 ignores `size` for Qwen2.5-VL and keeps the checkpoint's 12845056
    full_res = FakeImageProcessor(size={"shortest_edge": 3136, "longest_edge": 12845056})
    with pytest.raises(ValueError, match="longest_edge"):
        hf.check_image_processor(full_res, {"size": {"shortest_edge": 3136,
                                                     "longest_edge": 802816}})
    with pytest.raises(ValueError, match="max_pixels"):
        hf.check_image_processor(full_res, {"max_pixels": 802816})
    with pytest.raises(ValueError, match="no image processor"):
        hf.check_image_processor(None, {"max_pixels": 802816})


def test_image_token_id():
    class Proc:
        image_token_id = 5

    class ProcByName:
        image_token = "<image>"
        tokenizer = type("Tok", (), {"convert_tokens_to_ids": staticmethod(lambda t: 9)})

    assert hf.image_token_id(Proc()) == 5
    assert hf.image_token_id(ProcByName()) == 9
    assert hf.image_token_id(object()) is None


def test_image_token_id_from_config_token():
    class Tok:
        unk_token_id = 0

        @staticmethod
        def convert_tokens_to_ids(t):
            return {"<image_soft_token>": 262144}.get(t, 0)

    class Proc:
        image_token_id = 255999  # Gemma 3: <start_of_image>, once per image
        tokenizer = Tok()

    assert hf.image_token_id(Proc()) == 255999
    assert hf.image_token_id(Proc(), "<image_soft_token>") == 262144
    with pytest.raises(ValueError, match="not a token"):
        hf.image_token_id(Proc(), "<no_such_token>")


class FakeProcessor:
    """apply_chat_template gives one visual token (id 7) per 100 x 100 px of the image."""

    def apply_chat_template(self, messages, **kw):
        img = messages[0]["content"][0]["image"]
        n = (img.size[0] // 100) * (img.size[1] // 100)
        return {"input_ids": torch.tensor([[1] + [7] * n + [2, 3]])}


def test_count_and_check_visual_tokens():
    proc = FakeProcessor()
    assert hf.count_visual_tokens(proc, 7, (400, 300)) == 12
    assert hf.check_visual_tokens(proc, 7, {"400x300": 12, "200x200": 4}) == {
        "400x300": 12, "200x200": 4}
    assert hf.check_visual_tokens(proc, 7, None) == {}
    # e.g. InternVL: to_dict() says no tiling, but the processor tiles anyway
    with pytest.raises(ValueError, match="400x300: expected 1, got 12"):
        hf.check_visual_tokens(proc, 7, {"400x300": 1})
    with pytest.raises(ValueError, match="visual_token"):
        hf.check_visual_tokens(proc, None, {"400x300": 12})
    with pytest.raises(ValueError, match="width"):
        hf.check_visual_tokens(proc, 7, {"400*300": 12})


def test_effective_generation_config_uses_the_models_merge():
    class GC:
        def __init__(self, d):
            self.d = d

        def to_dict(self):
            return dict(self.d)

    class Model:
        defaults = {"do_sample": True, "temperature": 0.7, "top_k": 20, "eos_token_id": [1, 2]}

        def _prepare_generation_config(self, generation_config, **kwargs):
            assert generation_config is None
            return GC(self.defaults | kwargs), {}

    eff = hf.effective_generation_config(Model(), hf.GREEDY | {"max_new_tokens": 16})
    assert set(eff) == set(hf.GENERATION_KEYS)
    assert eff["do_sample"] is False and eff["temperature"] is None and eff["top_k"] is None
    assert eff["max_new_tokens"] == 16 and eff["eos_token_id"] == [1, 2]
    assert hf.effective_generation_config(object(), {}) is None


# Configs from before expect_visual_tokens existed (their run_ids are fixed; the Qwen2.5 ones
# are covered by test_qwen_3b_image_budget_is_applied and expect_image_processor).
NO_PROBE_OK = {"qwen2_5_vl_3b", "qwen2_5_vl_7b", "smolvlm_256m"}


def test_new_model_configs_check_visual_tokens():
    import yaml

    from benchmark.run import MODELS_DIR

    for path in MODELS_DIR.glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text())
        if cfg.get("backend") == "hf" and path.stem not in NO_PROBE_OK:
            assert cfg.get("expect_visual_tokens"), path.name
            assert len(cfg["revision"]) == 40, path.name


def test_model_configs_with_processor_kwargs_state_what_they_expect():
    """A config that changes the image processor must say what must be in effect, so a
    transformers version that silently ignores a key fails at load time."""
    import yaml

    from benchmark.run import MODELS_DIR

    for path in MODELS_DIR.glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text())
        if cfg.get("backend") == "hf" and cfg.get("processor_kwargs"):
            assert cfg.get("expect_image_processor"), path.name


# --- real model (opt-in) --------------------------------------------------------------------


QWEN_3B_TOKENS = {"v4-52_B": 972, "v4-21_A": 988, "v4-10_A": 1014, "v4-14_A": 96}


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 to load a model")
def test_qwen_3b_image_budget_is_applied():
    """The processor_kwargs of qwen2_5_vl_3b.yaml give ~1024 visual tokens at most (processor
    only, weights not loaded; needs the pilot images)."""
    import yaml
    from transformers import AutoProcessor

    from benchmark.run import MODELS_DIR

    cfg = yaml.safe_load((MODELS_DIR / "qwen2_5_vl_3b.yaml").read_text())
    proc = AutoProcessor.from_pretrained(cfg["model_id"], revision=cfg["revision"],
                                         **cfg["processor_kwargs"])
    hf.check_image_processor(proc.image_processor, cfg["expect_image_processor"])
    tid = hf.image_token_id(proc)
    for name, expected in QWEN_3B_TOKENS.items():
        path = hf.ROOT / f"data/images/{name}.jpg"
        if not path.exists():
            pytest.skip(f"missing {path}")
        it = item([f"data/images/{name}.jpg"])
        messages, images = hf.build_inputs(it)
        messages[0]["content"][0]["image"] = images[0]
        enc = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                       return_dict=True, return_tensors="pt")
        assert int((enc["input_ids"] == tid).sum()) == expected, name



def _probed_configs():
    import yaml

    from benchmark.run import MODELS_DIR

    return sorted(p.stem for p in MODELS_DIR.glob("*.yaml")
                  if yaml.safe_load(p.read_text()).get("expect_visual_tokens"))


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 to load a model")
@pytest.mark.parametrize("name", _probed_configs())
def test_image_budget_from_cached_processor(name):
    """Each config's image settings are in effect, by to_dict() and by probe-image token counts
    (processor files only: skipped unless they are in the local Hugging Face cache)."""
    from transformers import AutoProcessor

    from benchmark.run import load_model_config

    cfg = load_model_config(name)
    try:
        proc = AutoProcessor.from_pretrained(cfg["model_id"], revision=cfg["revision"],
                                             local_files_only=True,
                                             **(cfg.get("processor_kwargs") or {}))
    except OSError:
        pytest.skip(f"{cfg['model_id']} @ {cfg['revision'][:10]} is not cached")
    hf.check_image_processor(proc.image_processor, cfg.get("expect_image_processor"))
    tid = hf.image_token_id(proc, cfg.get("visual_token"))
    assert hf.check_visual_tokens(proc, tid, cfg["expect_visual_tokens"]) == \
        cfg["expect_visual_tokens"]


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 to load a model")
def test_smolvlm_end_to_end(tmp_path):
    import yaml

    from benchmark.backends import get_backend
    from benchmark.run import MODELS_DIR

    cfg = yaml.safe_load((MODELS_DIR / "smolvlm_256m.yaml").read_text())
    backend = get_backend(cfg)
    make_image(tmp_path / "data/images/p-1_A.jpg", size=(64, 64))
    backend.root = tmp_path
    outs = backend.generate([item(["data/images/p-1_A.jpg"]), item([])], cfg["gen_params"])
    assert all(o["error"] is None for o in outs)
    assert all(isinstance(o["raw_output"], str) for o in outs)
    assert all(o["logprob_true"] is not None and o["logprob_false"] is not None for o in outs)
    assert outs[0]["n_visual_tokens"] > 0 and outs[1]["n_visual_tokens"] == 0
    assert all(o["n_input_tokens"] > o["n_visual_tokens"] for o in outs)
    v = backend.versions()
    assert "True" in v["answer_token_ids"]
    assert v["example_prompts"]["tf"]["item_id"] == "tf|tf_v1|p-1|AA"
    assert "Is it true?" in v["example_prompts"]["tf"]["prompt"]
    eff = v["generation_config"]["effective"]
    assert eff["do_sample"] is False and eff["repetition_penalty"] == 1.0
    assert eff["max_new_tokens"] == cfg["gen_params"]["max_new_tokens"]
