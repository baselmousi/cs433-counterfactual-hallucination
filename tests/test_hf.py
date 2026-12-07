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
