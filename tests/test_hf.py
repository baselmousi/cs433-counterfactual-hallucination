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


# --- real model (opt-in) --------------------------------------------------------------------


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
    assert "True" in backend.versions()["answer_token_ids"]
