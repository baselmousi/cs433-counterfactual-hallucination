"""Tests for the mock backend and the backend factory."""

import pytest

from benchmark.backends import get_backend
from benchmark.backends.base import Backend
from benchmark.items import Item
from benchmark.parse import parse


def item(item_id="tf|tf_v1|p-1|AB", gold="F", answer_set=("T", "F")):
    return Item(item_id=item_id, condition="tf", prompt_id="tf_v1", pair_id="p-1", role="AB",
                images=["x.jpg"], text="Statement?", gold=gold, answer_set=list(answer_set))


def mock(mode, **extra):
    cfg = {"backend": "mock", "model_id": f"mock/{mode}", "revision": "none", "mode": mode,
           "seed": 0, "supports_logprobs": False} | extra
    return get_backend(cfg)


TF_ITEMS = [item("tf|tf_v1|p-1|AA", "T"), item("tf|tf_v1|p-1|AB", "F")]
FC_ITEMS = [item("fc|fc_v1|p-1|A|order=AB", "A", ("A", "B")),
            item("fc|fc_v1|p-1|A|order=BA", "B", ("A", "B"))]


@pytest.mark.parametrize(
    ("mode", "tf_expected", "fc_expected"),
    [
        ("always_true", ["T", "T"], ["A", "A"]),
        ("always_false", ["F", "F"], ["B", "B"]),
        ("gold", ["T", "F"], ["A", "B"]),
    ],
)
def test_mock_modes(mode, tf_expected, fc_expected):
    b = mock(mode)
    assert isinstance(b, Backend)
    for items, expected in [(TF_ITEMS, tf_expected), (FC_ITEMS, fc_expected)]:
        outs = b.generate(items, {})
        assert [parse(o["raw_output"], it.answer_set) for o, it in zip(outs, items, strict=True)] \
            == expected
        assert all(o["error"] is None for o in outs)
        assert all(o["logprob_true"] is None for o in outs)


def test_mock_random_is_deterministic_per_item():
    items = [item(f"tf|tf_v1|p-{i}|AA", "T") for i in range(50)]
    a = [o["raw_output"] for o in mock("random").generate(items, {})]
    b = [o["raw_output"] for o in mock("random").generate(list(reversed(items)), {})]
    assert a == list(reversed(b))  # same answer per item, whatever the order
    assert {"True", "False"} == set(a)
    c = [o["raw_output"] for o in mock("random", seed=1).generate(items, {})]
    assert a != c


def test_mock_logprobs_agree_with_answer():
    outs = mock("gold", supports_logprobs=True).generate(TF_ITEMS, {})
    (aa, ab) = outs
    assert aa["logprob_true"] > aa["logprob_false"]
    assert ab["logprob_true"] < ab["logprob_false"]
    fc_out = mock("gold", supports_logprobs=True).generate(FC_ITEMS, {})
    assert all(o["logprob_true"] is None for o in fc_out)


def test_backend_attributes():
    b = mock("gold", supports_logprobs=True)
    assert b.model_id == "mock/gold"
    assert b.revision == "none"
    assert b.supports_logprobs is True
    assert b.name == "mock"


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="mode"):
        mock("sometimes")


@pytest.mark.parametrize("name", ["nope", "vllm", "openai", "gemini", "anthropic"])
def test_unknown_backend_raises(name):
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend({"backend": name, "model_id": "x"})
