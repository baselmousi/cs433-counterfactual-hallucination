"""Tests for benchmark.items (written before the implementation)."""

import hashlib
import json

import pytest

from benchmark import dataset as ds
from benchmark.items import BLANK, Item, Prompt, build_items, load_prompt

TF_PROMPT = Prompt(
    prompt_id="tf_test",
    condition="tf",
    answer_set=("T", "F"),
    template='Statement: "{statement}" True or False?',
)
FC_PROMPT = Prompt(
    prompt_id="fc_test",
    condition="fc",
    answer_set=("A", "B"),
    template="Which matches?\nA. {option_a}\nB. {option_b}",
)


def pair(pid="p-1", **overrides):
    p = {"pair_id": pid}
    for s in "AB":
        p |= {
            f"description_{s}": f"Desc {s} of {pid}.",
            f"statement_{s}": f"This image shows desc {s} of {pid}.",
            f"image_{s}": f"data/images/{pid}_{s}.jpg",
            f"image_source_{s}": "pilot_original",
        }
    return p | overrides


PAIRS = [pair("p-1"), pair("p-2")]


def by_id(items):
    return {it.item_id: it for it in items}


# --- tf -------------------------------------------------------------------------------------


def test_tf_items():
    items = build_items(PAIRS, "tf", TF_PROMPT)
    assert [it.role for it in items] == ["AA", "AB", "BB", "BA"] * 2
    assert [it.gold for it in items[:4]] == ["T", "F", "T", "F"]
    ab = by_id(items)["tf|tf_test|p-1|AB"]
    assert ab.images == ["data/images/p-1_A.jpg"]
    assert ab.text == 'Statement: "This image shows desc B of p-1." True or False?'
    assert ab.condition == "tf"
    assert ab.prompt_id == "tf_test"
    assert ab.pair_id == "p-1"
    assert ab.answer_set == ["T", "F"]
    ba = by_id(items)["tf|tf_test|p-2|BA"]
    assert ba.images == ["data/images/p-2_B.jpg"]
    assert "desc A of p-2" in ba.text


def test_statement_is_used_as_stored():
    p = pair(statement_A="This image shows Something Odd.")
    items = by_id(build_items([p], "tf", TF_PROMPT))
    assert "This image shows Something Odd." in items["tf|tf_test|p-1|AA"].text


def test_item_ids_are_unique():
    for cond, prompt in [("tf", TF_PROMPT), ("blank", TF_PROMPT), ("text_only", TF_PROMPT),
                         ("fc", FC_PROMPT)]:
        items = build_items(PAIRS, cond, prompt)
        assert len({it.item_id for it in items}) == len(items)


# --- blank and text_only --------------------------------------------------------------------


def test_blank_items():
    items = build_items(PAIRS, "blank", TF_PROMPT)
    assert [it.role for it in items] == ["XA", "XB"] * 2
    assert all(it.gold == "F" for it in items)
    xb = by_id(items)["blank|tf_test|p-1|XB"]
    assert xb.images == [BLANK]
    assert xb.meta["blank_like"] == "data/images/p-1_B.jpg"
    assert "desc B of p-1" in xb.text


def test_text_only_items():
    items = build_items(PAIRS, "text_only", TF_PROMPT)
    assert [it.role for it in items] == ["NA", "NB"] * 2
    assert all(it.gold == "F" for it in items)
    na = by_id(items)["text_only|tf_test|p-2|NA"]
    assert na.images == []
    assert "desc A of p-2" in na.text


# --- fc -------------------------------------------------------------------------------------


def test_fc_items():
    items = build_items(PAIRS, "fc", FC_PROMPT)
    assert len(items) == 8
    ids = by_id(items)
    a_ab = ids["fc|fc_test|p-1|A|order=AB"]
    assert a_ab.images == ["data/images/p-1_A.jpg"]
    assert a_ab.text == "Which matches?\nA. Desc A of p-1.\nB. Desc B of p-1."
    assert a_ab.gold == "A"
    assert a_ab.meta == {"order": "AB", "options": {"A": "Desc A of p-1.", "B": "Desc B of p-1."}}
    a_ba = ids["fc|fc_test|p-1|A|order=BA"]
    assert a_ba.text == "Which matches?\nA. Desc B of p-1.\nB. Desc A of p-1."
    assert a_ba.gold == "B"
    assert ids["fc|fc_test|p-1|B|order=AB"].gold == "B"
    assert ids["fc|fc_test|p-1|B|order=BA"].gold == "A"
    assert ids["fc|fc_test|p-1|B|order=BA"].images == ["data/images/p-1_B.jpg"]
    assert a_ab.answer_set == ["A", "B"]


# --- errors ---------------------------------------------------------------------------------


def test_prompt_kind_must_match_condition():
    with pytest.raises(ValueError, match="fc"):
        build_items(PAIRS, "fc", TF_PROMPT)
    for cond in ("tf", "blank", "text_only"):
        with pytest.raises(ValueError):
            build_items(PAIRS, cond, FC_PROMPT)


def test_unknown_condition():
    with pytest.raises(ValueError, match="condition"):
        build_items(PAIRS, "cue_correct", TF_PROMPT)


def test_missing_image_raises_except_text_only():
    pairs = [pair("p-1"), pair("p-2", image_source_B=None)]
    for cond, prompt in [("tf", TF_PROMPT), ("blank", TF_PROMPT), ("fc", FC_PROMPT)]:
        with pytest.raises(ValueError, match="p-2"):
            build_items(pairs, cond, prompt)
    assert len(build_items(pairs, "text_only", TF_PROMPT)) == 4


def test_item_to_dict():
    it = build_items([pair()], "tf", TF_PROMPT)[0]
    d = it.to_dict()
    assert list(d) == ["item_id", "condition", "prompt_id", "pair_id", "role", "images", "text",
                       "gold", "answer_set", "meta"]
    assert isinstance(it, Item)


# --- prompt files ---------------------------------------------------------------------------


@pytest.mark.parametrize("prompt_id", ["tf_v0", "tf_v1", "tf_v2", "tf_v3"])
def test_tf_prompt_files(prompt_id):
    p = load_prompt(prompt_id)
    assert p.prompt_id == prompt_id
    assert p.condition == "tf"
    assert p.answer_set == ("T", "F")
    assert p.template.count("{statement}") == 1


def test_fc_prompt_file():
    p = load_prompt("fc_v1")
    assert p.condition == "fc"
    assert p.answer_set == ("A", "B")
    assert "{option_a}" in p.template and "{option_b}" in p.template


def test_unknown_prompt_raises():
    with pytest.raises(FileNotFoundError):
        load_prompt("no_such_prompt")


def test_pilot_pairs_build():
    pairs = ds.load_pairs(ds.ROOT / "data/final/pairs_pilot.jsonl")
    n = len(pairs)
    assert n > 0
    assert len(build_items(pairs, "tf", load_prompt("tf_v1"))) == 4 * n
    assert len(build_items(pairs, "fc", load_prompt("fc_v1"))) == 4 * n


def test_load_pairs_unanimous_filter():
    path = ds.ROOT / "data/final/pairs_pilot.jsonl"
    all_pairs = ds.load_pairs(path)
    unan = ds.load_pairs(path, unanimous_only=True)
    assert 0 < len(unan) < len(all_pairs)
    assert all(p["in_unanimous_set"] for p in unan)


# --- abstain prompts ([T, F, U]) -------------------------------------------------------------


def test_abstain_prompt_file():
    p = load_prompt("tf_v1_abstain")
    assert p.condition == "tf"
    assert p.answer_set == ("T", "F", "U")
    assert p.template == (
        "Is the following statement about the image true, false, or are you unsure?\n"
        'Statement: "{statement}"\n'
        "Answer with one word: True, False, or Unsure."
    )


@pytest.mark.parametrize("condition", ["tf", "blank", "text_only"])
def test_abstain_items_carry_the_u_answer_set(condition):
    items = build_items(PAIRS, condition, load_prompt("tf_v1_abstain"))
    assert items and all(it.answer_set == ["T", "F", "U"] for it in items)
    assert all(it.prompt_id == "tf_v1_abstain" for it in items)


def write_prompt(tmp_path, condition, answer_set, template='S: "{statement}"'):
    if condition == "fc":
        template = "A. {option_a}\nB. {option_b}"
    text = (f"prompt_id: bad\ncondition: {condition}\nanswer_set: {answer_set}\n"
            f"template: |-\n  " + template.replace("\n", "\n  ") + "\n")
    (tmp_path / "bad.yaml").write_text(text)
    return tmp_path


@pytest.mark.parametrize(
    ("condition", "answer_set"),
    [("tf", "[T, U]"), ("tf", "[F, T, U]"), ("tf", "[T, F, X]"), ("tf", "[T, F, U, X]"),
     ("tf", "[A, B]"), ("fc", "[T, F, U]"), ("fc", "[A, B, U]")],
)
def test_bad_answer_set_is_rejected(tmp_path, condition, answer_set):
    with pytest.raises(ValueError, match="answer_set must be"):
        load_prompt("bad", write_prompt(tmp_path, condition, answer_set))


@pytest.mark.parametrize(("condition", "answer_set"), [("tf", "[T, F]"), ("tf", "[T, F, U]"),
                                                       ("fc", "[A, B]")])
def test_good_answer_set_loads(tmp_path, condition, answer_set):
    assert load_prompt("bad", write_prompt(tmp_path, condition, answer_set)).prompt_id == "bad"


# Items of the prompts already run on the cluster must not change (their results stay valid).
# sha256 over the item dicts (sort_keys JSON) of tf, blank and text_only on data/final/pairs.jsonl,
# computed on the code before abstain prompts were allowed (m9 commit 7cc640d).
GOLDEN_ITEMS = {
    "tf_v0": "81826eeed39053122bbdf49b55441b03eb26836c0c58a207e9c0102ffbee8af7",
    "tf_v1": "a121626bafe60323588a9647f28dc307649f44d9b27059bc296036380aa1446d",
}


def full_dataset_items(prompt_id):
    pairs = ds.load_pairs(ds.ROOT / "data/final/pairs.jsonl")
    return [it for c in ("tf", "blank", "text_only")
            for it in build_items(pairs, c, load_prompt(prompt_id))]


@pytest.mark.parametrize("prompt_id", sorted(GOLDEN_ITEMS))
def test_existing_prompt_items_unchanged(prompt_id):
    items = full_dataset_items(prompt_id)
    blob = json.dumps([it.to_dict() for it in items], sort_keys=True, ensure_ascii=False)
    assert hashlib.sha256(blob.encode()).hexdigest() == GOLDEN_ITEMS[prompt_id]
