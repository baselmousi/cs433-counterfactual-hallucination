"""Tests for benchmark.parse (written before the implementation)."""

import pytest

from benchmark.parse import parse, parse_fc, parse_tf

TF = ("T", "F")
TFU = ("T", "F", "U")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("True", "T"),
        ("False", "F"),
        ("true", "T"),
        ("false.", "F"),
        ("TRUE", "T"),
        ("**True**", "T"),
        ("  False\n", "F"),
        ("T", "T"),
        ("f.", "F"),
        ("Yes", "T"),
        ("yes, it is.", "T"),
        ("No, it does not.", "F"),
        ("Answer: False", "F"),
        ("The answer is: **true**.", "T"),
        ("The image shows a wooden boat with a lateen sail, so the statement is true.", "T"),
        ("Looking at the image, this statement is false because the shoes are Chinese.", "F"),
        ("This is not true.", "F"),
        ("The statement is not correct.", "F"),
        ("It isn't correct.", "F"),
        ("It’s not true.", "F"),
        ("Incorrect.", "F"),
        ("Correct", "T"),
        ("True or False? False", "F"),
        ("True/False: True", "T"),
        ("False. The image actually shows a baobab tree, which is true of Africa.", "F"),
        # InternVL3.5 (M7 smoke): a period, or an explanation cut off at max_new_tokens
        ("True.", "T"),
        ("True. The image shows a baobab tree, which is characterized by its", "T"),
        ("False. The image shows a pair of high-heeled sandals with straps, not", "F"),
        # Gemma 3 (M7 smoke): bold answer, then a markdown explanation
        ("**True**\n\nThe footwear in the image is clearly *geta*, which", "T"),
        ("**False**.\n\nHere’s why:\n\nThe image shows a pair of", "F"),
        ("**False**.\n\nThe image shows a **Dragon's Blood Tree**, not", "F"),
        ("False.\n\n**Explanation:**\n\nThe image shows a plain, gray background.", "F"),
        # tf_v0 (bare "<statement> True or False?"): plausible short answers and echoes
        ("False", "F"),
        ("The statement is false.", "F"),
        ("The statement is true.", "T"),
        ("True or False? True", "T"),
        ("True or False? False.", "F"),
        ("This image shows a wooden boat with a lateen sail. True", "T"),
        ("True or False?", "X"),
        ("The image shows a mountain.", "X"),
        ("", "X"),
        (None, "X"),
        ("I'm not sure about this.", "X"),
        ("Cannot tell.", "X"),
        ("Trueish", "X"),
        ("Nonetheless", "X"),
    ],
)
def test_parse_tf(raw, expected):
    assert parse_tf(raw, TF) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Cannot tell", "U"),
        ("cannot tell.", "U"),
        ("I can't tell from the image.", "U"),
        ("It cannot be determined from the image.", "U"),
        ("Unsure", "U"),
        ("I am not sure, but probably true.", "U"),
        ("True", "T"),
        ("Not true", "F"),
    ],
)
def test_parse_tf_with_uncertainty(raw, expected):
    assert parse_tf(raw, TFU) == expected



# --- abstain prompt (tf_v1_abstain: "Answer with one word: True, False, or Unsure.") --------

ABSTAIN_U = ["Unsure", "Unsure.", "**Unsure**", "unsure", "I'm not sure", "I’m not sure.",
             "Not sure.", "Uncertain.", "I cannot tell.", "Can't tell", "Cannot determine.",
             "I can't say.", "It cannot be determined."]


@pytest.mark.parametrize("raw", ABSTAIN_U)
def test_abstain_words_give_u_when_u_is_allowed(raw):
    assert parse_tf(raw, TFU) == "U"


@pytest.mark.parametrize("raw", ABSTAIN_U)
def test_abstain_words_give_x_when_u_is_not_allowed(raw):
    assert parse_tf(raw, TF) == "X"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("True", "T"), ("True.", "T"), ("False", "F"), ("False.", "F"), ("**False**", "F"),
     ("Not true.", "F")],
)
def test_true_false_still_work_with_u_allowed(raw, expected):
    assert parse_tf(raw, TFU) == expected
    assert parse_tf(raw, TF) == expected


@pytest.mark.parametrize("raw", ["I don't know", "Not certain", "Not certain."])
def test_other_hedges_are_unparseable(raw):
    # Not in the U patterns: X with or without U (kept as is; revisit from real outputs).
    assert parse_tf(raw, TFU) == "X"
    assert parse_tf(raw, TF) == "X"


def test_echoed_abstain_question_is_read_as_its_first_word():
    # KNOWN RISK, not fixed: only "true or false" / "true/false" echoes are stripped, so an echo
    # of "true, false, or unsure" leaves "true" as the first decisive word and the answer is T
    # whatever follows. Check abstain raw outputs for such echoes before trusting the T rate.
    assert parse_tf("The statement is true, false, or unsure? False.", TFU) == "T"
    assert parse_tf("True, false, or unsure? Unsure.", TFU) == "T"


OPTIONS = {"A": "A pair of Ottoman nalın bath clogs.", "B": "A pair of Japanese geta."}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("A", "A"),
        ("B", "B"),
        ("B.", "B"),
        ("**A**", "A"),
        ("(a)", "A"),
        ("(B)", "B"),
        ("b)", "B"),
        ("Option B.", "B"),
        ("option a", "A"),
        ("The answer is A.", "A"),
        ("Answer: B", "B"),
        ("It is a geta, so B", "B"),
        ("The image shows a pair of geta, so the answer is B.", "B"),
        ("A. A pair of Ottoman nalın bath clogs.", "A"),
        ("", "X"),
        (None, "X"),
        ("Neither description fits.", "X"),
        ("a", "X"),
    ],
)
def test_parse_fc(raw, expected):
    assert parse_fc(raw) == expected


def test_parse_fc_echoed_option_text():
    # Without the options, the leading article "A" would be read as the letter A.
    assert parse_fc("A pair of Japanese geta.", OPTIONS) == "B"
    assert parse_fc("a pair of japanese geta", OPTIONS) == "B"
    assert parse_fc("A pair of Ottoman nalın bath clogs.", OPTIONS) == "A"


def test_parse_dispatches_on_answer_set():
    assert parse("Yes", ["T", "F"]) == "T"
    assert parse("Cannot tell", ["T", "F", "U"]) == "U"
    assert parse("Option B", ["A", "B"]) == "B"
    assert parse("A pair of Japanese geta.", ["A", "B"], OPTIONS) == "B"


def test_parse_rejects_unknown_answer_set():
    with pytest.raises(ValueError):
        parse("True", ["Y", "N"])


@pytest.mark.parametrize("raw", [
    # verbatim fc outputs of the report runs: Qwen3-VL-8B web-3215, Gemma-3-27B web-1178, web-1206
    "Neither A nor B. The image shows people in the ocean with orange buo",
    "Neither A nor B perfectly matches the image. However, the style of the hut",
    "Neither A nor B accurately describes the image. The image shows a wooden flute,",
    "none of the options",
    "  NEITHER.",
])
def test_fc_refusal_prefix_is_x(raw):
    assert parse_fc(raw) == "X"
    assert parse_fc(raw, OPTIONS) == "X"


@pytest.mark.parametrize("raw, expected", [
    ("A. Neither of the other options fits", "A"),
    ("B, neither A", "B"),
])
def test_fc_refusal_word_later_does_not_count(raw, expected):
    assert parse_fc(raw) == expected
