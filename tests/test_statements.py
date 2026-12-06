"""Tests for benchmark.statements (written before the implementation)."""

import pytest

from benchmark.statements import (
    LOWERCASE_FIRST_WORDS,
    capitalized_first_words,
    to_statement,
)


@pytest.mark.parametrize(
    ("desc", "statement"),
    [
        ("Ice cream cones.", "This image shows ice cream cones."),
        ("Wadi Rum.", "This image shows Wadi Rum."),
        ("A Senegalese riti.", "This image shows a Senegalese riti."),
        ("An Arabic dallah coffee pot.", "This image shows an Arabic dallah coffee pot."),
        ("The Nyatapola Temple.", "This image shows the Nyatapola Temple."),
        ("Traditional Andean cholita dress.", "This image shows traditional Andean cholita dress."),
        ("Japanese geta.", "This image shows Japanese geta."),
        ("Dragon's beard candy.", "This image shows dragon's beard candy."),
    ],
)
def test_to_statement(desc, statement):
    assert to_statement(desc) == statement


def test_first_word_with_trailing_punctuation():
    statement = to_statement("Shisha, mint tea and dates.")
    assert statement == "This image shows shisha, mint tea and dates."
    assert to_statement("Tzatziki.") == "This image shows tzatziki."


def test_one_word_description_kept_when_proper_noun():
    assert to_statement("Petra.") == "This image shows Petra."


def test_only_first_word_is_touched():
    assert to_statement("A The Ice.") == "This image shows a The Ice."


def test_word_must_match_exactly():
    # "Iceland" starts with "Ice" but is not in the set.
    assert to_statement("Iceland's coast.") == "This image shows Iceland's coast."


def test_articles_are_in_the_set():
    assert {"A", "An", "The"} <= LOWERCASE_FIRST_WORDS


def test_capitalized_first_words():
    descs = ["A cup.", "Wadi Rum.", "Petra.", "Ice cream.", "Wadi Rum."]
    assert capitalized_first_words(descs) == ["Petra", "Wadi"]
