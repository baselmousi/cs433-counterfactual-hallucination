"""Turn final descriptions into statements ("This image shows ...").

statement = "This image shows " + description, where the description's first word is
lowercased only if it is in LOWERCASE_FIRST_WORDS (matched without a trailing "." or ",").
Statements are built once at dataset build time and stored in the pairs file.
"""

from __future__ import annotations

from collections.abc import Iterable

PREFIX = "This image shows "

# First words that are common nouns/adjectives and must be lowercased inside a statement.
# Code cannot tell these from proper nouns ("Wadi Rum", "Japanese"), so this set is
# maintained by hand. Extend it when new descriptions arrive (the builders print candidates).
LOWERCASE_FIRST_WORDS = {
    "A", "An", "The", "Traditional",
    "Dragon's", "Ice", "Shisha", "Tzatziki", "Empanadas", "Ful", "Palak", "Sumo",
    # Batch 1: common nouns and adjectives
    "Beef", "Beeswax-coated", "Brass", "Clay", "Colonial", "Dugout", "Henna", "Monochrome",
    "Painted", "Terraced",
    # Batch 1: borrowed names of dishes, objects, games and figures (common nouns in English)
    "Caretos", "Cotechino", "Gorodki", "Gukgung", "Karasumi", "Kimchi", "Kopi", "Lađa",
    "Mamulengo", "Seswaa", "Shakshuka", "Sjambok-style", "Teh", "Thareed", "Trulli",
}
# Kept capitalized on purpose (checked by hand): Eisstockschießen (German noun), Nsibidi
# (script name), Madhubani (place-derived style), Royal Stewart, Sandwich Harbour, Our Lady.


def first_word(desc: str) -> str:
    """The description's first word without a trailing "." or ","."""
    return desc.partition(" ")[0].rstrip(".,")


def to_statement(desc: str) -> str:
    """'A Senegalese riti.' -> 'This image shows a Senegalese riti.' (proper nouns untouched)."""
    first, _, rest = desc.partition(" ")
    if first.rstrip(".,") in LOWERCASE_FIRST_WORDS:
        desc = first[0].lower() + first[1:] + (" " + rest if rest else "")
    return PREFIX + desc


def capitalized_first_words(descs: Iterable[str]) -> list[str]:
    """First words kept capitalized, sorted; a human checks they are proper nouns/adjectives."""
    return sorted({first_word(d) for d in descs} - LOWERCASE_FIRST_WORDS)
