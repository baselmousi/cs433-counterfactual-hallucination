"""Parse raw model output into T/F/U/X (true/false) or A/B/X (forced choice).

Rules: case-insensitive (except bare fc letters, see parse_fc), markdown and punctuation
ignored, the first decisive word or phrase wins, anything else is X (unparseable).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

# Echoes of the question, ignored before matching ("True or False? False" -> F).
_ECHOES = re.compile(r"\b(?:true\s*(?:/|or)\s*false|yes\s*(?:/|or)\s*no)\b")

_NEG = r"(?:not|isn't|is not|wasn't|aren't|doesn't seem)"
_TF_PATTERNS = [
    (re.compile(rf"\b{_NEG}\s+(?:true|correct|accurate|right)\b"), "F"),
    (re.compile(r"\b(?:false|no|incorrect|inaccurate)\b"), "F"),
    (re.compile(r"\b(?:true|yes|correct|accurate)\b"), "T"),
    (re.compile(r"\bcan(?:not|'t| not)\s+(?:tell|say|determine|be determined)\b"), "U"),
    (re.compile(r"\bimpossible to (?:tell|say|determine)\b"), "U"),
    (re.compile(r"\b(?:not sure|unsure|uncertain|unknown|undetermined)\b"), "U"),
]

_FC_PATTERNS = [
    re.compile(r"\boption\s*([ab])\b", re.IGNORECASE),
    re.compile(r"\(([ab])\)", re.IGNORECASE),
    re.compile(r"\b([ab])\)", re.IGNORECASE),
    re.compile(r"\b([AB])\b"),  # bare letters must be capitals: "a" is usually the article
]

# Outputs that start by refusing both options ("Neither A nor B ...") are X, not the first
# letter they mention. Matched on the stripped, lowercased output.
FC_REFUSAL_PREFIXES = ("neither", "none of")


def _clean(raw: str) -> str:
    """Drop markdown emphasis, straighten apostrophes, collapse whitespace."""
    text = re.sub(r"[*_`#]", "", raw).replace("’", "'")
    return " ".join(text.split())


def _norm_text(s: str) -> str:
    return re.sub(r"[^\w\s]", "", _clean(s).lower()).strip()


def parse_tf(raw: str | None, answer_set: Iterable[str] = ("T", "F")) -> str:
    """'True' / 'Yes' -> T, 'False' / 'No' / 'not true' -> F, 'Cannot tell' -> U (only if U
    is in answer_set, else X), anything else -> X."""
    if not raw or not raw.strip():
        return "X"
    allowed = set(answer_set)
    text = _clean(raw).lower()
    letters = re.sub(r"[^a-z]", "", text)
    if letters in {"t", "f"}:
        return letters.upper()
    text = _ECHOES.sub(" ", text)
    matches = [(m.start(), -len(m.group()), letter)
               for pattern, letter in _TF_PATTERNS for m in pattern.finditer(text)]
    if not matches:
        return "X"
    letter = min(matches)[2]
    return letter if letter in allowed else "X"


def parse_fc(raw: str | None, options: Mapping[str, str] | None = None) -> str:
    """Forced choice -> A, B or X.

    An output that starts with one of FC_REFUSAL_PREFIXES ("Neither A nor B ...",
    "None of the options") refuses both options and is X. If the whole output is one
    option's text, that option's letter wins (so an echoed "A pair of geta." is not read
    as the letter A). Otherwise the first of "option a", "(a)", "a)" or a stand-alone
    capital A / B wins.
    """
    if not raw or not raw.strip():
        return "X"
    if raw.strip().lower().startswith(FC_REFUSAL_PREFIXES):
        return "X"
    if options:
        echoed = [k for k, v in options.items() if _norm_text(v) == _norm_text(raw)]
        if len(echoed) == 1:
            return echoed[0]
    text = _clean(raw)
    matches = [(m.start(), m.group(1).upper())
               for pattern in _FC_PATTERNS for m in pattern.finditer(text)]
    return min(matches)[1] if matches else "X"


def parse(
    raw: str | None, answer_set: Iterable[str], options: Mapping[str, str] | None = None,
) -> str:
    """Dispatch on the item's answer set: {A, B} -> parse_fc, {T, F} or {T, F, U} -> parse_tf."""
    allowed = set(answer_set)
    if allowed == {"A", "B"}:
        return parse_fc(raw, options)
    if allowed in ({"T", "F"}, {"T", "F", "U"}):
        return parse_tf(raw, allowed)
    raise ValueError(f"unknown answer set {sorted(allowed)}")
