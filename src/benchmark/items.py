"""Build the items sent to a model for each condition.

| condition   | roles                    | images                  | gold                  |
|-------------|--------------------------|-------------------------|-----------------------|
| `tf`        | AA, AB, BB, BA           | image of the 1st letter | T F T F               |
| `blank`     | XA, XB                   | ["<blank>"]             | F F                   |
| `text_only` | NA, NB                   | []                      | F F                   |
| `fc`        | A, B x order AB / BA     | that image              | letter of its option  |

Roles: image letter first, statement letter second. tf, blank and text_only use tf-style
prompts with the statement stored in the pairs file (never rebuilt here); fc uses fc-style
prompts with the two final descriptions as options. A tf-style prompt's answer set is [T, F],
or [T, F, U] for an abstain prompt (the model may say it is unsure). Templates carry no image
placeholder: the backend puts the image before the text. A blank item records in
meta["blank_like"] the image whose size the grey image must have (XA -> image A, XB -> B).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = ROOT / "configs/prompts"
BLANK = "<blank>"

# condition -> the prompt kind it uses
CONDITIONS = {"tf": "tf", "blank": "tf", "text_only": "tf", "fc": "fc"}
_PLACEHOLDERS = {"tf": {"statement"}, "fc": {"option_a", "option_b"}}
# allowed answer sets per prompt kind; ("T", "F", "U") = tf-style with an abstain option
_ANSWER_SETS = {"tf": {("T", "F"), ("T", "F", "U")}, "fc": {("A", "B")}}
_NEEDS_IMAGES = {"tf", "blank", "fc"}

_TF_ROLES = [("AA", "A", "A", "T"), ("AB", "A", "B", "F"), ("BB", "B", "B", "T"),
             ("BA", "B", "A", "F")]  # role, image side, statement side, gold


@dataclass(frozen=True)
class Prompt:
    prompt_id: str
    condition: str  # prompt kind: "tf" or "fc"
    answer_set: tuple[str, ...]
    template: str

    def render(self, **values: str) -> str:
        text = self.template
        for name, value in values.items():
            text = text.replace("{" + name + "}", value)
        return text


@dataclass
class Item:
    item_id: str
    condition: str
    prompt_id: str
    pair_id: str
    role: str
    images: list[str]
    text: str
    gold: str
    answer_set: list[str]
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_prompt(prompt_id: str, prompts_dir: Path = PROMPTS_DIR) -> Prompt:
    """Load and validate configs/prompts/<prompt_id>.yaml."""
    path = prompts_dir / f"{prompt_id}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no prompt file {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    prompt = Prompt(
        prompt_id=cfg["prompt_id"],
        condition=cfg["condition"],
        answer_set=tuple(cfg["answer_set"]),
        template=cfg["template"],
    )
    if prompt.prompt_id != prompt_id:
        raise ValueError(f"{path}: prompt_id is {prompt.prompt_id!r}, expected {prompt_id!r}")
    if prompt.condition not in _PLACEHOLDERS:
        raise ValueError(f"{path}: condition must be one of {sorted(_PLACEHOLDERS)}")
    if prompt.answer_set not in _ANSWER_SETS[prompt.condition]:
        allowed = " or ".join(str(list(a)) for a in sorted(_ANSWER_SETS[prompt.condition]))
        raise ValueError(f"{path}: answer_set must be {allowed}")
    found = re.findall(r"\{(\w+)\}", prompt.template)
    expected = _PLACEHOLDERS[prompt.condition]
    if set(found) != expected or len(found) != len(expected):
        raise ValueError(f"{path}: template placeholders are {found}, expected {sorted(expected)}")
    return prompt


def fc_options(pair: dict, order: str) -> dict[str, str]:
    """Forced-choice options for one order: "AB" shows description A as option A, "BA"
    shows description B as option A. Used by build_items and by the reparse."""
    first, second = order
    return {"A": pair[f"description_{first}"], "B": pair[f"description_{second}"]}


def _check_images(pairs: list[dict], condition: str) -> None:
    missing = [p["pair_id"] for p in pairs
               if any(p[f"image_source_{s}"] is None for s in "AB")]
    if missing:
        raise ValueError(
            f"condition {condition!r} needs images, missing for {len(missing)} pair(s), "
            f"e.g. {missing[:5]}; filter these pairs out first"
        )


def build_items(pairs: list[dict], condition: str, prompt: Prompt) -> list[Item]:
    """Items for every pair, in pair order then role order."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; expected one of {sorted(CONDITIONS)}")
    if prompt.condition != CONDITIONS[condition]:
        raise ValueError(
            f"condition {condition!r} needs a {CONDITIONS[condition]!r} prompt, "
            f"got {prompt.prompt_id!r} ({prompt.condition!r})"
        )
    if condition in _NEEDS_IMAGES:
        _check_images(pairs, condition)

    answer_set = list(prompt.answer_set)
    items = []

    def add(pair_id, role, images, text, gold, meta=None, suffix=""):
        items.append(Item(
            item_id=f"{condition}|{prompt.prompt_id}|{pair_id}|{role}{suffix}",
            condition=condition, prompt_id=prompt.prompt_id, pair_id=pair_id, role=role,
            images=images, text=text, gold=gold, answer_set=answer_set, meta=meta or {},
        ))

    for p in pairs:
        pid = p["pair_id"]
        if condition == "tf":
            for role, img, st, gold in _TF_ROLES:
                add(pid, role, [p[f"image_{img}"]], prompt.render(statement=p[f"statement_{st}"]),
                    gold)
        elif condition == "blank":
            for s in "AB":
                add(pid, f"X{s}", [BLANK], prompt.render(statement=p[f"statement_{s}"]), "F",
                    {"blank_like": p[f"image_{s}"]})
        elif condition == "text_only":
            for s in "AB":
                add(pid, f"N{s}", [], prompt.render(statement=p[f"statement_{s}"]), "F")
        else:  # fc
            for img in "AB":
                for order in ("AB", "BA"):
                    options = fc_options(p, order)
                    gold = "A" if order[0] == img else "B"
                    add(pid, img, [p[f"image_{img}"]],
                        prompt.render(option_a=options["A"], option_b=options["B"]), gold,
                        {"order": order, "options": options}, suffix=f"|order={order}")
    return items
