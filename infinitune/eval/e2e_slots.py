"""Which facts of an E2E restaurant description are missing, wrong or added, read from the text by patterns.

The published measure is ``(missing + wrong + added) / facts in the input`` (Dušek et al., 2019, arXiv 1911.03905). The patterns are checked
against answers labelled by hand (``tests/fixtures/e2e_slots_labelled.jsonl``); how often they report an error in the human-written reference
texts is the measure's own noise.

What counts as the same fact:
* a price or rating said on the same level counts as present ("less than £20" and "cheap"; "5 out of 5" and "high");
* "restaurant" for a place whose type was not given is a plain noun, not an added fact.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

ATTRIBUTES = ("name", "eatType", "food", "priceRange", "customer rating", "area", "near", "familyFriendly")

LEVELS = {
    "priceRange": {"cheap": "low", "less than £20": "low", "moderate": "mid", "£20-25": "mid", "high": "high", "more than £30": "high"},
    "customer rating": {"low": "low", "1 out of 5": "low", "average": "mid", "3 out of 5": "mid", "high": "high", "5 out of 5": "high"},
}

_FOOD = {
    "english": r"\b(?:english|british)\b", "french": r"\bfrench\b", "italian": r"\bitalian\b", "japanese": r"\bjapanese\b",
    "chinese": r"\bchinese\b", "indian": r"\bindian\b", "fast food": r"\bfast[\s-]?food\b",
}
_TYPE = {"pub": r"\bpubs?\b", "coffee shop": r"\bcoffee[\s-]?(?:shop|house)s?\b|\bcaf[eé]\b", "restaurant": r"\brestaurants?\b"}
_AREA = {
    "riverside": r"\briver[\s-]?side\b|\b(?:by|on|near|along|beside) (?:the )?river\b",
    "city centre": r"\bcity[\s-]?cent(?:re|er)\b|\b(?:cent(?:re|er)|heart|middle) of (?:the )?(?:city|town)\b|\btown cent(?:re|er)\b",
}

_NUMBER = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5"}
_STARS = re.compile(r"\b([1-5]|one|two|three|four|five)(?:[\s-]?stars?\b|\s*(?:out of|/)\s*(?:5|five)\b)", re.I)
#: words that give a level; which fact they speak of is decided by the nearest "rating" or "price" word
_LEVEL_WORDS = re.compile(
    r"\b(low|lower|poor|bad|average|mid|medium|moderate|moderately|reasonable|reasonably|decent|high|highly|excellent|great|good|top)\b", re.I)
_LEVEL_OF = {**{w: "low" for w in ("low", "lower", "poor", "bad")},
             **{w: "mid" for w in ("average", "mid", "medium", "moderate", "moderately", "reasonable", "reasonably", "decent")},
             **{w: "high" for w in ("high", "highly", "excellent", "great", "good", "top")}}
_RATING_WORD = re.compile(r"\b(?:rat(?:ed|ing|ings)|review(?:s|ed)?)\b", re.I)
_PRICE_WORD = re.compile(r"\b(?:pric(?:e|es|ed|ing|ey|y)|cost(?:s|ing)?)\b", re.I)
_PRICE_ALONE = {"low": r"\bcheap(?:ly|er)?\b|\binexpensive\b|\baffordable\b|\bbudget\b|\blow[\s-]cost\b", "high": r"\bexpensive\b|\bpricey\b|\bpricy\b"}
_PRICE_AMOUNT = {
    "low": r"(?:less than|under|below|up to) *£ *20\b",
    "mid": r"£ *20 *(?:-|–|to|and) *£? *25\b",
    "high": r"(?:more than|over|above) *£ *30\b|£ *30 *(?:\+|or more|and (?:up|over|above))",
}

_FAMILY = re.compile(
    r"\b(?:family|families|kid|kids|child|children|childrens?|children's)\b", re.I)
_FAMILY_CLAIM = re.compile(
    r"(?:family|kid|child|children)[\s-]*(?:friendly|oriented|welcoming)|friendly (?:to|towards|for) (?:families|kids|children)"
    r"|(?:welcom\w*|good|great|suitable|allow\w*|accommodat\w*|cater\w*)(?: (?:to|for))? (?:families|family|kids|children|child)"
    r"|(?:families|kids|children)(?: \w+){0,2} (?:welcome|allowed)|for (?:the )?(?:whole )?family\b", re.I)
_NEGATION = re.compile(r"\b(?:not|no|non|isn't|isnt|aren't|doesn't|does not|don't|without|un)\b|n't\b|\bnon-", re.I)
_ADULTS = re.compile(r"\badults?[\s-]only\b|\bchild[\s-]free\b|\b21 and over\b", re.I)
_CLAUSE = re.compile(r"[.;!?]|,| but | and (?=it |is |has |the )| although | though | however ", re.I)
#: "near the X", "next to X": X is read as a named place when it starts with a capital
_NEAR = re.compile(r"\b(?:[Nn]ear(?:by)?|[Nn]ext to|[Cc]lose to|[Bb]eside|[Aa]djacent to|[Oo]pposite|[Nn]ot far from)\s+(?:to\s+)?((?:[Tt]he\s+)?[A-Z][\wé']*(?:\s+[A-Z][\wé']*){0,4})")


def parse_mr(mr: str) -> Dict[str, List[str]]:
    """``name[X], food[Y]`` as {attribute: values}. A few inputs list one attribute twice; saying any of its values then counts."""
    out: Dict[str, List[str]] = {}
    for k, v in re.findall(r"([A-Za-z][\w ]*)\[([^\]]*)\]", str(mr)):
        out.setdefault(k.strip(), []).append(v.strip())
    return out


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).replace("’", "'"))


def _names(text: str, value: str) -> Optional[re.Match]:
    words = [re.escape(w) for w in value.split()]
    if words and words[0].lower() == "the":
        words = words[1:]
    return re.search(r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)", text, re.I) if words else None


def _mask(text: str, value: Optional[str]) -> Tuple[str, bool]:
    """Take a named place out of the text, so that words inside its name ("Rice Boat", "Golden Curry") are not read as facts."""
    if not value or not _names(text, value):
        return text, False
    words = [re.escape(w) for w in value.split()]
    if words and words[0].lower() == "the":
        words = words[1:]
    return re.sub(r"(?:\b[Tt]he )?(?<!\w)" + r"\s+".join(words) + r"(?!\w)", "§", text, flags=re.I), True


def _levels(text: str) -> Dict[str, Set[str]]:
    """The price and rating levels the text states."""
    found: Dict[str, Set[str]] = {"priceRange": set(), "customer rating": set()}
    rest = text
    for level, pattern in _PRICE_AMOUNT.items():
        rest, n = re.subn(pattern, " price ", rest, flags=re.I)
        if n:
            found["priceRange"].add(level)
    for m in _STARS.finditer(rest):
        stars = int(_NUMBER.get(m.group(1).lower(), m.group(1)))
        found["customer rating"].add("low" if stars <= 2 else "mid" if stars <= 4 else "high")
    rest = _STARS.sub(" rating ", rest)
    for level, pattern in _PRICE_ALONE.items():
        if re.search(pattern, rest, re.I):
            found["priceRange"].add(level)
    for sentence in re.split(r"(?<=[.;!?]) ", rest):
        keys = [(m.start(), m.end(), "customer rating") for m in _RATING_WORD.finditer(sentence)]
        keys += [(m.start(), m.end(), "priceRange") for m in _PRICE_WORD.finditer(sentence)]
        for m in _LEVEL_WORDS.finditer(sentence):
            near: List[Tuple[int, str]] = []
            for start, end, attr in keys:
                gap = sentence[m.end():start] if start >= m.end() else sentence[end:m.start()]
                if len(gap) <= 30 and not re.search(r"[,]| and | but |\b(?:pric|rat)", gap, re.I):
                    near.append((len(gap), attr))
            if near:
                found[min(near)[1]].add(_LEVEL_OF[m.group(1).lower()])
    return found


def _family(text: str) -> Set[str]:
    said: Set[str] = set()
    if _ADULTS.search(text):
        said.add("no")
    for clause in _CLAUSE.split(text):
        claim = _FAMILY_CLAIM.search(clause) or (_FAMILY.search(clause) if _NEGATION.search(clause) else None)
        if claim:
            said.add("no" if _NEGATION.search(clause[:claim.end() + 12]) else "yes")
    return said


def slot_errors(mr: str, text: str) -> Dict[str, List[str]]:
    """{"missing": [...], "wrong": [...], "added": [...]}: attribute names."""
    facts, text = parse_mr(mr), _plain(text)
    out: Dict[str, List[str]] = {"missing": [], "wrong": [], "added": []}

    name, near = (facts.get("name") or [None])[0], (facts.get("near") or [None])[0]
    rest, has_name = _mask(text, name)
    rest, has_near = _mask(rest, near)
    other_places = [m.group(1) for m in _NEAR.finditer(rest) if not re.match(r"(?:the )?(?:river|city|centre|center)\b", m.group(1), re.I)]
    #: the place it should be near, given as the place's own name: the name is wrong and nothing is said to be near
    swapped = bool(name and near and not has_name and has_near and re.match(r"(?:The )?§", rest))
    if swapped:
        has_near = False
        out["wrong"].append("name")
    if name and not has_name and not swapped:
        # another capitalised name standing where the name should be counts as wrong, none at all as missing
        subject = re.match(r"(?:The )?([A-Z][\wé']+(?: [A-Z][\wé']+)*) (?:is|has|serves|offers)\b", rest)
        out["wrong" if subject and subject.group(1) not in ("It", "This", "There") else "missing"].append("name")
    if near:
        if not has_near:
            out["wrong" if other_places else "missing"].append("near")
    elif other_places:
        out["added"].append("near")
    rest = _NEAR.sub(lambda m: m.group(0) if re.match(r"(?:the )?(?:river|city|centre|center)\b", m.group(1), re.I) else " § ", rest)

    said: Dict[str, Set[str]] = {
        "eatType": {v for v, p in _TYPE.items() if re.search(p, rest, re.I)},
        "food": {v for v, p in _FOOD.items() if re.search(p, rest, re.I)},
        "area": {v for v, p in _AREA.items() if re.search(p, rest, re.I)},
        "familyFriendly": _family(rest),
        **_levels(rest),
    }
    for attr, values in said.items():
        given = facts.get(attr)
        if given is None:
            if values - ({"restaurant"} if attr == "eatType" else set()):
                out["added"].append(attr)
            continue
        want = {LEVELS[attr].get(v.lower()) if attr in LEVELS else v.lower() for v in given}
        if attr == "eatType" and "restaurant" not in want and want & values:
            values = values - {"restaurant"}                  # "the pub is a restaurant that ..." still says pub
        if not want & values:
            out["wrong" if values else "missing"].append(attr)
        elif values - want:
            out["wrong"].append(attr)                         # says the fact and also something that contradicts it
    return {k: sorted(v, key=ATTRIBUTES.index) for k, v in out.items()}


def count(pairs: List[Tuple[str, str]]) -> Dict[str, object]:
    """Totals over (meaning representation, text) pairs, by attribute: [missing, wrong, added, given in the input]."""
    by: Dict[str, List[int]] = {a: [0, 0, 0, 0] for a in ATTRIBUTES}
    facts = 0
    for mr, text in pairs:
        given = parse_mr(mr)
        facts += len(given)
        for attr in given:
            if attr in by:
                by[attr][3] += 1
        for i, kind in enumerate(("missing", "wrong", "added")):
            for attr in slot_errors(mr, text)[kind]:
                by[attr][i] += 1
    return {"texts": len(pairs), "facts": facts, "by": by}
