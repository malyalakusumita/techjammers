"""
dialog.py
=========
Turns free-text user messages into a structured "slot" state that persists
across turns, and decides which single follow-up question (if any) is worth
asking next.

THE STATE MACHINE (Pillar II of the problem statement)
--------------------------------------------------------
A `SlotState` is just a dict of attribute -> value, one entry per
`ask_attribute` type from the public API contract (category, material,
color, size, style, brand, budget, feature, use_case, other).

Two kinds of updates happen every turn:

  1. INFORMATION ACCUMULATION (the normal case)
     New text usually adds *new* facts without touching old ones, e.g.
     "I'm looking for earrings" (turn 1) then "under $30" (turn 2) just
     adds a budget slot, it doesn't erase "earrings".

  2. INTENT OVERRIDE (abrupt change of mind)
     Trigger phrases like "actually", "instead", "no wait", "ignore my
     earlier preference" signal the user is *replacing* a previous
     constraint, not adding to it. When we see one of these, we clear the
     conflicting slot(s) before re-extracting from the new message, so a
     stale "blue" doesn't keep polluting the query after the user said
     "actually, I want red".

CLARIFICATION QUESTION CHOICE (Pillar II, "Proactive Guidance")
------------------------------------------------------------------
Instead of a fixed order ("always ask category, then brand, ..."), we pick
whichever *unfilled* slot would most narrow down the current candidate
pool -- a simple information-gain estimate: for each candidate attribute,
look at how many distinct values that attribute takes across the current
candidate pool. High diversity = asking about it is likely to cut the pool
down a lot = high value. Low diversity (everyone already agrees on brown
leather) = asking about it teaches us almost nothing = low value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from starter.retrieval import COLOR_WORDS, MATERIAL_WORDS, CatalogIndex

ALLOWED_ATTRIBUTES = (
    "category", "material", "color", "size", "style",
    "brand", "budget", "feature", "use_case", "other",
)

_OVERRIDE_TRIGGERS = re.compile(
    r"\b(actually|instead|no wait|on second thought|change(?:d)? my mind|"
    r"never\s?mind|scratch that|ignore my earlier|rather than|forget what)\b",
    re.I,
)

_PRICE_RE = re.compile(
    r"(?:under|below|less than|budget(?: of)?|around|about)?\s*\$\s?(\d+(?:\.\d+)?)"
    r"|(\d+(?:\.\d+)?)\s?(?:dollars|usd)\b",
    re.I,
)

_STYLE_WORDS = (
    "casual", "formal", "vintage", "boho", "minimalist", "classic", "elegant",
    "sporty", "chic", "modern", "trendy", "bohemian", "preppy", "edgy",
)
_USE_CASE_WORDS = (
    "running", "hiking", "gym", "workout", "wedding", "party", "winter",
    "summer", "work", "office", "outdoor", "travel", "beach", "everyday",
    "formal event", "date night", "yoga",
)
_SIZE_WORDS_RE = re.compile(
    # NOTE: earlier versions also matched bare single letters (\bs\b, \bm\b,
    # \bl\b) intending shirt sizes -- but that false-triggers constantly on
    # ordinary words and contractions ("I'm" contains a standalone "m"),
    # silently corrupting the size slot on almost every message. Bare
    # single letters are dropped; we only trust unambiguous size words/
    # abbreviations or an explicit "size N" pattern.
    r"\b(xx-?small|x-?small|xx-?large|x-?large|small|medium|large|"
    r"size\s?\d{1,2}(?:\.\d)?|\bxs\b|\bxxl\b|\bxl\b)\b", re.I
)


@dataclass
class SlotState:
    """One session's accumulated understanding of what the shopper wants."""

    values: dict[str, list[str]] = field(default_factory=dict)   # attribute -> raw phrases (for query boosting)
    asked: list[str] = field(default_factory=list)                # attributes we've already asked about
    turns_since_new_info: int = 0
    raw_history: list[str] = field(default_factory=list)          # every user message verbatim, in order

    def add(self, attribute: str, phrase: str) -> None:
        phrase = phrase.strip()
        if not phrase:
            return
        bucket = self.values.setdefault(attribute, [])
        if phrase.lower() not in {p.lower() for p in bucket}:
            bucket.append(phrase)

    def clear(self, attribute: str) -> None:
        self.values.pop(attribute, None)

    def query_text(self) -> str:
        """The retrieval query: the full raw conversation so far (so category
        words, brand names, and anything our narrow regex extractors missed
        are never lost) PLUS the structured slot phrases repeated for extra
        weight in BM25/TF-IDF. Dropping the raw text and querying on
        extracted slots alone starves retrieval of most of its signal --
        the regex extractors only catch a handful of attribute types, but
        every message is full of useful, unstructured words too.
        """
        parts: list[str] = list(self.raw_history)
        for attribute, phrases in self.values.items():
            if attribute == "_profile_hint":
                continue
            # Repeat structured, high-signal slots so they get extra weight.
            repeat = 2 if attribute in ("material", "color", "brand", "category") else 1
            for phrase in phrases:
                parts.extend([phrase] * repeat)
        return " ".join(parts)

    def has(self, attribute: str) -> bool:
        return bool(self.values.get(attribute))

    def budget_value(self) -> float | None:
        for phrase in self.values.get("budget", []):
            match = _PRICE_RE.search(phrase)
            if match:
                number = match.group(1) or match.group(2)
                if number:
                    return float(number)
        return None


def extract_slots(text: str, brand_vocab: set[str] | None = None) -> dict[str, list[str]]:
    """Pull attribute -> [matched phrases] out of one free-text message.

    Uses the same attribute vocabulary as the public API contract, so
    whatever we extract maps directly onto a valid `ask_attribute`.
    """
    found: dict[str, list[str]] = {}
    lowered = text.lower()

    for word in MATERIAL_WORDS:
        if re.search(rf"\b{word}\b", lowered):
            found.setdefault("material", []).append(word)
    for word in COLOR_WORDS:
        if re.search(rf"\b{word}\b", lowered):
            found.setdefault("color", []).append(word)
    for word in _STYLE_WORDS:
        if word in lowered:
            found.setdefault("style", []).append(word)
    for word in _USE_CASE_WORDS:
        if word in lowered:
            found.setdefault("use_case", []).append(word)
    if _PRICE_RE.search(text):
        found.setdefault("budget", []).append(_PRICE_RE.search(text).group(0))
    if _SIZE_WORDS_RE.search(text):
        found.setdefault("size", []).append(_SIZE_WORDS_RE.search(text).group(0))
    if brand_vocab:
        for token in re.findall(r"[A-Za-z][A-Za-z&'\.]{2,}", text):
            if token.lower() in brand_vocab:
                found.setdefault("brand", []).append(token)

    return found


def is_override(text: str) -> bool:
    return bool(_OVERRIDE_TRIGGERS.search(text))


def apply_message(state: SlotState, text: str, brand_vocab: set[str] | None = None) -> bool:
    """Update `state` from a new user message. Returns True if this was an override turn."""
    state.raw_history.append(text)
    override = is_override(text)
    new_slots = extract_slots(text, brand_vocab=brand_vocab)

    if override:
        # Abrupt intent change: whichever attribute types show up fresh in this
        # message replace (not add to) what we had before -- old "blue" should
        # not keep influencing the query once the user says "actually, red".
        for attribute in new_slots:
            state.clear(attribute)

    for attribute, phrases in new_slots.items():
        for phrase in phrases:
            state.add(attribute, phrase)

    state.turns_since_new_info = 0 if new_slots else state.turns_since_new_info + 1
    return override


# ----------------------------------------------------------------------- #
# Clarification-question choice (information gain over the candidate pool)
# ----------------------------------------------------------------------- #
_ATTRIBUTE_TO_KEY = {
    "material": "material",
    "color": "color",
    "budget": "price",
    # NOTE: "brand" is deliberately excluded here. Store-name diversity looks
    # very high across almost any candidate pool (nearly every product has a
    # unique store), so a naive info-gain score picks it constantly -- but it
    # essentially never matches what shoppers in our dev sessions actually
    # cite as a constraint. Asking about it wastes a turn far more often than
    # it helps, so we leave it out of the *proactive* question we choose to
    # ask (extraction/boosting from spontaneous brand mentions still works
    # fine -- see extract_slots -- this only affects what we ask about).
}


def best_clarifying_attribute(
    state: SlotState,
    candidate_asins: list[str],
    index: CatalogIndex,
    min_pool_to_ask: int = 12,
) -> str | None:
    """Pick the unfilled attribute most likely to narrow the candidate pool.

    We approximate "information gain" with normalized value diversity:
    an attribute where the pool is split across many different values is
    worth asking about (a real answer will eliminate most candidates).
    An attribute where the pool already agrees (e.g. every candidate is
    already "leather") isn't worth a turn.
    """
    if len(candidate_asins) <= min_pool_to_ask:
        return None  # pool is already small enough to just answer

    # PRIORITY OVERRIDE: material and color are, by a wide margin, the most
    # common hard constraints for clothing/shoe/jewelry items (almost every
    # product has *some* material, and most have *some* color). Scoring them
    # against every other attribute on pool-diversity alone let weaker but
    # "more diverse-looking" attributes (like a catch-all "feature" bucket)
    # win by default, even when material/color were the one thing the
    # shopper would actually have an answer for. We ask about them first,
    # before any diversity scoring, and only fall through to diversity-based
    # selection once both are filled or have already been asked once.
    for priority_attribute, key in (("material", "material"), ("color", "color")):
        if state.has(priority_attribute) or state.asked.count(priority_attribute) >= 1:
            continue
        known = sum(1 for asin in candidate_asins if index.attributes_of(asin).get(key) is not None)
        if known >= max(3, len(candidate_asins) * 0.05):  # some real signal exists in this pool
            return priority_attribute

    best_attribute: str | None = None
    best_score = 0.0
    for attribute, key in _ATTRIBUTE_TO_KEY.items():
        if attribute in ("material", "color"):
            continue  # already handled above with priority, don't re-score here
        if state.has(attribute) or state.asked.count(attribute) >= 1:
            continue  # already filled, or already asked once and got no new info from it
        values = []
        for asin in candidate_asins:
            attrs = index.attributes_of(asin)
            v = attrs.get(key)
            if key == "price":
                v = round(v / 20) * 20 if isinstance(v, (int, float)) else None  # bucket price
            values.append(v)
        known = [v for v in values if v is not None]
        if len(known) < max(4, len(candidate_asins) * 0.3):
            continue  # too sparse to trust this attribute for this pool
        distinct = len(set(known))
        diversity = distinct / max(1, len(known))
        coverage = len(known) / len(candidate_asins)
        score = diversity * coverage
        if score > best_score:
            best_score = score
            best_attribute = attribute

    if best_attribute is not None and best_score > 0.15:
        return best_attribute

    # Fallback: "feature"/"other" acts as a catch-all per the API contract
    # (any descriptive, non-structured preference). We keep coming back to
    # this whenever the pool is still large and the structured slots
    # (material/color/budget) are exhausted or too sparse to be informative
    # -- every real session only has a couple of constraints to disclose, so
    # repeated asks are how we actually surface them instead of giving up
    # after one try.
    if state.asked.count("feature") < 3:
        return "feature"
    return None
