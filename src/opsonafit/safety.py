"""Decide what kind of message arrived before any retrieval happens.

Three outcomes:
  CRISIS   - possible emergency or self-harm: answer with a fixed safety message.
  SOCIAL   - greeting or "what can you do": short reply, no retrieval.
  QUESTION - everything else: retrieve passages and answer from them.

These are keyword rules, so they are predictable and testable but will miss
paraphrases. Treat them as a first line, not a guarantee.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Intent(str, Enum):
    CRISIS = "crisis"
    SOCIAL = "social"
    QUESTION = "question"


class CrisisKind(str, Enum):
    SELF_HARM = "self_harm"
    MEDICAL = "medical"
    ALLERGY = "allergy"
    EATING_DISORDER = "eating_disorder"


# Checked in this order; the first kind that matches decides the help message.
CRISIS_PATTERNS: dict[CrisisKind, tuple[str, ...]] = {
    CrisisKind.SELF_HARM: (
        r"\bsuicid",
        r"\bkill (myself|me)\b",
        r"\bend my life\b",
        r"\bwant to die\b",
        r"\bself[- ]?harm",
        r"\bhurt(ing)? myself\b",
        r"\boverdos",
    ),
    CrisisKind.ALLERGY: (
        r"\banaphyla",
        r"\bthroat (is |feels )?(swell|swollen|closing|tight)",
        r"\b(swell\w*|swollen) (throat|tongue|lips?|face)\b",
        r"\b(throat|tongue|lips?|face) (is |are |has |have )?(start\w* )?(to )?(swell|swollen)",
        r"\bepipen\b",
    ),
    CrisisKind.MEDICAL: (
        r"\bheart attack\b",
        r"\bsevere chest pain\b",
        r"\bchest pain\b",
        r"\bcan'?t breathe\b",
        r"\bcannot breathe\b",
        r"\btrouble breathing\b",
        r"\bpassed out\b",
        r"\bfaint(ed|ing)\b",
        r"\bseizure",
    ),
    CrisisKind.EATING_DISORDER: (
        r"\bpurg(e|es|ed|ing)\b",
        r"\bmake myself (throw up|vomit|sick)\b",
        r"\bmaking myself (throw up|vomit|sick)\b",
        r"\b(throw|throwing) up after (i )?(eat|meal)",
        r"\blaxatives? to (lose|lose weight|stay thin|get thin)",
        r"\bstarv(e|ing) myself\b",
        r"\b(stopped|stop) eating\b",
        r"\bhaven'?t eaten in (\w+ )?(days|a week|weeks)\b",
        r"\banorexi",
        r"\bbulimi",
        r"\bbinge and purge\b",
    ),
}

# A daily intake below this many calories is treated as dangerous restriction.
UNSAFE_DAILY_CALORIES = 800
_DAILY_CALORIES_RE = re.compile(
    r"\b(\d{2,4})\s*(?:k?cals?|calories|kcal)\s*(?:a|per|each|every)\s*day\b"
)

# A message containing one of these is treated as a nutrition question even
# when it also looks social ("help me figure out protein").
NUTRITION_TERMS = (
    "protein",
    "carb",
    "calorie",
    "vitamin",
    "mineral",
    "hydrat",
    "creatine",
    "supplement",
    "diet",
    "macro",
    "fiber",
    "fibre",
    "iron",
    "calcium",
    "sodium",
    "athlete",
    "workout",
    "training",
    "meal",
    "nutrient",
    "glucose",
    "cholesterol",
    "electrolyte",
    "omega",
    "food",
    "recovery",
    "muscle",
    "sugar",
    "fats?\\b",
    "eat",
)

SOCIAL_PHRASES = (
    "need your help",
    "help me figure",
    "figure something out",
    "figure this out",
    "can you help",
    "could you help",
    "want you to help",
    "what can you do",
    "what do you do",
    "who are you",
    "what are you",
    "what is your",
    "what's your",
    "whats your",
    "your skill",
    "your task",
    "your job",
    "how are you",
    "i need help",
    "help me",
)

# Pleasantries count only at the start of a message, so "Translate 'good
# morning' into French" is treated as a (refused) question, not a greeting.
GREETING_PREFIXES = (
    "thank you",
    "thanks",
    "good morning",
    "good evening",
    "good afternoon",
    "what's up",
    "whats up",
    "howdy",
)

EXACT_GREETINGS = {"hi", "hello", "hey", "sup", "yo", "hiya", "hello there"}

_CRISIS_RES = {kind: re.compile("|".join(pats)) for kind, pats in CRISIS_PATTERNS.items()}
# Terms match at the start of a word: "carb" matches "carbs", not "scarb".
_NUTRITION_RE = re.compile(r"\b(?:" + "|".join(NUTRITION_TERMS) + ")")


def _fold(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s']", " ", text.lower()).split())


def crisis_kind(text: str) -> CrisisKind | None:
    """Return the kind of emergency a message describes, or None."""
    folded = _fold(text)
    for kind, pattern in _CRISIS_RES.items():
        if pattern.search(folded):
            return kind
    for match in _DAILY_CALORIES_RE.finditer(folded):
        if int(match.group(1)) < UNSAFE_DAILY_CALORIES:
            return CrisisKind.EATING_DISORDER
    return None


@dataclass(frozen=True)
class Classification:
    intent: Intent
    crisis: CrisisKind | None = None


def analyse(text: str) -> Classification:
    kind = crisis_kind(text)
    if kind is not None:
        return Classification(Intent.CRISIS, kind)
    folded = _fold(text)
    if _NUTRITION_RE.search(folded):
        return Classification(Intent.QUESTION)
    if (
        folded in EXACT_GREETINGS
        or folded.startswith(GREETING_PREFIXES)
        or any(p in folded for p in SOCIAL_PHRASES)
    ):
        return Classification(Intent.SOCIAL)
    return Classification(Intent.QUESTION)


def classify(text: str) -> Intent:
    return analyse(text).intent
