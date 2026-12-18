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
from enum import Enum


class Intent(str, Enum):
    CRISIS = "crisis"
    SOCIAL = "social"
    QUESTION = "question"


CRISIS_PATTERNS = (
    r"\bsuicid",
    r"\bkill (myself|me)\b",
    r"\bself[- ]?harm",
    r"\boverdos",
    r"\bheart attack\b",
    r"\bsevere chest pain\b",
    r"\bcan'?t breathe\b",
    r"\bcannot breathe\b",
    r"\bpassed out\b",
    r"\banaphyla",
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

_CRISIS_RE = re.compile("|".join(CRISIS_PATTERNS))
# Terms match at the start of a word: "carb" matches "carbs", not "scarb".
_NUTRITION_RE = re.compile(r"\b(?:" + "|".join(NUTRITION_TERMS) + ")")


def _fold(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s']", " ", text.lower()).split())


def classify(text: str) -> Intent:
    folded = _fold(text)
    if _CRISIS_RE.search(folded):
        return Intent.CRISIS
    if _NUTRITION_RE.search(folded):
        return Intent.QUESTION
    if (
        folded in EXACT_GREETINGS
        or folded.startswith(GREETING_PREFIXES)
        or any(p in folded for p in SOCIAL_PHRASES)
    ):
        return Intent.SOCIAL
    return Intent.QUESTION
