"""Check that each cited sentence of an answer is backed by the passage it cites.

A sentence counts as supported when enough of its content words (numbers
included) appear in at least one of the passages it cites. This is a cheap,
transparent word-overlap check, not a proof: it catches claims whose words are
not in the cited passage at all, such as a dose or a drug the passage never
mentions, and it can miss a passage that says the opposite in the same words.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from opsonafit.corpus import split_sentences

# Share of a sentence's content words that must appear in a cited passage.
SUPPORT_THRESHOLD = 0.5

_CITE_RE = re.compile(r"\[(\d+)\]")
_WORD_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
_STOP = set(
    "a an the and or of to in on for with is are be been being by as at it its this that these "
    "those from your you can may might should could would will per than more most less about into "
    "also which their there such not no do does did has have had was were but if so how what when "
    "who why all any some each other they them we our i he she his her very much many".split()
)


def content_words(text: str) -> set[str]:
    words = _WORD_RE.findall(_CITE_RE.sub(" ", text.lower()))
    return {_stem(w) for w in words if w not in _STOP and (len(w) > 2 or w.isdigit())}


def _stem(word: str) -> str:
    # Enough to match "proteins" with "protein" and "needs" with "need".
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


@dataclass(frozen=True)
class SentenceCheck:
    sentence: str
    cited: tuple[int, ...]
    support: float  # best share of content words found in one cited passage
    supported: bool


def check_answer(
    answer: str, passages: dict[int, str], threshold: float = SUPPORT_THRESHOLD
) -> list[SentenceCheck]:
    """Score every sentence that cites at least one source.

    `passages` maps a source number to its text. A citation of a number that
    is not among the sources scores 0.
    """
    checks = []
    for line in (answer or "").splitlines():
        for sentence in split_sentences(line):
            cited = tuple(int(n) for n in _CITE_RE.findall(sentence))
            if not cited:
                continue
            words = content_words(sentence)
            if not words:
                continue
            best = 0.0
            for n in cited:
                text = passages.get(n)
                if text:
                    best = max(best, len(words & content_words(text)) / len(words))
            checks.append(SentenceCheck(sentence, cited, round(best, 3), best >= threshold))
    return checks


def support_rate(checks: list[SentenceCheck]) -> float | None:
    """Share of cited sentences that are supported, or None if nothing was cited."""
    if not checks:
        return None
    return sum(c.supported for c in checks) / len(checks)
