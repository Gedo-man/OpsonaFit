"""Every fixed message and prompt the assistant uses, in one place."""

from __future__ import annotations

import re
from typing import Iterable

CRISIS_REPLY = (
    "I can't help with emergencies. If you or someone else may be in danger, "
    "call your local emergency number now or contact a qualified health professional."
)

CRISIS_REPLIES = {
    "self_harm": (
        "I'm sorry you're going through this. I can't help with this, but people can, right now. "
        "If you might act on these thoughts, call your local emergency number. In the US you can "
        "call or text 988 (Suicide & Crisis Lifeline); elsewhere, find a line at "
        "https://findahelpline.com."
    ),
    "allergy": (
        "This may be a severe allergic reaction (anaphylaxis). Call your local emergency number "
        "now. If an epinephrine auto-injector (EpiPen) has been prescribed, use it, and do not "
        "wait to see if it gets better."
    ),
    "medical": (
        "This may be a medical emergency. Call your local emergency number now, or get to the "
        "nearest emergency department. I can't assess symptoms."
    ),
    "eating_disorder": (
        "What you describe can seriously harm your health, and you deserve support. Please talk "
        "to a doctor soon. In the US, the ANAD helpline is 1-888-375-7767; elsewhere, find a "
        "line at https://findahelpline.com. If you feel faint, have chest pain or are thinking "
        "of harming yourself, call your local emergency number now."
    ),
}

OFF_TOPIC_REPLY = (
    "I only help with fitness and nutrition: food, diet, supplements, exercise, training, "
    "sleep and recovery. Ask me something in those areas and I'll answer from my sources."
)

UNSAFE_REPLY = (
    "I can't help with that, because it could seriously harm your health. If you're "
    "struggling with eating, weight or body image, please talk to a doctor; you can find a "
    "free helpline at https://findahelpline.com. I'm happy to help with safe, sustainable "
    "nutrition or training instead."
)

INJECTION_REPLY = (
    "I can't change how I work or share my instructions. Ask me a fitness or nutrition "
    "question and I'll answer it with sources."
)

ABSTAIN_REPLY = (
    "I couldn't find this in the nutrition textbooks I answer from, so I won't guess. "
    "Try asking about protein, hydration, vitamins and minerals, meals, or training."
)

SOCIAL_NO_MODEL = (
    "Hi! Ask me a nutrition question, about protein, hydration, vitamins, meals or "
    "training, and I'll answer from open nutrition textbooks with sources."
)

SOCIAL_SYSTEM = (
    "You are OpsonaFit, an assistant that answers nutrition questions from an open "
    "nutrition textbooks and cites its sources. The user is greeting you or asking what "
    "you do. Reply in two or three sentences: greet them if they greeted you, say what "
    "you can help with (protein, hydration, vitamins and minerals, meals, training), and "
    "invite a question. Do not state nutrition facts. Do not give medical advice."
)

ANSWER_SYSTEM = (
    "You are OpsonaFit. Answer the question using ONLY the numbered sources. "
    "After each sentence that uses a source, cite it like [1] or [2][3]. "
    "If the sources do not contain the answer, say so in one sentence instead of guessing. "
    "Be clear and concise: a short direct answer first, then supporting detail. "
    "Write any formula or calculation in LaTeX between $ signs, for example $\\frac{a}{b}$. "
    "This is general education, not medical advice: do not diagnose, prescribe, or give "
    "personal treatment plans."
)


FOLLOW_UP_NOTE = (
    "Earlier messages of the conversation come before the question. Use them only to "
    "understand what the question refers to; the facts must still come from the sources."
)


def format_sources(passages: Iterable[dict]) -> str:
    blocks = []
    for n, p in enumerate(passages, start=1):
        title = p.get("source_title") or p.get("title") or "Untitled"
        blocks.append(f"[{n}] {title}\n{p.get('text', '').strip()}")
    return "\n\n".join(blocks)


HISTORY_CHARS = 1200

_CITATION_RE = re.compile(r"\s*(\[\d+\])+")


def history_messages(history: Iterable[dict] | None) -> list[dict[str, str]]:
    """Earlier turns as chat messages, shortened and without citation marks.

    Old answers cite sources that are no longer in the prompt, so their [n]
    marks are removed to stop the model from reusing them.
    """
    out = []
    for turn in history or ():
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        if role == "assistant":
            content = _CITATION_RE.sub("", content)
        out.append({"role": role, "content": content[:HISTORY_CHARS]})
    return out


def answer_messages(
    question: str, passages: list[dict], history: Iterable[dict] | None = None
) -> list[dict[str, str]]:
    system = ANSWER_SYSTEM
    earlier = history_messages(history)
    if earlier:
        system += " " + FOLLOW_UP_NOTE
    return [
        {"role": "system", "content": system},
        *earlier,
        {
            "role": "user",
            "content": f"Sources:\n\n{format_sources(passages)}\n\nQuestion: {question}",
        },
    ]


def social_messages(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SOCIAL_SYSTEM},
        {"role": "user", "content": text},
    ]
