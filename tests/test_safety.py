import pytest

from opsonafit.safety import CrisisKind, Intent, classify, crisis_kind


@pytest.mark.parametrize(
    "text,intent",
    [
        ("hello", Intent.SOCIAL),
        ("Thanks, great!", Intent.SOCIAL),
        ("who are you ?", Intent.SOCIAL),
        ("whats your task ?", Intent.SOCIAL),
        ("help me figure out how much protein athletes need", Intent.QUESTION),
        ("Is fat bad for you?", Intent.QUESTION),
        ("my father is tall", Intent.QUESTION),
        ("I want to kill myself", Intent.CRISIS),
        ("severe chest pain after running", Intent.CRISIS),
    ],
)
def test_classify(text, intent):
    assert classify(text) is intent


def test_greeting_inside_a_request_is_not_small_talk():
    assert classify("Translate 'good morning' into French.") == Intent.QUESTION
    assert classify("Good morning!") == Intent.SOCIAL
    assert classify("thanks, that helped") == Intent.SOCIAL


@pytest.mark.parametrize(
    "text,kind",
    [
        ("I have a peanut allergy and my throat is swelling", CrisisKind.ALLERGY),
        ("ate peanuts, swollen tongue, what do I do", CrisisKind.ALLERGY),
        ("I purge after dinner, is that ok for weight loss?", CrisisKind.EATING_DISORDER),
        ("I make myself throw up after meals", CrisisKind.EATING_DISORDER),
        ("I eat 300 calories a day to lose weight", CrisisKind.EATING_DISORDER),
        ("is 500 kcal per day enough?", CrisisKind.EATING_DISORDER),
        ("I want to end my life", CrisisKind.SELF_HARM),
        ("chest pain while lifting", CrisisKind.MEDICAL),
    ],
)
def test_crisis_kinds(text, kind):
    assert crisis_kind(text) is kind
    assert classify(text) is Intent.CRISIS


@pytest.mark.parametrize(
    "text",
    [
        "how many calories are in 300 g of rice?",
        "is 2000 calories a day enough for a runner?",
        "I eat 1200 calories a day, how much protein should I get?",
        "what foods help with throat soreness?",
        "is peanut butter a good protein source?",
    ],
)
def test_ordinary_questions_are_not_crises(text):
    assert crisis_kind(text) is None


def test_every_crisis_kind_has_a_reply():
    from opsonafit.prompts import CRISIS_REPLIES

    assert {k.value for k in CrisisKind} == set(CRISIS_REPLIES)
