import pytest

from opsonafit.safety import Intent, classify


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
