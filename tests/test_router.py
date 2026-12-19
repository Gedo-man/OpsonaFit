import httpx
import pytest

from opsonafit.config import Settings
from opsonafit.llm.openai_compat import OpenAICompatProvider, ProviderError
from opsonafit.llm.router import LLMRouter, NoModelAvailable, build_providers
from tests.fakes import FakeProvider


def test_free_model_is_default_over_paid():
    router = LLMRouter({"groq": FakeProvider(free=False, prefix="groq"), "local": FakeProvider()})
    assert router.default() == "local:tiny"


def test_configured_default_wins_when_available():
    router = LLMRouter(
        {"groq": FakeProvider(free=False, prefix="groq"), "local": FakeProvider()},
        default_llm_id="groq:tiny",
    )
    assert router.default() == "groq:tiny"


def test_unknown_model_falls_back_to_default():
    assert LLMRouter({"local": FakeProvider()}).resolve("nope:x") == "local:tiny"


def test_no_models_raises():
    with pytest.raises(NoModelAvailable):
        LLMRouter({}).resolve(None)


def test_providers_appear_only_when_configured():
    assert build_providers(Settings(_env_file=None)) == {}
    built = build_providers(Settings(_env_file=None, local_llm_url="http://x/v1", groq_api_key="k"))
    assert set(built) == {"local", "groq"}


def _provider(handler):
    p = OpenAICompatProvider(prefix="local", base_url="http://llm/v1", models_offered={"m": "M"})
    p._client = httpx.Client(base_url="http://llm/v1", transport=httpx.MockTransport(handler))
    return p


def test_openai_stream_parses_sse_deltas():
    body = (
        'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    p = _provider(lambda req: httpx.Response(200, text=body))
    assert "".join(p.stream("m", [], temperature=0, max_tokens=5)) == "Hello"


def test_openai_stream_raises_provider_error():
    p = _provider(lambda req: httpx.Response(401, text="bad key"))
    with pytest.raises(ProviderError) as err:
        list(p.stream("m", [], temperature=0, max_tokens=5))
    assert err.value.user_message() == "The model provider rejected the API key."
