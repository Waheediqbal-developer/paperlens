import httpx
import pytest

from paperlens.llm import LLMClient, LLMError, Provider


def client_with(handler, providers):
    c = LLMClient(providers)
    c.http = httpx.Client(transport=httpx.MockTransport(handler))
    return c


def ok(text="answer"):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def test_retired_model_falls_through_to_next_model():
    seen = []

    def handler(req):
        model = __import__("json").loads(req.content)["model"]
        seen.append(model)
        return httpx.Response(404) if model == "old-model" else ok(model)

    c = client_with(handler, [Provider("gemini", "https://x", "k", ["old-model", "new-model"])])
    assert c.chat([{"role": "user", "content": "hi"}]) == "new-model"
    assert seen == ["old-model", "new-model"]


def test_bad_key_skips_to_next_provider_without_trying_other_models():
    calls = []

    def handler(req):
        calls.append(str(req.url.host))
        return httpx.Response(401) if req.url.host == "groq.test" else ok("from gemini")

    c = client_with(handler, [Provider("groq", "https://groq.test", "bad", ["a", "b"]),
                              Provider("gemini", "https://gemini.test", "k", ["c"])])
    assert c.chat([{"role": "user", "content": "hi"}]) == "from gemini"
    assert calls == ["groq.test", "gemini.test"]


def test_reasoning_effort_only_for_gpt_oss_and_clear_error_when_all_fail():
    bodies = []

    def handler(req):
        bodies.append(__import__("json").loads(req.content))
        return httpx.Response(404)

    c = client_with(handler, [Provider("groq", "https://x", "k", ["openai/gpt-oss-120b", "qwen"])])
    with pytest.raises(LLMError, match="model not found"):
        c.chat([{"role": "user", "content": "hi"}])
    assert bodies[0]["reasoning_effort"] == "low" and "reasoning_effort" not in bodies[1]


def test_overloaded_model_falls_through_to_lighter_model():
    def handler(req):
        model = __import__("json").loads(req.content)["model"]
        return httpx.Response(503) if model == "flash" else ok("lite answered")

    c = client_with(handler, [Provider("gemini", "https://x", "k", ["flash", "flash-lite"])])
    assert c.chat([{"role": "user", "content": "hi"}]) == "lite answered"
