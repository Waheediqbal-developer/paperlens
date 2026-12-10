"""Minimal client for any OpenAI-compatible chat completions API.

Groq and Google Gemini both expose OpenAI-compatible endpoints with free
tiers, so one small client covers both.

Resilience:
- Providers are tried in order; if one fails (bad key, rate limit, outage),
  the next one answers.
- Each provider has a list of models. Providers retire models regularly, so a
  404 "model not found" moves on to the next model instead of failing.
- GROQ_MODEL / GEMINI_MODEL accept a comma-separated list to override.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

import httpx

log = logging.getLogger(__name__)

DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b,openai/gpt-oss-20b",
    # "-latest" aliases are moved forward by Google on each release, so they
    # survive model retirements; the pinned name is a last resort.
    "gemini": "gemini-flash-latest,gemini-flash-lite-latest,gemini-3.5-flash",
}


@dataclass
class Provider:
    name: str
    base_url: str
    api_key: str
    models: list[str] = field(default_factory=list)


def _key(name: str) -> str:
    """Read an API key, tolerating quotes/spaces pasted around it (common on Windows)."""
    return os.getenv(name, "").strip().strip('"').strip("'").strip()


def _models(env: str, provider: str) -> list[str]:
    raw = os.getenv(env) or DEFAULT_MODELS[provider]
    return [m.strip() for m in raw.split(",") if m.strip()]


def _extra(model: str) -> dict:
    # gpt-oss models "think" before answering. Low effort keeps answers fast and
    # stops the thinking from using up the token budget meant for the answer.
    return {"reasoning_effort": "low"} if "gpt-oss" in model else {}


def providers_from_env() -> list[Provider]:
    found = []
    if _key("GROQ_API_KEY"):
        found.append(Provider("groq", "https://api.groq.com/openai/v1",
                              _key("GROQ_API_KEY"), _models("GROQ_MODEL", "groq")))
    if _key("GEMINI_API_KEY"):
        found.append(Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
                              _key("GEMINI_API_KEY"), _models("GEMINI_MODEL", "gemini")))
    return found


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, providers: list[Provider], timeout: float = 30.0):
        self.providers = providers
        self.http = httpx.Client(timeout=timeout)

    def chat(self, messages: list[dict], temperature: float = 0.2, max_tokens: int = 1500) -> str:
        if not self.providers:
            raise LLMError("No LLM provider configured. Set GROQ_API_KEY or GEMINI_API_KEY.")
        errors = []
        for p in self.providers:
            for model in p.models:
                try:
                    r = self.http.post(
                        f"{p.base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {p.api_key}"},
                        json={"model": model, "messages": messages, "temperature": temperature,
                              "max_tokens": max_tokens, **_extra(model)},
                    )
                except httpx.HTTPError as e:
                    errors.append(f"{p.name}/{model}: {type(e).__name__}")
                    log.warning("%s/%s request failed: %s", p.name, model, e)
                    break  # network problem: try the next provider
                if r.status_code in (401, 403):
                    errors.append(f"{p.name}: API key rejected ({r.status_code})")
                    log.warning("%s: API key rejected (%s); check the key in your environment variables",
                                p.name, r.status_code)
                    break  # another model won't fix a bad key
                if r.status_code == 404:
                    errors.append(f"{p.name}/{model}: model not found")
                    log.warning("%s: model %r not found, trying the next one", p.name, model)
                    continue
                if r.status_code == 429 or r.status_code >= 500:
                    errors.append(f"{p.name}/{model}: HTTP {r.status_code}")
                    log.warning("%s/%s busy or rate-limited (HTTP %s), trying the next model",
                                p.name, model, r.status_code)
                    continue  # overload is per model; a lighter model often still answers
                if r.status_code >= 400:
                    errors.append(f"{p.name}/{model}: HTTP {r.status_code}")
                    log.warning("%s/%s: HTTP %s %s", p.name, model, r.status_code, r.text[:200])
                    break  # bad request: try the next provider
                content = (r.json()["choices"][0]["message"].get("content") or "").strip()
                if content:
                    return content
                errors.append(f"{p.name}/{model}: empty answer")
                log.warning("%s/%s returned an empty answer", p.name, model)
        raise LLMError("All providers failed: " + "; ".join(errors))
