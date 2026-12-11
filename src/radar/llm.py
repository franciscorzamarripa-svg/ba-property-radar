"""Minimal, swappable LLM clients over plain HTTP. Free tiers only: Gemini (Google AI Studio) first, Groq as fallback.

No SDKs and no vendor lock-in: a provider is anything with `complete(system, user, json_mode) -> str`.
Keys come from the environment (GEMINI_API_KEY, GROQ_API_KEY); nothing is stored in the repo."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from typing import Protocol

import httpx


class ProviderError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str: ...


class GeminiLLM:
    name = "gemini"
    url = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, api_key: str | None = None, models: str | None = None, timeout: float = 30,
                 client: httpx.Client | None = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ProviderError("GEMINI_API_KEY is not set")
        # Comma-separated: when one model is overloaded (429/503, common on the free tier) the next one is tried.
        models = models or os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest,gemini-flash-latest")
        self.models = [m.strip() for m in models.split(",") if m.strip()]
        self.timeout = timeout
        self.client = client or httpx.Client(timeout=timeout)

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        payload: dict = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0.1},
        }
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"
        errors = []
        for attempt, model in enumerate(self.models * 2):  # two passes: free-tier 503s are usually short spikes
            if attempt == len(self.models):
                time.sleep(1.5)
            try:
                r = self.client.post(self.url.format(model=model), headers={"x-goog-api-key": self.api_key}, json=payload)
            except httpx.HTTPError as exc:
                errors.append(f"{model}: {exc.__class__.__name__}")
                continue
            if r.status_code in (429, 500, 503):
                errors.append(f"{model}: HTTP {r.status_code}")
                continue
            if r.status_code != 200:
                raise ProviderError(f"gemini {model} HTTP {r.status_code}: {r.text[:200]}")
            try:
                return "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"])
            except (KeyError, IndexError) as exc:
                raise ProviderError(f"gemini: unexpected response {r.text[:200]}") from exc
        raise ProviderError("gemini: all models busy or unreachable (" + "; ".join(errors) + ")")


class OpenAICompatibleLLM:
    name = "openai-compatible"

    def __init__(self, base_url: str, api_key: str | None, model: str, timeout: float = 45, client: httpx.Client | None = None):
        if not api_key:
            raise ProviderError(f"{self.name}: API key is not set")
        self.base_url, self.api_key, self.model = base_url.rstrip("/"), api_key, model
        self.client = client or httpx.Client(timeout=timeout)

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        payload: dict = {"model": self.model, "temperature": 0.1,
                         "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            r = self.client.post(f"{self.base_url}/chat/completions", headers={"Authorization": f"Bearer {self.api_key}"}, json=payload)
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.name}: {exc.__class__.__name__}") from exc
        if r.status_code != 200:
            raise ProviderError(f"{self.name} HTTP {r.status_code}: {r.text[:200]}")
        try:
            return r.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise ProviderError(f"{self.name}: unexpected response {r.text[:200]}") from exc


class GroqLLM(OpenAICompatibleLLM):
    name = "groq"

    def __init__(self, api_key: str | None = None, model: str | None = None, client: httpx.Client | None = None):
        super().__init__("https://api.groq.com/openai/v1", api_key or os.getenv("GROQ_API_KEY"),
                         model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), client=client)


class FallbackLLM:
    """Tries each provider in order; `last_used` tells which one answered (shown in traces)."""

    name = "fallback"

    def __init__(self, providers: Sequence[LLM]):
        if not providers:
            raise ProviderError("no LLM providers configured")
        self.providers = list(providers)
        self.last_used: str | None = None
        self.errors: list[str] = []

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        for p in self.providers:
            try:
                out = p.complete(system, user, json_mode=json_mode)
                self.last_used = p.name
                return out
            except ProviderError as exc:
                self.errors.append(str(exc))
        raise ProviderError("all providers failed: " + " | ".join(self.errors[-len(self.providers):]))


class ScriptedLLM:
    """Test double: returns canned outputs (or the result of a function of the prompt)."""

    name = "scripted"

    def __init__(self, *responses: str | Callable[[str, str], str]):
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        self.calls.append((system, user))
        if not self.responses:
            raise ProviderError("scripted: no responses left")
        r = self.responses.pop(0)
        return r(system, user) if callable(r) else r


def get_llm(provider: str = "auto") -> LLM | None:
    """'auto' = every provider with a key, Gemini first; 'offline' = None (rule-based planner + template answers)."""
    if provider == "offline":
        return None
    factories = {"gemini": GeminiLLM, "groq": GroqLLM}
    names = list(factories) if provider == "auto" else [provider]
    providers = []
    for n in names:
        try:
            providers.append(factories[n]())
        except ProviderError:
            if provider != "auto":
                raise
    return FallbackLLM(providers) if providers else None
