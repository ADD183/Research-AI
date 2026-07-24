from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import httpx

from app.core.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class LLMHealth:
    provider: str
    model: str
    reachable: bool
    message: str


class TokenBucket:
    def __init__(self, capacity: int, refill_per_second: float):
        self.capacity = capacity
        self.tokens = float(capacity)
        self.refill_per_second = refill_per_second
        self.last = asyncio.get_event_loop().time()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            while self.tokens < 1.0:
                await asyncio.sleep(0.05)
                now = asyncio.get_event_loop().time()
                self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.refill_per_second)
                self.last = now
            self.tokens -= 1.0


class LLMClient:
    def __init__(self, provider_override: str | None = None) -> None:
        self.settings = get_settings()
        self.provider = (provider_override or self.settings.llm_provider).lower()
        self.bucket = TokenBucket(capacity=30, refill_per_second=0.5)

    async def generate(self, prompt: str, stream: bool = False) -> str | AsyncGenerator[str, None]:
        if stream:
            return self._generate_stream(prompt)
        return await self._generate_text(prompt)

    async def health(self) -> LLMHealth:
        if self.provider == "ollama":
            return await self._ollama_health()
        if self.provider == "groq":
            return await self._groq_health()
        if self.provider == "openai":
            return await self._openai_health()
        return LLMHealth(provider=self.provider, model="unknown", reachable=False, message="Unsupported provider")

    async def _generate_text(self, prompt: str) -> str:
        if self.provider == "ollama":
            return await self._ollama_generate(prompt)
        if self.provider == "groq":
            try:
                await self.bucket.acquire()
                return await self._openai_compatible_generate(
                    base_url="https://api.groq.com/openai/v1",
                    api_key_name="GROQ_API_KEY",
                    model_name=self.settings.groq_model,
                    prompt=prompt,
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429 and self.settings.llm_fallback_to_ollama:
                    logger.warning("Groq rate-limited. Falling back to Ollama.")
                    return await self._ollama_generate(prompt)
                raise
        if self.provider == "openai":
            return await self._openai_compatible_generate(
                base_url="https://api.openai.com/v1",
                api_key_name="OPENAI_API_KEY",
                model_name=self.settings.openai_model,
                prompt=prompt,
            )
        raise ValueError(f"Unsupported provider: {self.provider}")

    async def _generate_stream(self, prompt: str) -> AsyncGenerator[str, None]:
        text = await self._generate_text(prompt)
        for token in text.split():
            yield token + " "

    async def _ollama_health(self) -> LLMHealth:
        async with httpx.AsyncClient(timeout=5.0) as client:
            try:
                response = await client.get(f"{self.settings.ollama_base_url}/api/tags")
                response.raise_for_status()
                return LLMHealth(
                    provider="ollama",
                    model=self.settings.ollama_model,
                    reachable=True,
                    message="Reachable",
                )
            except Exception:
                return LLMHealth(
                    provider="ollama",
                    model=self.settings.ollama_model,
                    reachable=False,
                    message="Ollama unreachable. Run `ollama serve` and `ollama pull llama3.1:8b`.",
                )

    async def _groq_health(self) -> LLMHealth:
        api_key = os.getenv("GROQ_API_KEY", "")
        if not api_key:
            return LLMHealth(provider="groq", model=self.settings.groq_model, reachable=False, message="Missing GROQ_API_KEY")
        return LLMHealth(provider="groq", model=self.settings.groq_model, reachable=True, message="Configured")

    async def _openai_health(self) -> LLMHealth:
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            return LLMHealth(provider="openai", model=self.settings.openai_model, reachable=False, message="Missing OPENAI_API_KEY")
        return LLMHealth(provider="openai", model=self.settings.openai_model, reachable=True, message="Configured")

    async def _ollama_generate(self, prompt: str) -> str:
        payload = {
            "model": self.settings.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.settings.llm_temperature,
            },
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(f"{self.settings.ollama_base_url}/api/generate", json=payload)
            response.raise_for_status()
            return response.json().get("response", "")

    async def _openai_compatible_generate(self, base_url: str, api_key_name: str, model_name: str, prompt: str) -> str:
        api_key = os.getenv(api_key_name, "")
        if not api_key:
            raise ValueError(f"Missing API key: {api_key_name}")

        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.settings.llm_temperature,
            "max_tokens": self.settings.llm_max_tokens,
        }
        headers = {"Authorization": f"Bearer {api_key}"}
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(f"{base_url}/chat/completions", json=payload, headers=headers)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
