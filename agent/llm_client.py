"""
Этап 3.1 (LLM Transport Layer + Multi-Provider Failover Router):
Клиент для работы с несколькими LLM-провайдерами с автоматическим переключением
при исчерпании лимитов (HTTP 429 / 402), таймаутах или сбоях (5xx).

Поддерживаемые провайдеры (собираются автоматически из переменных окружения):
1. Groq (`GROQ_API_KEY`) — сверхбыстрый бесплатный tier (llama-3.3-70b-versatile)
2. Google Gemini (`GEMINI_API_KEY`) — щедрый бесплатный tier (gemini-2.5-flash)
3. OpenRouter (`OPENROUTER_API_KEY`) — пул :free моделей (qwen/qwen-2.5-72b-instruct:free)
4. Custom OpenAI-compatible (`OPENAI_API_KEY` + `OPENAI_BASE_URL`)
5. Локальная Ollama (`OLLAMA_BASE_URL`, если запущена)
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {401, 402, 403, 408, 429, 500, 502, 503, 504}


@dataclass
class ProviderConfig:
    name: str
    kind: str  # "openai_compatible" | "ollama"
    base_url: str
    model: str
    api_key: str = ""


def build_provider_chain() -> list[ProviderConfig]:
    """Собирает цепочку провайдеров по приоритету из переменных окружения."""
    chain: list[ProviderConfig] = []

    yandex_key = os.getenv("YANDEX_API_KEY", "").strip()
    yandex_folder = os.getenv("YANDEX_FOLDER_ID", "").strip()
    if yandex_key and yandex_folder:
        chain.append(
            ProviderConfig(
                name="yandexgpt",
                kind="openai_compatible",
                base_url="https://llm.api.cloud.yandex.net",
                model=os.getenv(
                    "YANDEX_MODEL", f"gpt://{yandex_folder}/yandexgpt-lite/latest"
                ),
                api_key=yandex_key,
            )
        )

    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if deepseek_key:
        chain.append(
            ProviderConfig(
                name="deepseek",
                kind="openai_compatible",
                base_url="https://api.deepseek.com",
                model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                api_key=deepseek_key,
            )
        )

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        chain.append(
            ProviderConfig(
                name="groq",
                kind="openai_compatible",
                base_url="https://api.groq.com/openai",
                model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                api_key=groq_key,
            )
        )

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        chain.append(
            ProviderConfig(
                name="gemini",
                kind="openai_compatible",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                api_key=gemini_key,
            )
        )

    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if openrouter_key:
        chain.append(
            ProviderConfig(
                name="openrouter",
                kind="openai_compatible",
                base_url="https://openrouter.ai/api",
                model=os.getenv(
                    "OPENROUTER_MODEL", "qwen/qwen-2.5-72b-instruct:free"
                ),
                api_key=openrouter_key,
            )
        )

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        chain.append(
            ProviderConfig(
                name="openai_compatible",
                kind="openai_compatible",
                base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com").rstrip("/"),
                model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
                api_key=openai_key,
            )
        )

    # Локальная Ollama как резерв или основной локальный провайдер
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")
    if ollama_url and (not chain or os.getenv("ENABLE_OLLAMA_FALLBACK", "true").lower() == "true"):
        chain.append(
            ProviderConfig(
                name="ollama",
                kind="ollama",
                base_url=ollama_url,
                model=os.getenv("OLLAMA_MODEL", os.getenv("LLM_MODEL", "qwen2.5:3b")),
            )
        )

    return chain


class LLMClient:
    def __init__(self, providers: list[ProviderConfig] | None = None) -> None:
        self.providers = providers if providers is not None else build_provider_chain()
        self.timeout = httpx.Timeout(connect=10.0, read=360.0, write=30.0, pool=10.0)

    @property
    def primary_label(self) -> str:
        if not self.providers:
            return "none"
        p = self.providers[0]
        return f"{p.name}:{p.model}"

    @property
    def base_url(self) -> str:
        for p in self.providers:
            if p.kind == "ollama":
                return p.base_url
        return self.providers[0].base_url if self.providers else ""

    @property
    def provider(self) -> str:
        return self.providers[0].name if self.providers else "none"

    @property
    def model(self) -> str:
        return self.providers[0].model if self.providers else "none"

    async def _chat_once(
        self,
        p: ProviderConfig,
        messages: list[dict[str, str]],
        temperature: float,
    ) -> str:
        if p.kind == "ollama":
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    f"{p.base_url}/api/chat",
                    json={
                        "model": p.model,
                        "messages": messages,
                        "stream": False,
                        "options": {"temperature": temperature, "num_ctx": 4096},
                    },
                )
                resp.raise_for_status()
                return resp.json()["message"]["content"]

        headers = {"Content-Type": "application/json"}
        if p.api_key:
            headers["Authorization"] = f"Bearer {p.api_key}"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{p.base_url}/v1/chat/completions",
                headers=headers,
                json={
                    "model": p.model,
                    "messages": messages,
                    "temperature": temperature,
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

    async def _stream_once(
        self,
        p: ProviderConfig,
        messages: list[dict[str, str]],
        temperature: float,
    ) -> AsyncIterator[str]:
        if p.kind == "ollama":
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST",
                    f"{p.base_url}/api/chat",
                    json={
                        "model": p.model,
                        "messages": messages,
                        "stream": True,
                        "options": {"temperature": temperature, "num_ctx": 4096},
                    },
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        data: dict[str, Any] = json.loads(line)
                        chunk = data.get("message", {}).get("content", "")
                        if chunk:
                            yield chunk
                        if data.get("done"):
                            break
            return

        headers = {"Content-Type": "application/json"}
        if p.api_key:
            headers["Authorization"] = f"Bearer {p.api_key}"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST",
                f"{p.base_url}/v1/chat/completions",
                headers=headers,
                json={
                    "model": p.model,
                    "messages": messages,
                    "temperature": temperature,
                    "stream": True,
                },
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        break
                    data = json.loads(payload)
                    delta = (
                        data.get("choices", [{}])[0]
                        .get("delta", {})
                        .get("content", "")
                    )
                    if delta:
                        yield delta

    async def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.6,
    ) -> str:
        """Выполняет запрос с автоматическим failover по цепочке провайдеров."""
        errors: list[str] = []
        for p in self.providers:
            try:
                return await self._chat_once(p, messages, temperature)
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                errors.append(f"{p.name}: HTTP {code}")
                logger.warning("Provider %s failed with HTTP %s, switching...", p.name, code)
                if code not in RETRYABLE_STATUS_CODES:
                    continue
            except (httpx.RequestError, KeyError) as exc:
                errors.append(f"{p.name}: {exc}")
                logger.warning("Provider %s error (%s), switching...", p.name, exc)

        raise RuntimeError(
            "Все LLM-провайдеры недоступны или исчерпали лимит: " + "; ".join(errors)
        )

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.6,
    ) -> AsyncIterator[str]:
        """Потоковая генерация с автоматическим failover до получения первого токена."""
        errors: list[str] = []
        for p in self.providers:
            emitted_any = False
            try:
                async for chunk in self._stream_once(p, messages, temperature):
                    emitted_any = True
                    yield chunk
                return
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                errors.append(f"{p.name}: HTTP {code}")
                logger.warning("Stream provider %s failed (HTTP %s), switching...", p.name, code)
                if emitted_any:
                    raise
            except (httpx.RequestError, KeyError) as exc:
                errors.append(f"{p.name}: {exc}")
                logger.warning("Stream provider %s error (%s), switching...", p.name, exc)
                if emitted_any:
                    raise

        raise RuntimeError(
            "Все LLM-провайдеры недоступны или исчерпали лимит: " + "; ".join(errors)
        )
