"""Async SubQ Savant 1.4 Chat Completions client with reasoning telemetry and backoff."""

from __future__ import annotations

import asyncio
import os
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_BASE_URL = "https://api.subq.ai/v1"
DEFAULT_MODEL = "subq-savant-1.4"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504, 529})


@dataclass
class CompletionResult:
    """Normalized response + token/cache/reasoning telemetry from SubQ Savant 1.4."""

    content: str
    reasoning: str
    finish_reason: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    latency_s: float
    request_id: str = ""
    http_status: int = 200
    error: str = ""


class SubQClient:
    """Async OpenAI-compatible client tailored for SubQ Savant 1.4 (4M context)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout_s: float = 360.0,
        max_retries: int = 6,
    ) -> None:
        self.api_key = api_key or os.environ.get("SUBQ_API_KEY", "")
        if not self.api_key:
            raise ValueError("SUBQ_API_KEY environment variable or api_key argument is required.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> SubQClient:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout_s, connect=30.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: str = "high",
        max_tokens: int = 24000,
        metadata: dict[str, str] | None = None,
    ) -> CompletionResult:
        """Send a single Chat Completions request with retries and backoff."""
        if self._client is None:
            raise RuntimeError("SubQClient must be used inside an async with block.")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": DEFAULT_USER_AGENT,
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "reasoning_effort": reasoning_effort,
            "max_tokens": max_tokens,
        }
        if metadata:
            payload["metadata"] = {str(k)[:64]: str(v)[:512] for k, v in metadata.items()}

        url = f"{self.base_url}/chat/completions"
        last_err = ""
        last_status = 0

        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                resp = await self._client.post(url, headers=headers, json=payload)
                dt = time.perf_counter() - t0
                last_status = resp.status_code
                req_id = resp.headers.get("x-request-id", "")

                if resp.status_code == 200:
                    data = resp.json()
                    if not isinstance(data, dict):
                        raise ValueError("Expected JSON object in 200 response")
                    choices = data.get("choices")
                    if (
                        not isinstance(choices, list)
                        or not choices
                        or not isinstance(choices[0], dict)
                    ):
                        raise ValueError("Missing valid choices[0] in 200 response")
                    choice = choices[0]
                    msg = choice.get("message") or {}
                    usage = data.get("usage") or {}
                    if not isinstance(msg, dict) or not isinstance(usage, dict):
                        raise ValueError("Invalid message or usage object in 200 response")
                    p_det = usage.get("prompt_tokens_details") or {}
                    c_det = usage.get("completion_tokens_details") or {}
                    return CompletionResult(
                        content=str(msg.get("content") or ""),
                        reasoning=str(msg.get("reasoning") or ""),
                        finish_reason=str(choice.get("finish_reason") or ""),
                        prompt_tokens=int(usage.get("prompt_tokens") or 0),
                        cached_tokens=int(p_det.get("cached_tokens") or 0)
                        if isinstance(p_det, dict)
                        else 0,
                        completion_tokens=int(usage.get("completion_tokens") or 0),
                        reasoning_tokens=int(c_det.get("reasoning_tokens") or 0)
                        if isinstance(c_det, dict)
                        else 0,
                        total_tokens=int(usage.get("total_tokens") or 0),
                        latency_s=dt,
                        request_id=req_id,
                        http_status=200,
                    )

                last_err = resp.text[:400]
                if resp.status_code not in RETRYABLE_STATUS:
                    return CompletionResult(
                        content="",
                        reasoning="",
                        finish_reason="error",
                        prompt_tokens=0,
                        cached_tokens=0,
                        completion_tokens=0,
                        reasoning_tokens=0,
                        total_tokens=0,
                        latency_s=dt,
                        request_id=req_id,
                        http_status=resp.status_code,
                        error=f"HTTP {resp.status_code}: {last_err}",
                    )
            except (
                httpx.TimeoutException,
                httpx.TransportError,
                httpx.DecodingError,
                ValueError,
                TypeError,
            ) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                last_status = 0

            if attempt + 1 < self.max_retries:
                sleep_s = min(60.0, (2.0**attempt) * 1.5 + random.uniform(0.2, 1.5))
                await asyncio.sleep(sleep_s)

        return CompletionResult(
            content="",
            reasoning="",
            finish_reason="error",
            prompt_tokens=0,
            cached_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            total_tokens=0,
            latency_s=0.0,
            http_status=last_status,
            error=f"Exhausted retries (last status={last_status}): {last_err}",
        )
