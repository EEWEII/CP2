"""DeepSeek chat client with caching and retries (design D6, answer-generation spec).

DeepSeek exposes an OpenAI-compatible API, so the ``openai`` SDK is used with
DeepSeek's base URL. Every call is deterministic (``temperature = 0`` unless a
caller overrides it explicitly) and goes through :class:`sarag.cache.LLMCache`
when one is given: an identical (model, messages, params) request is answered
from the cache and makes no API call.

The API key comes from the ``DEEPSEEK_API_KEY`` environment variable or a
git-ignored ``.env`` file. It is read once, when the client is created, so a
missing key stops a run before any question is processed. The key is only
passed to the SDK; it is never logged, cached, or written to results.

Rate limits (HTTP 429), server errors (5xx), timeouts and connection errors are
retried with exponentially increasing delays, up to ``max_attempts`` calls in
total. Other errors (for example, an invalid request or a wrong key) are not
retried. When every attempt fails, :class:`LLMCallError` is raised so the
caller can record the failure for that question.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sarag.cache import LLMCache

API_KEY_ENV = "DEEPSEEK_API_KEY"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_PARAMS: dict[str, Any] = {"temperature": 0.0, "max_tokens": 256}
"""Request parameters used unless overridden; they are part of the cache key."""

Message = Mapping[str, str]


class LLMError(RuntimeError):
    """Base class for LLM client errors."""


class MissingAPIKeyError(LLMError):
    pass


class LLMCallError(LLMError):
    """All attempts of one request failed (or it failed with a non-retryable error)."""

    def __init__(self, message: str, attempts: int, retryable: bool) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.retryable = retryable


def load_api_key(env_file: str | Path | None = ".env") -> str:
    """The API key from the environment, else from ``env_file``.

    ``env_file`` is read without changing ``os.environ``. Raises
    :class:`MissingAPIKeyError` with setup instructions when no key is found.
    """
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key and env_file is not None and Path(env_file).is_file():
        from dotenv import dotenv_values

        key = (dotenv_values(env_file).get(API_KEY_ENV) or "").strip()
    if not key:
        location = f" or in {Path(env_file)}" if env_file is not None else ""
        raise MissingAPIKeyError(
            f"No DeepSeek API key found. Set the {API_KEY_ENV} environment variable{location}, "
            f"e.g. a line '{API_KEY_ENV}=sk-...' in a git-ignored .env file in the project root."
        )
    return key


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    model: str
    """Model name reported by the API (or the requested name for cached old entries)."""
    finish_reason: str | None
    usage: dict[str, Any] = field(default_factory=dict)
    cached: bool = False
    attempts: int = 0
    """API calls made for this result (0 when served from the cache)."""


def _is_retryable(exc: Exception) -> bool:
    import openai

    if isinstance(exc, (openai.RateLimitError, openai.InternalServerError,
                        openai.APIConnectionError)):  # APITimeoutError is a connection error
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and (status == 429 or status >= 500)


def _response_record(response: Any) -> dict[str, Any]:
    choice = response.choices[0]
    usage = getattr(response, "usage", None)
    if usage is not None and hasattr(usage, "model_dump"):
        usage = usage.model_dump(exclude_none=True)
    return {
        "content": choice.message.content or "",
        "finish_reason": getattr(choice, "finish_reason", None),
        "model": getattr(response, "model", None),
        "usage": dict(usage or {}),
    }


class DeepSeekClient:
    """Chat completions from DeepSeek, cached and retried.

    ``client`` can be any object with ``chat.completions.create(**kwargs)``
    (tests pass a fake); by default an ``openai.OpenAI`` client is created with
    the SDK's own retries switched off, so retries are counted here only.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        params: Mapping[str, Any] | None = None,
        cache: LLMCache | None = None,
        max_attempts: int = 6,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        timeout: float = 60.0,
        env_file: str | Path | None = ".env",
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
        api_key = api_key or load_api_key(env_file)
        self.model = model
        self.base_url = base_url
        self.params = {**DEFAULT_PARAMS, **dict(params or {})}
        self.cache = cache
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep
        self.api_calls = 0
        """API calls made by this client (thread-safe; retries count separately)."""
        self._calls_lock = threading.Lock()
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        self._client = client

    def delay(self, attempt: int) -> float:
        """Wait after failed attempt ``attempt`` (1-based): base, 2x base, 4x base, ... capped."""
        return min(self.max_delay, self.base_delay * 2 ** (attempt - 1))

    def complete(self, messages: Sequence[Message], **params: Any) -> Completion:
        """One chat completion for ``messages``; ``params`` override the client defaults."""
        messages = [dict(m) for m in messages]
        request_params = {**self.params, **params}
        if self.cache is not None:
            stored = self.cache.get(self.model, messages, request_params)
            if stored is not None:
                return Completion(
                    text=stored["content"],
                    model=stored.get("model") or self.model,
                    finish_reason=stored.get("finish_reason"),
                    usage=dict(stored.get("usage") or {}),
                    cached=True,
                )

        for attempt in range(1, self.max_attempts + 1):
            with self._calls_lock:
                self.api_calls += 1
            try:
                response = self._client.chat.completions.create(
                    model=self.model, messages=messages, **request_params
                )
            except Exception as exc:
                retryable = _is_retryable(exc)
                if not retryable or attempt == self.max_attempts:
                    raise LLMCallError(
                        f"LLM call failed after {attempt} attempt(s): "
                        f"{type(exc).__name__}: {exc}",
                        attempts=attempt,
                        retryable=retryable,
                    ) from exc
                self._sleep(self.delay(attempt))
                continue
            record = _response_record(response)
            if self.cache is not None:
                self.cache.put(self.model, messages, request_params, record)
            return Completion(
                text=record["content"],
                model=record["model"] or self.model,
                finish_reason=record["finish_reason"],
                usage=record["usage"],
                cached=False,
                attempts=attempt,
            )
        raise AssertionError("unreachable")  # the loop always returns or raises
