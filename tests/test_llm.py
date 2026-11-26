"""DeepSeek client and LLM cache, with a mocked API (tasks 6.1, 6.2)."""

import sqlite3
from types import SimpleNamespace

import httpx2
import openai
import pytest

from sarag.cache import LLMCache, llm_request_key
from sarag.llm import (
    API_KEY_ENV,
    DEFAULT_MODEL,
    DeepSeekClient,
    LLMCallError,
    MissingAPIKeyError,
    load_api_key,
)

SECRET = "sk-test-secret-0123456789"
MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi?"}]


def _response(text="Yes", model=DEFAULT_MODEL):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        model=model,
        usage=SimpleNamespace(model_dump=lambda exclude_none=True: {"prompt_tokens": 10,
                                                                     "completion_tokens": 1}),
    )


def _status_error(cls, status):
    request = httpx2.Request("POST", "https://api.deepseek.com/chat/completions")
    return cls(f"HTTP {status}", response=httpx2.Response(status, request=request), body=None)


class FakeAPI:
    """Stands in for ``openai.OpenAI``: returns or raises the scripted outcomes in order."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0) if self.outcomes else _response()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _client(api, cache=None, **kwargs):
    sleeps = []
    client = DeepSeekClient(SECRET, client=api, cache=cache, sleep=sleeps.append, **kwargs)
    return client, sleeps


# --- API key --------------------------------------------------------------------


def test_missing_key_raises_with_instructions(monkeypatch, tmp_path):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    with pytest.raises(MissingAPIKeyError, match=API_KEY_ENV) as info:
        DeepSeekClient(env_file=tmp_path / "missing.env", client=FakeAPI())
    assert ".env" in str(info.value)


def test_blank_key_counts_as_missing(monkeypatch, tmp_path):
    monkeypatch.setenv(API_KEY_ENV, "   ")
    with pytest.raises(MissingAPIKeyError):
        load_api_key(tmp_path / "missing.env")


def test_key_from_env_file_without_touching_environ(monkeypatch, tmp_path):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"{API_KEY_ENV}={SECRET}\n", encoding="utf-8")
    assert load_api_key(env_file) == SECRET
    import os

    assert API_KEY_ENV not in os.environ


def test_environment_takes_precedence(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(f"{API_KEY_ENV}=from-file\n", encoding="utf-8")
    monkeypatch.setenv(API_KEY_ENV, "from-env")
    assert load_api_key(env_file) == "from-env"


# --- requests and retries -------------------------------------------------------


def test_request_is_deterministic_and_uses_model():
    api = FakeAPI(_response("No"))
    client, _ = _client(api)
    result = client.complete(MESSAGES)
    assert result.text == "No" and not result.cached and result.attempts == 1
    (call,) = api.calls
    assert call["model"] == DEFAULT_MODEL
    assert call["temperature"] == 0
    assert call["messages"] == MESSAGES


def test_rate_limit_then_success_is_retried():
    api = FakeAPI(_status_error(openai.RateLimitError, 429), _response("Yes"))
    client, sleeps = _client(api, base_delay=2.0)
    result = client.complete(MESSAGES)
    assert result.text == "Yes" and result.attempts == 2
    assert len(api.calls) == 2
    assert sleeps == [2.0]


def test_delays_increase_and_are_capped():
    errors = [_status_error(openai.InternalServerError, 503) for _ in range(4)]
    api = FakeAPI(*errors, _response("ok"))
    client, sleeps = _client(api, base_delay=1.0, max_delay=5.0)
    assert client.complete(MESSAGES).text == "ok"
    assert sleeps == [1.0, 2.0, 4.0, 5.0]


def test_connection_errors_are_retried():
    request = httpx2.Request("POST", "https://api.deepseek.com/chat/completions")
    api = FakeAPI(openai.APITimeoutError(request=request), _response("ok"))
    client, sleeps = _client(api)
    assert client.complete(MESSAGES).text == "ok"
    assert len(sleeps) == 1


def test_all_attempts_failing_raises_call_error():
    api = FakeAPI(*[_status_error(openai.RateLimitError, 429) for _ in range(3)])
    client, sleeps = _client(api, max_attempts=3)
    with pytest.raises(LLMCallError) as info:
        client.complete(MESSAGES)
    assert info.value.attempts == 3 and info.value.retryable
    assert len(api.calls) == 3 and len(sleeps) == 2


def test_client_errors_are_not_retried():
    api = FakeAPI(_status_error(openai.AuthenticationError, 401))
    client, sleeps = _client(api)
    with pytest.raises(LLMCallError) as info:
        client.complete(MESSAGES)
    assert info.value.attempts == 1 and not info.value.retryable
    assert sleeps == []


def test_error_message_does_not_contain_key():
    api = FakeAPI(_status_error(openai.AuthenticationError, 401))
    client, _ = _client(api)
    with pytest.raises(LLMCallError) as info:
        client.complete(MESSAGES)
    assert SECRET not in str(info.value)


# --- cache ----------------------------------------------------------------------


def test_repeated_request_makes_no_api_call(tmp_path):
    cache = LLMCache(tmp_path / "llm.sqlite")
    api = FakeAPI(_response("BERT [1]"))
    client, _ = _client(api, cache=cache)
    first = client.complete(MESSAGES)
    second = client.complete(MESSAGES)
    assert len(api.calls) == 1 and client.api_calls == 1
    assert not first.cached and second.cached
    assert second.text == first.text == "BERT [1]"
    assert second.usage == first.usage


def test_cache_survives_a_new_process(tmp_path):
    path = tmp_path / "llm.sqlite"
    client, _ = _client(FakeAPI(_response("Yes")), cache=LLMCache(path))
    client.complete(MESSAGES)
    client.cache.close()

    api = FakeAPI()
    restarted, _ = _client(api, cache=LLMCache(path))
    assert restarted.complete(MESSAGES).cached
    assert api.calls == []


def test_different_messages_model_or_params_miss(tmp_path):
    cache = LLMCache(tmp_path / "llm.sqlite")
    api = FakeAPI()
    client, _ = _client(api, cache=cache)
    client.complete(MESSAGES)
    client.complete([*MESSAGES[:1], {"role": "user", "content": "Hello?"}])
    client.complete(MESSAGES, max_tokens=32)
    other, _ = _client(api, cache=cache, model="deepseek-reasoner")
    other.complete(MESSAGES)
    assert len(api.calls) == 4
    assert len(cache) == 4


def test_key_is_order_independent_for_params():
    a = llm_request_key("m", MESSAGES, {"temperature": 0, "max_tokens": 5})
    b = llm_request_key("m", MESSAGES, {"max_tokens": 5, "temperature": 0})
    assert a == b


def test_failed_requests_are_not_cached(tmp_path):
    cache = LLMCache(tmp_path / "llm.sqlite")
    api = FakeAPI(_status_error(openai.AuthenticationError, 401))
    client, _ = _client(api, cache=cache)
    with pytest.raises(LLMCallError):
        client.complete(MESSAGES)
    assert len(cache) == 0


def test_cached_record_does_not_contain_api_key(tmp_path):
    path = tmp_path / "llm.sqlite"
    client, _ = _client(FakeAPI(_response("Yes")), cache=LLMCache(path))
    client.complete(MESSAGES)
    client.cache.close()

    assert SECRET.encode() not in path.read_bytes()
    with sqlite3.connect(path) as conn:
        rows = conn.execute("SELECT key, model, request, response, created_at FROM responses")
        (row,) = rows.fetchall()
    assert all(SECRET not in str(value) for value in row)
    assert '"temperature": 0' in row[2]
