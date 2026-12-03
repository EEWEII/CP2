"""Streamlit page without an upload: defaults and the missing-key state (tasks 10.4, 10.5).

Uploads cannot be simulated with ``AppTest``; they are checked by hand (docs/app.md).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sarag import llm

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _run(monkeypatch, key: str | None):
    def fake_load_api_key(env_file=None):
        if key is None:
            raise llm.MissingAPIKeyError("No DeepSeek API key found. Set DEEPSEEK_API_KEY.")
        return key

    monkeypatch.setattr(llm, "load_api_key", fake_load_api_key)
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception
    return app


def test_missing_key_shows_a_message_and_disables_questions(monkeypatch):
    app = _run(monkeypatch, key=None)
    assert any("API key is not configured" in e.value for e in app.error)
    assert app.chat_input[0].disabled


def test_with_a_key_questions_wait_for_an_upload(monkeypatch):
    app = _run(monkeypatch, key="sk-test")
    assert not app.error
    assert app.chat_input[0].disabled  # no paper yet
    assert "Upload a paper first" in app.chat_input[0].placeholder


def test_sidebar_defaults_are_the_best_evaluated_configuration(monkeypatch):
    app = _run(monkeypatch, key="sk-test")
    assert app.sidebar.selectbox[0].value == "SEC+H"
    # The interface shows strategy names, not the code ids.
    assert app.sidebar.selectbox[0].options == [
        "Section+Heading (default)", "Section", "Paragraph", "Fixed-size", "Semantic"]
    assert app.sidebar.select_slider[0].value == 1000
    assert app.sidebar.toggle[0].value is False
