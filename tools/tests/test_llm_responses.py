"""Tests for ``llm_research.llm_responses`` -- the shared Responses API helper.

``tools/gpt.py`` and ``server/llm.py`` both post to the OpenAI Responses API;
this module is the single home for the request shape, so these tests pin the
behaviour both rely on. Pure/no network: ``requests.post`` (used by
``tools.common.post_json``) is stubbed.
"""

import pytest

from tools import common
from llm_research import llm_responses


class _Response:
    status_code = 200
    reason = "OK"

    def __init__(self, payload):
        self._payload = payload

    @property
    def ok(self):
        return True

    def json(self):
        return self._payload


def _capture_post(monkeypatch, payload):
    """Stub ``requests.post`` and return the captured call details."""
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return _Response(payload)

    monkeypatch.setattr(common.requests, "post", fake_post)
    return captured


def test_builds_plain_body_without_tool_options(monkeypatch):
    captured = _capture_post(monkeypatch, {"output_text": "hi"})

    data = llm_responses.responses_completions(
        "https://api.openai.com/v1/responses", "sk-key", "gpt-5", "hello"
    )

    assert data == {"output_text": "hi"}
    assert captured["url"] == "https://api.openai.com/v1/responses"
    assert captured["headers"]["Authorization"] == "Bearer sk-key"
    # No tools/tool_choice/include keys when the caller omits them.
    assert captured["json"] == {"model": "gpt-5", "input": "hello"}


def test_adds_tool_options_only_when_provided(monkeypatch):
    captured = _capture_post(monkeypatch, {"output_text": "hi"})
    tools = [{"type": "web_search"}]

    llm_responses.responses_completions(
        "https://api.openai.com/v1/responses",
        "sk-key",
        "gpt-5",
        "hello",
        tools=tools,
        tool_choice={"type": "web_search"},
        include=["web_search_call.action.sources"],
    )

    assert captured["json"]["tools"] == tools
    assert captured["json"]["tool_choice"] == {"type": "web_search"}
    assert captured["json"]["include"] == ["web_search_call.action.sources"]


def test_missing_key_raises_before_posting(monkeypatch):
    def fail_post(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("post must not run without an API key")

    monkeypatch.setattr(common.requests, "post", fail_post)

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is not set"):
        llm_responses.responses_completions(
            "https://api.openai.com/v1/responses",
            "",
            "gpt-5",
            "hello",
            api_key_name="OPENAI_API_KEY",
        )
