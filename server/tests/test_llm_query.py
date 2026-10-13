"""Tests for the shared-helper delegation in ``server/llm.py``.

The server no longer builds request bodies itself: ``_query_chat`` delegates to
``tools.llm_chat`` and ``_query_with_web_search`` to ``tools.llm_responses`` +
``tools.openai_responses``. These tests pin that wiring without any network by
stubbing the shared helpers.
"""

import pytest

import server.llm as llm


def test_query_chat_delegates_to_shared_chat_helper(monkeypatch):
    monkeypatch.setattr(llm, "_selected_provider", "openai")
    monkeypatch.setattr(llm, "_selected_model", "gpt-5")
    monkeypatch.setattr(llm, "_selected_api_key", "sk-test")

    captured = {}

    def fake_chat_completions(url, api_key, model, messages, **kwargs):
        captured.update(url=url, api_key=api_key, model=model, messages=messages)
        return {"choices": [{"message": {"content": "the answer"}}]}

    monkeypatch.setattr(llm.llm_chat, "chat_completions", fake_chat_completions)

    content = llm._query_chat("hi")

    assert content == "the answer"
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["api_key"] == "sk-test"
    assert captured["model"] == "gpt-5"
    assert captured["messages"] == [{"role": "user", "content": "hi"}]


def test_query_with_web_search_delegates_and_parses(monkeypatch):
    monkeypatch.setattr(llm, "_selected_provider", "openai")
    monkeypatch.setattr(llm, "_selected_model", "gpt-5")
    monkeypatch.setattr(llm, "_selected_api_key", "sk-test")

    payload = {
        "output_text": '["PKO.WA"]',
        "output": [
            {
                "type": "web_search_call",
                "action": {
                    "sources": [
                        {"url": "https://gpw.pl/a", "title": "A", "hostname": "gpw.pl"},
                    ]
                },
            },
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": '["PKO.WA"]',
                        "annotations": [
                            {"type": "url_citation", "url": "https://gpw.pl/a",
                             "title": "A", "hostname": "gpw.pl"},
                        ],
                    }
                ],
            },
        ],
    }

    captured = {}

    def fake_responses_completions(url, api_key, model, input, **kwargs):
        captured.update(url=url, api_key=api_key, model=model, input=input)
        captured.update(kwargs)
        return payload

    monkeypatch.setattr(
        llm.llm_responses, "responses_completions", fake_responses_completions
    )

    content, cited, searched = llm._query_with_web_search("WIG20?")

    assert content == '["PKO.WA"]'
    assert [e["url"] for e in cited] == ["https://gpw.pl/a"]
    assert [e["url"] for e in searched] == ["https://gpw.pl/a"]
    assert captured["url"] == "https://api.openai.com/v1/responses"
    assert captured["api_key"] == "sk-test"
    assert captured["model"] == "gpt-5"
    assert captured["input"] == "WIG20?"
    assert captured["tools"] == [{"type": "web_search"}]
    assert captured["tool_choice"] == {"type": "web_search"}
    assert captured["include"] == ["web_search_call.action.sources"]


def test_query_with_web_search_rejects_non_openai(monkeypatch):
    monkeypatch.setattr(llm, "_selected_provider", "zai")

    def fail(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("must not call the API for a non-OpenAI endpoint")

    monkeypatch.setattr(llm.llm_responses, "responses_completions", fail)

    with pytest.raises(RuntimeError, match="only supported with the OpenAI endpoint"):
        llm._query_with_web_search("WIG20?")
