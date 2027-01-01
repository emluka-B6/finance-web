"""Tests for the shared-helper delegation in ``server/llm.py``/``llm_web.py``.

The server no longer builds request bodies itself: a chat turn goes through the
selected provider's SDK where one exists (DeepSeek falls back to the shared
``llm_research.llm_chat`` helper), the native web search to ``llm_research.llm_responses`` +
``llm_research.openai_responses``, and the external web providers to the shared
tool-call driver. These tests pin that wiring without any network by stubbing
the shared helpers. The chat turns and the web-search query paths live in
``llm.py``, while the web-search settings (provider selection, search budget)
live in ``llm_web.py``, so each test patches the module that owns the state it
changes.
"""

from unittest.mock import Mock

import pytest

from llm_research import _tool_call as tool_call
from llm_research import langchain_adapters
from llm_research import llm_responses
from llm_research.models import LlmAnswer, SearchResponse, SearchResult


def test_external_search_uses_shared_trace_collector(monkeypatch):
    class Provider:
        def tool_call(self, prompt, bound, *, max_searches, on_search):
            on_search(bound.run_search(prompt, max_results=2))
            return "answer"

    monkeypatch.setattr(llm, "_llm_provider", Provider)
    monkeypatch.setattr(llm.web_search.BoundProvider, "_run_raw_search", lambda *a, **kw: {})
    monkeypatch.setattr(
        llm.web_search.BoundProvider, "to_response",
        lambda self, payload: SearchResponse((SearchResult("Example", "https://example.com", "body"),)),
    )
    trace = []
    content, _, _ = llm._query_with_external_web_search(
        "query", web_provider="tavily", max_searches=1, search_trace=trace,
    )
    assert content == "answer"
    assert trace == [{
        "provider": "tavily", "query": "query", "options": {"max_results": 2},
        "returned_urls": ["https://example.com"],
    }]

import server.llm as llm
import server.llm_web as llm_web


# --------------------------------------------------------------------------- #
# Chat turns (SDK where available, requests for DeepSeek)
# --------------------------------------------------------------------------- #
def test_query_chat_uses_requests_helper_for_provider_without_sdk(monkeypatch):
    monkeypatch.setenv("LLM_CHAT_BACKEND", "default")
    monkeypatch.setattr(llm, "_selected_provider", "deepseek")
    monkeypatch.setattr(llm, "_selected_model", "deepseek-chat")
    monkeypatch.setattr(llm, "_selected_api_key", "sk-test")

    captured = {}

    def fake_chat_turn(url, api_key, model, messages, **kwargs):
        captured.update(url=url, api_key=api_key, model=model, messages=messages)
        return {"role": "assistant", "content": "the answer"}

    monkeypatch.setattr(llm.llm_chat, "chat_turn", fake_chat_turn)

    content = llm._query_chat("hi")

    assert content == "the answer"
    assert captured["url"] is llm.llm_chat.ChatProvider.DEEPSEEK
    assert captured["api_key"] == "sk-test"
    assert captured["model"] == "deepseek-chat"
    assert captured["messages"] == [{"role": "user", "content": "hi"}]


def test_query_chat_uses_langchain_research_builder(monkeypatch):
    monkeypatch.setenv("LLM_CHAT_BACKEND", "langchain")
    monkeypatch.setattr(llm, "_selected_provider", "zai")
    monkeypatch.setattr(llm, "_selected_model", "glm-5")
    monkeypatch.setattr(llm, "_selected_api_key", "sk-test")
    builder = Mock()
    builder.return_value.research.return_value.answer = LlmAnswer(text="LangChain answer")
    monkeypatch.setattr(langchain_adapters, "build_langchain_research", builder)

    assert llm._query_chat("hi") == "LangChain answer"
    builder.assert_called_once_with("zai", "glm-5", "sk-test", llm.get_llm_base_url())
    builder.return_value.research.assert_called_once_with("hi")


def test_chat_turn_forwards_settings_and_tools_to_adapter(monkeypatch):
    monkeypatch.setenv("LLM_CHAT_BACKEND", "default")
    monkeypatch.setattr(llm, "_selected_provider", "zai")
    monkeypatch.setattr(llm, "_selected_model", "glm-5")
    monkeypatch.setattr(llm, "_selected_api_key", "sk-test")
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function", "function": {"name": "search"}}]

    def build_chat(provider, model, api_key, base_url):
        assert (provider, model, api_key, base_url) == (
            "zai", "glm-5", "sk-test", llm.get_llm_base_url()
        )

        def chat(received, *, tools, tool_choice):
            assert received == messages
            assert tools == [{"type": "function", "function": {"name": "search"}}]
            assert tool_choice == "auto"
            return {"role": "assistant", "content": "sdk"}

        return chat

    monkeypatch.setattr(llm.chat_adapters, "build_chat", build_chat)
    assert llm._chat_turn(messages, tools=tools, tool_choice="auto") == {
        "role": "assistant", "content": "sdk"
    }


# --------------------------------------------------------------------------- #
# Native web search (OpenAI Responses API), unchanged
# --------------------------------------------------------------------------- #
def test_query_with_web_search_delegates_and_parses(monkeypatch):
    monkeypatch.setattr(llm, "_selected_provider", "openai")
    monkeypatch.setattr(llm, "_selected_model", "gpt-5")
    monkeypatch.setattr(llm, "_selected_api_key", "sk-test")
    monkeypatch.setattr(llm_web, "_selected_web_provider", None)

    payload = {
        "output_text": '["PKO.WA"]',
        "output": [
            {
                "type": "web_search_call",
                "action": {
                    "query": "WIG20 market",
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

    def fake_responses_completions(api_key, model, input, **kwargs):
        captured.update(api_key=api_key, model=model, input=input)
        captured.update(kwargs)
        return payload

    monkeypatch.setattr(
        llm_responses, "responses_completions", fake_responses_completions
    )

    trace = []
    content, cited, searched = llm._query_with_web_search("WIG20?", search_trace=trace)

    assert content == '["PKO.WA"]'
    assert [e["url"] for e in cited] == ["https://gpw.pl/a"]
    assert [e["url"] for e in searched] == ["https://gpw.pl/a"]
    assert trace == [{"provider": "openai", "query": "WIG20 market"}]
    assert captured["api_key"] == "sk-test"
    assert captured["model"] == "gpt-5"
    assert captured["input"] == "WIG20?"
    assert captured["tools"] == [{"type": "web_search"}]
    assert captured["tool_choice"] == {"type": "web_search"}
    assert captured["include"] == ["web_search_call.action.sources"]


def test_query_with_web_search_rejects_deepseek_native(monkeypatch):
    monkeypatch.setattr(llm, "_selected_provider", "deepseek")
    monkeypatch.setattr(llm, "_selected_model", "deepseek-chat")
    monkeypatch.setattr(llm, "_selected_api_key", "sk-test")
    monkeypatch.setattr(llm_web, "_selected_web_provider", "native")

    def fail(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("must not call the API for a non-OpenAI endpoint")

    monkeypatch.setattr(llm_responses, "responses_completions", fail)

    with pytest.raises(RuntimeError, match="not supported by 'deepseek'"):
        llm._query_with_web_search("WIG20?")


def test_query_with_web_search_uses_zai_native_tool(monkeypatch):
    monkeypatch.setattr(llm, "_selected_provider", "zai")
    monkeypatch.setattr(llm, "_selected_model", "glm-5")
    monkeypatch.setattr(llm, "get_llm_api_key", lambda: "server-test-key")
    monkeypatch.setattr(llm_web, "_selected_web_provider", "native")

    def fake_chat(url, key, model, messages, **kwargs):
        assert url is llm.llm_chat.ChatProvider.ZAI
        assert key == "server-test-key"
        assert model == "glm-5"
        assert messages == [{"role": "user", "content": "WIG20?"}]
        assert kwargs["tools"] == [{"type": "web_search", "web_search": {
            "search_engine": "search_pro_jina", "search_query": "WIG20?",
            "enable": True, "search_result": True,
        }}]
        return {
            "choices": [{"message": {"content": '["PKO.WA"]'}}],
            "web_search": [{"link": "https://www.gpw.pl/list", "title": "GPW"}],
        }

    monkeypatch.setattr(llm.llm_chat, "chat_completions", fake_chat)

    assert llm._query_with_web_search("WIG20?") == (
        '["PKO.WA"]', [],
        [{"url": "https://www.gpw.pl/list", "title": "GPW", "hostname": "gpw.pl"}],
    )


# --------------------------------------------------------------------------- #
# External web search (model-driven tool call through the provider SDK)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("url", ["https://www.gpw.pl/a", ""])
def test_query_with_web_search_uses_external_provider_when_selected(monkeypatch, url):
    monkeypatch.setattr(llm, "_selected_provider", "zai")
    monkeypatch.setattr(llm, "_selected_model", "glm-5")
    monkeypatch.setattr(llm_web, "_selected_web_provider", "tavily")
    monkeypatch.setattr(llm_web, "_selected_max_searches", None)

    seen = {}
    chat_calls = []

    def fake_chat_turn(messages, tools=None, tool_choice=None):
        chat_calls.append((messages, tools, tool_choice))
        return {"role": "assistant", "content": "ok"}

    def fake_answer(prompt, chat, provider, max_searches=1, *, on_search, on_final_turn=None):
        seen.update(
            prompt=prompt, chat=chat, provider=provider, max_searches=max_searches
        )
        # The runner passes its adapter's ``chat`` method, which must forward to
        # this module's chat turn (auth/URL/model stay in the server).
        seen["chat_result"] = chat([{"role": "user", "content": "echo"}])
        on_search(SearchResponse(results=(SearchResult(title="GPW", url=url, text="body"),)))
        return '["PKO.WA"]'

    monkeypatch.setattr(llm, "_chat_turn", fake_chat_turn)
    monkeypatch.setenv("LLM_CHAT_BACKEND", "langchain")
    monkeypatch.setattr(tool_call, "answer_with_tool_call", fake_answer)

    content, cited, searched = llm._query_with_web_search("WIG20?")

    assert content == '["PKO.WA"]'
    # An external provider exposes the pages it read but no citations.
    assert cited == []
    assert searched == ([{"url": url, "title": "GPW", "hostname": "gpw.pl"}] if url else [])
    assert seen["prompt"] == "WIG20?"
    assert seen["chat_result"] == {"role": "assistant", "content": "ok"}
    assert chat_calls == [([{"role": "user", "content": "echo"}], None, None)]
    assert seen["provider"].name == "tavily"
    assert seen["provider"].approach == "sdk"
    # The default budget is one search.
    assert seen["max_searches"] == 1


def test_query_with_external_web_search_forwards_configured_budget(monkeypatch):
    monkeypatch.setattr(llm_web, "_selected_web_provider", "parallel")
    monkeypatch.setattr(llm_web, "_selected_max_searches", 4)

    seen = {}

    def fake_answer(prompt, chat, provider, max_searches=1, *, on_search, on_final_turn=None):
        seen["max_searches"] = max_searches
        return "ok"

    monkeypatch.setattr(tool_call, "answer_with_tool_call", fake_answer)

    llm._query_with_external_web_search("Q?")

    assert seen["max_searches"] == 4


def test_validate_web_provider_requires_native_support():
    with pytest.raises(ValueError, match="cannot be used with the 'deepseek-v4-pro'"):
        llm_web.validate_web_provider("deepseek", "native", model="deepseek-v4-pro")
    llm_web.validate_web_provider("deepseek", "native", model="deepseek-flash")
    llm_web.validate_web_provider("openai", "native")
    llm_web.validate_web_provider("zai", "native")
    llm_web.validate_web_provider("deepseek", "tavily")
    llm_web.validate_web_provider("zai", "glm")


def test_validate_web_provider_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown web search provider"):
        llm_web.validate_web_provider("openai", "bogus")
