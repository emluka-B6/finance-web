"""Tests for ``tools/tool_call.py`` -- the model-driven (``--tool-call``) path.

The driver takes a ``chat`` callable and calls
``web_search.run_provider_search`` for the actual search; both are faked here so
the tests stay offline and deterministic.
"""

import json

import pytest

from tools import tool_call

BAR = "\uff5c"


# --------------------------------------------------------------------------- #
# Argument / result helpers
# --------------------------------------------------------------------------- #
def test_tool_call_arguments_parses_json():
    call = {"function": {"name": "web_search", "arguments": '{"query": "fed"}'}}
    assert tool_call.tool_call_arguments(call) == {"query": "fed"}


def test_tool_call_arguments_malformed_falls_back_to_empty():
    call = {"function": {"arguments": "not json"}}
    assert tool_call.tool_call_arguments(call) == {}


def test_tool_call_query_uses_fallback():
    assert tool_call.tool_call_query({"function": {}}, "fallback") == "fallback"
    call = {"function": {"arguments": '{"query": "q"}'}}
    assert tool_call.tool_call_query(call, "fallback") == "q"


def test_tool_search_result_forwards_tavily_answer():
    payload = {
        "results": [
            {"title": "T", "url": "u", "published_date": "d", "content": "c"}
        ],
        "answer": "the answer",
    }
    parsed = json.loads(tool_call.tool_search_result(payload, "tavily"))
    assert parsed["answer"] == "the answer"
    assert parsed["results"][0]["title"] == "T"


def test_tool_search_result_omits_answer_for_parallel():
    payload = {
        "results": [
            {"title": "P", "url": "u", "publish_date": "d", "excerpts": ["e"]}
        ]
    }
    parsed = json.loads(tool_call.tool_search_result(payload, "parallel"))
    assert "answer" not in parsed


# --------------------------------------------------------------------------- #
# Guard
# --------------------------------------------------------------------------- #
def test_require_external_provider_rejects_blocked():
    with pytest.raises(SystemExit):
        tool_call.require_external_provider("native", ("native",), "nope")
    # A non-blocked provider is allowed (no exception).
    tool_call.require_external_provider("tavily", ("native",), "nope")


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def _fake_search(payload, calls):
    def run(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return payload

    return run


def test_driver_runs_one_search_then_answers(monkeypatch):
    calls = []
    monkeypatch.setattr(
        tool_call.web_search,
        "run_provider_search",
        _fake_search(
            {"results": [{"title": "T", "url": "u", "published_date": "d", "content": "c"}]},
            calls,
        ),
    )
    scripted = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query": "fed"}'},
                }
            ],
        },
        {"role": "assistant", "content": "Grounded answer [1]."},
    ]

    def chat(messages, tools=None, tool_choice=None):
        return scripted.pop(0)

    answer = tool_call.answer_with_tool_call("q", chat, max_searches=1)
    assert answer == "Grounded answer [1]."
    assert len(calls) == 1
    assert calls[0][0] == "fed"


def test_driver_recovers_dsml_tool_call(monkeypatch):
    calls = []
    monkeypatch.setattr(
        tool_call.web_search, "run_provider_search", _fake_search({"results": []}, calls)
    )
    dsml_text = (
        f"<{BAR}DSML{BAR}invoke name=\"web_search\">"
        f"<{BAR}DSML{BAR}parameter name=\"query\" string=\"true\">fed"
        f"</{BAR}DSML{BAR}parameter>"
        f"</{BAR}DSML{BAR}invoke>"
    )
    scripted = [
        {"role": "assistant", "content": dsml_text},
        {"role": "assistant", "content": "Final answer."},
    ]

    def chat(messages, tools=None, tool_choice=None):
        return scripted.pop(0)

    answer = tool_call.answer_with_tool_call("q", chat, max_searches=1)
    assert answer == "Final answer."
    assert [call[0] for call in calls] == ["fed"]


def test_driver_answers_without_search_when_model_declines(monkeypatch):
    def fail(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("search should not run")

    monkeypatch.setattr(tool_call.web_search, "run_provider_search", fail)

    def chat(messages, tools=None, tool_choice=None):
        return {"role": "assistant", "content": "No search needed."}

    answer = tool_call.answer_with_tool_call("q", chat, max_searches=1)
    assert answer == "No search needed."
