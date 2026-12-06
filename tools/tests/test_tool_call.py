"""Tests for ``llm_research.tool_call`` -- the model-driven (``--tool-call``) path.

The driver takes a ``chat`` callable and a bound web-search provider
(``web_search.BoundProvider``); both are faked here so the tests stay offline
and deterministic.
"""

import json

import pytest

from llm_research import tool_call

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
class _FakeProvider:
    """Minimal stand-in for ``web_search.BoundProvider`` for the driver tests.

    Records the searches the driver asks for and returns a canned payload, so
    the driver can be exercised without a live provider or a network call.
    """

    name = "tavily"
    approach = "requests"

    def __init__(self, payload=None):
        self.payload = payload if payload is not None else {"results": []}
        self.run_calls = []

    def run_search_response(
        self, prompt, *, chat_label="chat", time_range=None, max_results=None
    ):
        self.run_calls.append(
            {
                "prompt": prompt,
                "time_range": time_range,
                "max_results": max_results,
            }
        )
        return None  # ignored: ``as_tool_result_from_response`` is faked below

    def as_tool_result_from_response(self, response):
        return json.dumps({"results": []})


def test_driver_runs_one_search_then_answers():
    provider = _FakeProvider(
        {"results": [{"title": "T", "url": "u", "published_date": "d", "content": "c"}]}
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

    answer = tool_call.answer_with_tool_call("q", chat, provider, max_searches=1)
    assert answer == "Grounded answer [1]."
    assert len(provider.run_calls) == 1
    assert provider.run_calls[0]["prompt"] == "fed"


def test_driver_recovers_dsml_tool_call():
    provider = _FakeProvider()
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

    answer = tool_call.answer_with_tool_call("q", chat, provider, max_searches=1)
    assert answer == "Final answer."
    assert [call["prompt"] for call in provider.run_calls] == ["fed"]


def test_driver_answers_without_search_when_model_declines():
    class _NoSearchProvider(_FakeProvider):
        def run_search(self, *args, **kwargs):  # pragma: no cover
            raise AssertionError("search should not run")

    def chat(messages, tools=None, tool_choice=None):
        return {"role": "assistant", "content": "No search needed."}

    answer = tool_call.answer_with_tool_call(
        "q", chat, _NoSearchProvider(), max_searches=1
    )
    assert answer == "No search needed."


def _dsml_call(query: str) -> str:
    """The DSML text DeepSeek emits for a single ``web_search`` call."""
    return (
        f"<{BAR}DSML{BAR}invoke name=\"web_search\">"
        f"<{BAR}DSML{BAR}parameter name=\"query\" string=\"true\">{query}"
        f"</{BAR}DSML{BAR}parameter>"
        f"</{BAR}DSML{BAR}invoke>"
    )


def test_driver_only_one_search_when_dsml_in_final_turn():
    """A DSML call in the grounded turn is stripped, never searched again."""
    provider = _FakeProvider()
    replies = [_dsml_call("first"), f"<{BAR}DSML{BAR} calls>\n"
               f"{_dsml_call('second')}\n</{BAR}DSML{BAR} calls>", '["PKO.WA"]']
    calls = {"n": 0}

    def chat(messages, tools=None, tool_choice=None):
        calls["n"] += 1
        if calls["n"] == 3:
            assert tools is None and tool_choice is None
            assert [m["role"] for m in messages] == ["system", "user"]
            assert json.loads(messages[-1]["content"]) == {
                "request": "Q?", "search_results": ['{"results": []}'],
            }
        return {"role": "assistant", "content": replies[calls["n"] - 1]}

    answer = tool_call.answer_with_tool_call("Q?", chat, provider, max_searches=1)
    assert len(provider.run_calls) == 1
    assert calls["n"] == 3
    assert answer == '["PKO.WA"]'


def test_driver_retries_blank_answer_after_two_searches():
    provider = _FakeProvider()
    replies = iter([
        _dsml_call("first"), _dsml_call("second"), None, '["PKO.WA"]',
    ])
    requests = []

    def chat(messages, tools=None, tool_choice=None):
        requests.append((list(messages), tools, tool_choice))
        return {"role": "assistant", "content": next(replies)}

    assert tool_call.answer_with_tool_call(
        "Return JSON", chat, provider, max_searches=2
    ) == '["PKO.WA"]'
    assert [call["prompt"] for call in provider.run_calls] == ["first", "second"]
    assert len(requests) == 4
    assert requests[2][1:] == requests[3][1:] == (None, None)
    messages = requests[3][0]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert json.loads(messages[-1]["content"]) == {
        "request": "Return JSON", "search_results": ['{"results": []}'] * 2,
    }


def test_driver_logs_dsml_recovery(capsys):
    """Recovering a tool-call-turn DSML call prints a console note."""
    replies = [_dsml_call("Fed rate 2026"), "The Fed held rates."]
    calls = {"n": 0}

    def chat(messages, tools=None, tool_choice=None):
        calls["n"] += 1
        return {"role": "assistant", "content": replies[calls["n"] - 1]}

    tool_call.answer_with_tool_call("Fed?", chat, _FakeProvider(), max_searches=1)
    out = capsys.readouterr().out
    assert "[web_search] DSML tool call in tool-call turn" in out
    assert "recovered and run" in out
    assert "web_search(Fed rate 2026)" in out


def test_driver_logs_stripped_final_dsml(capsys):
    """A DSML stray in the grounded turn is logged as stripped."""
    replies = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query": "q"}'},
                }
            ],
        },
        {"role": "assistant", "content": _dsml_call("stray")},
        {"role": "assistant", "content": "Grounded answer."},
    ]
    calls = {"n": 0}

    def chat(messages, tools=None, tool_choice=None):
        calls["n"] += 1
        return replies[calls["n"] - 1]

    tool_call.answer_with_tool_call("Q?", chat, _FakeProvider(), max_searches=1)
    out = capsys.readouterr().out
    assert "[web_search] DSML tool call in final answer" in out
    assert "stripped (no extra search)" in out
