"""Tests for the shared tool-call driver in ``tools/web_search.py``.

DeepSeek's thinking-mode models (``deepseek-v4-pro``) occasionally return a tool
call as DSML text in ``content`` instead of filling the structured ``tool_calls``
field. These tests pin ``dsml_tool_calls`` and ``answer_with_tool_call`` to that
behaviour: the call is recovered, the search still runs exactly once, and the raw
markup is never returned as the answer.

No network is touched: ``run_provider_search`` is stubbed and ``chat`` is a fake
callable, mirroring how the wrappers inject their own ``chat``.
"""

from tools import web_search

# The DSML delimiter the model emits around every tag; built from the module's
# own constant so the tests track the parser's token.
D = web_search.DSML_TOKEN


def _dsml_call(query: str, marker: str = D) -> str:
    """Build the DSML text DeepSeek emits for a single ``web_search`` call."""
    return (
        f"<{marker}function_calls>\n"
        f'<{marker}invoke name="web_search">\n'
        f'<{marker}parameter name="query" string="true">{query}</{marker}parameter>\n'
        f"</{marker}invoke>\n"
        f"</{marker}function_calls>"
    )


def _fake_payload() -> dict:
    """A minimal Tavily-shaped payload for ``run_provider_search`` to return."""
    return {
        "results": [
            {"title": "Fed", "url": "https://example.com", "content": "hold"}
        ],
        "answer": "The Fed held rates.",
    }


def test_dsml_tool_calls_recovers_query():
    calls, cleaned = web_search.dsml_tool_calls(_dsml_call("Fed rate 2026"))

    assert len(calls) == 1
    assert calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "web_search"
    assert calls[0]["function"]["arguments"] == '{"query": "Fed rate 2026"}'
    # The markup is stripped from what is handed back to the model.
    assert cleaned == ""


def test_dsml_tool_calls_accepts_double_pipe_marker():
    # The console renders the delimiter as a doubled bar; the parser must cope.
    doubled = "\uff5c\uff5cDSML\uff5c\uff5c"
    calls, _ = web_search.dsml_tool_calls(_dsml_call("rates", marker=doubled))

    assert len(calls) == 1
    assert calls[0]["function"]["arguments"] == '{"query": "rates"}'


def test_dsml_tool_calls_ignores_plain_text():
    calls, cleaned = web_search.dsml_tool_calls("Just a normal answer.")

    assert calls == []
    assert cleaned == "Just a normal answer."


def test_answer_with_tool_call_recovers_dsml_first_turn(monkeypatch):
    """A DSML call in the first turn still triggers the search."""
    seen = {}

    def fake_search(prompt, **kwargs):
        seen["query"] = prompt
        return _fake_payload()

    monkeypatch.setattr(web_search, "run_provider_search", fake_search)

    replies = [_dsml_call("Fed rate 2026"), "The Fed held rates."]
    calls = {"n": 0}

    def fake_chat(messages, tools=None, tool_choice=None):
        calls["n"] += 1
        return {"role": "assistant", "content": replies[calls["n"] - 1]}

    answer = web_search.answer_with_tool_call("Fed?", fake_chat)

    assert seen["query"] == "Fed rate 2026"
    assert answer == "The Fed held rates."
    # First turn (with tools) + one grounded turn (without tools).
    assert calls["n"] == 2


def test_answer_with_tool_call_normal_structured_path(monkeypatch):
    """The structured ``tool_calls`` path is unchanged."""
    seen = {}

    def fake_search(prompt, **kwargs):
        seen["query"] = prompt
        return _fake_payload()

    monkeypatch.setattr(web_search, "run_provider_search", fake_search)

    replies = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": '{"query": "Euro 2024"}',
                    },
                }
            ],
        },
        {"role": "assistant", "content": "Spain won."},
    ]
    calls = {"n": 0}

    def fake_chat(messages, tools=None, tool_choice=None):
        calls["n"] += 1
        return replies[calls["n"] - 1]

    answer = web_search.answer_with_tool_call("Who won?", fake_chat)

    assert seen["query"] == "Euro 2024"
    assert answer == "Spain won."
    assert calls["n"] == 2


def test_answer_with_tool_call_only_one_search(monkeypatch):
    """A DSML call in the grounded turn is stripped, never searched again."""
    searches = {"n": 0}

    def fake_search(prompt, **kwargs):
        searches["n"] += 1
        return _fake_payload()

    monkeypatch.setattr(web_search, "run_provider_search", fake_search)

    replies = [
        _dsml_call("first"),   # first turn: recovered and run (the one search)
        _dsml_call("second"),  # grounded turn: stripped, not searched again
    ]
    calls = {"n": 0}

    def fake_chat(messages, tools=None, tool_choice=None):
        calls["n"] += 1
        return {"role": "assistant", "content": replies[calls["n"] - 1]}

    answer = web_search.answer_with_tool_call("Q?", fake_chat)

    # Exactly one search, and the stray markup is not returned as the answer.
    assert searches["n"] == 1
    assert calls["n"] == 2
    assert answer == ""


def test_answer_with_tool_call_logs_dsml_first_turn(monkeypatch, capsys):
    """Recovering a first-turn DSML call prints a console note."""
    monkeypatch.setattr(
        web_search, "run_provider_search", lambda prompt, **kwargs: _fake_payload()
    )

    replies = [_dsml_call("Fed rate 2026"), "The Fed held rates."]
    calls = {"n": 0}

    def fake_chat(messages, tools=None, tool_choice=None):
        calls["n"] += 1
        return {"role": "assistant", "content": replies[calls["n"] - 1]}

    web_search.answer_with_tool_call("Fed?", fake_chat)
    out = capsys.readouterr().out

    assert "[web_search] DSML tool call in first turn" in out
    assert "recovered and run" in out
    assert "web_search(Fed rate 2026)" in out


def test_answer_with_tool_call_logs_stripped_final_dsml(monkeypatch, capsys):
    """A DSML stray in the grounded turn is logged as stripped."""
    monkeypatch.setattr(
        web_search, "run_provider_search", lambda prompt, **kwargs: _fake_payload()
    )

    replies = [
        {"role": "assistant", "content": "", "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "web_search", "arguments": '{"query": "q"}'},
            }
        ]},
        {"role": "assistant", "content": _dsml_call("stray")},
    ]
    calls = {"n": 0}

    def fake_chat(messages, tools=None, tool_choice=None):
        calls["n"] += 1
        return replies[calls["n"] - 1]

    web_search.answer_with_tool_call("Q?", fake_chat)
    out = capsys.readouterr().out

    assert "[web_search] DSML tool call in final answer" in out
    assert "stripped (no extra search)" in out
