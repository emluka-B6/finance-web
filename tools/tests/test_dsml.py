"""Tests for ``llm_research.dsml`` -- the DeepSeek DSML tool-call parser.

Pure string parsing: no network, no keys. The markup mirrors what DeepSeek's
thinking mode emits (fullwidth-bar DSML tags around ``invoke``/``parameter``).
"""

import json

from llm_research import dsml

BAR = "\uff5c"  # fullwidth vertical bar, the DSML token's character


def test_no_markup_passes_through():
    content = "Just a normal answer, no tool call here."
    calls, cleaned = dsml.dsml_tool_calls(content)
    assert calls == []
    assert cleaned == content


def test_empty_content():
    calls, cleaned = dsml.dsml_tool_calls("")
    assert calls == []
    assert cleaned == ""


def test_recovers_string_and_json_parameters():
    content = (
        f"<{BAR}DSML{BAR}invoke name=\"web_search\">"
        f"<{BAR}DSML{BAR}parameter name=\"query\" string=\"true\">fed rate"
        f"</{BAR}DSML{BAR}parameter>"
        f"<{BAR}DSML{BAR}parameter name=\"max_results\" string=\"false\">5"
        f"</{BAR}DSML{BAR}parameter>"
        f"</{BAR}DSML{BAR}invoke>"
    )
    calls, cleaned = dsml.dsml_tool_calls(content)

    assert len(calls) == 1
    call = calls[0]
    assert call["type"] == "function"
    assert call["function"]["name"] == "web_search"
    assert json.loads(call["function"]["arguments"]) == {
        "query": "fed rate",
        "max_results": 5,
    }
    # The markup is stripped from the cleaned content.
    assert cleaned == ""


def test_marker_bar_variants_are_canonicalised():
    # A run of ASCII/fullwidth bars around DSML collapses to the single token.
    loose = (
        "<||DSML||invoke name=\"web_search\">"
        "<||DSML||parameter name=\"query\" string=\"true\">x"
        "</||DSML||parameter>"
        "</||DSML||invoke>"
    )
    calls, _ = dsml.dsml_tool_calls(loose)
    assert len(calls) == 1
    assert json.loads(calls[0]["function"]["arguments"]) == {"query": "x"}


def test_dsml_is_stripped_from_surrounding_answer():
    content = (
        "Let me search.\n"
        f"<{BAR}DSML{BAR}invoke name=\"web_search\">"
        f"<{BAR}DSML{BAR}parameter name=\"query\" string=\"true\">q"
        f"</{BAR}DSML{BAR}parameter>"
        f"</{BAR}DSML{BAR}invoke>\n"
        "Done."
    )
    calls, cleaned = dsml.dsml_tool_calls(content)
    assert len(calls) == 1
    assert "DSML" not in cleaned
    assert cleaned == "Let me search.\n\nDone."


def _wrapped_dsml_call(query: str, marker: str) -> str:
    """Build the ``function_calls``-wrapped DSML text DeepSeek emits per call."""
    return (
        f"<{marker}function_calls>\n"
        f'<{marker}invoke name="web_search">\n'
        f'<{marker}parameter name="query" string="true">{query}</{marker}parameter>\n'
        f"</{marker}invoke>\n"
        f"</{marker}function_calls>"
    )


def test_recovers_query_from_function_calls_wrapper():
    calls, cleaned = dsml.dsml_tool_calls(
        _wrapped_dsml_call("Fed rate 2026", marker=dsml.DSML_TOKEN)
    )
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "web_search"
    assert calls[0]["function"]["arguments"] == '{"query": "Fed rate 2026"}'
    # The wrapper tags are stripped too, leaving nothing but whitespace.
    assert cleaned == ""


def test_accepts_doubled_fullwidth_marker():
    # The console renders the delimiter as a doubled bar; the parser must cope.
    doubled = "\uff5c\uff5cDSML\uff5c\uff5c"
    calls, _ = dsml.dsml_tool_calls(_wrapped_dsml_call("rates", marker=doubled))
    assert len(calls) == 1
    assert calls[0]["function"]["arguments"] == '{"query": "rates"}'

