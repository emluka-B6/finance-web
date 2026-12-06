"""Tests for ``llm_research.openai_responses`` -- the shared Responses API parsing.

This module is the single home for the payload parsing that ``server/llm.py``
and ``tools/gpt.py`` both use, so these tests pin the behaviour both rely on.
Pure dict-in/dict-out: no network, no keys.
"""

from llm_research import openai_responses


def _payload() -> dict:
    """Minimal Responses API payload exercising both URL sources."""
    return {
        "output_text": "The answer",
        "output": [
            {
                "type": "web_search_call",
                "action": {
                    "sources": [
                        {"url": "https://www.gpw.pl/a", "title": "GPW A",
                         "hostname": "www.gpw.pl"},
                        {"url": "https://stooq.pl", "title": "Stooq",
                         "hostname": "stooq.pl"},
                    ]
                },
            },
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": "The answer",
                        "annotations": [
                            {"type": "url_citation", "url": "https://www.gpw.pl/a",
                             "title": "GPW A", "hostname": "www.gpw.pl"},
                        ],
                    }
                ],
            },
        ],
    }


def test_source_entry_derives_hostname_from_url_when_missing():
    entry = openai_responses.source_entry(
        {"url": "https://www.Gpw.pl/path", "title": "t"}
    )
    assert entry["hostname"] == "gpw.pl"
    assert entry["url"] == "https://www.Gpw.pl/path"


def test_source_entry_prefers_payload_hostname():
    entry = openai_responses.source_entry(
        {"url": "https://x", "title": "T", "hostname": "WWW.Example.com"}
    )
    assert entry == {"url": "https://x", "title": "T", "hostname": "example.com"}


def test_extract_sources_splits_cited_and_searched():
    cited, searched = openai_responses.extract_sources(_payload())
    assert [e["url"] for e in cited] == ["https://www.gpw.pl/a"]
    assert [e["url"] for e in searched] == [
        "https://www.gpw.pl/a",
        "https://stooq.pl",
    ]


def test_extract_sources_skips_non_dict_items():
    data = {"output": [None, "junk", {"type": "web_search_call", "action": {}}]}
    assert openai_responses.extract_sources(data) == ([], [])


def test_extract_sources_handles_missing_output():
    assert openai_responses.extract_sources({}) == ([], [])


def test_extract_response_text_prefers_output_text():
    assert openai_responses.extract_response_text(_payload()) == "The answer"


def test_extract_response_text_falls_back_to_blocks():
    data = {
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "a"}]},
            {"type": "message", "content": [{"type": "text", "text": "b"}]},
        ]
    }
    assert openai_responses.extract_response_text(data) == "ab"


def test_extract_response_text_ignores_empty_output_text():
    # An empty ``output_text`` falls through to the output blocks instead of
    # returning "" (the more robust behaviour the two callers now share).
    data = {
        "output_text": "",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "x"}]}
        ],
    }
    assert openai_responses.extract_response_text(data) == "x"
