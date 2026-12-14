import json
import time
from unittest.mock import Mock

import pytest

import server.wig20 as wig20
from llm_research import openai_responses

import server.llm as llm


@pytest.mark.parametrize("enabled, result, error, match", [
    (False, None, None, "requires web search"),
    (True, None, RuntimeError("search unavailable"), "search unavailable"),
    (True, ('["PKO.WA"]', [], []), None, "no sources"),
    (True, (" ", [], [{"url": "https://www.gpw.pl"}]), None, "empty response"),
    (True, ('["???"]', [], [{"url": "https://www.gpw.pl"}]), None, "no valid"),
])
def test_failed_refresh_keeps_cache_without_plain_chat(
    tmp_path, monkeypatch, enabled, result, error, match
):
    cache = tmp_path / "cache.json"
    previous = '{"tickers": ["PKN.WA"], "updated_at": 123}'
    cache.write_text(previous)
    monkeypatch.setattr(wig20, "WIG20_CACHE_FILE", str(cache))
    monkeypatch.setattr(wig20, "DIAGNOSTICS_LOG_FILE", str(tmp_path / "diagnostics.jsonl"))
    monkeypatch.setattr(wig20, "get_llm_api_key", lambda: "test-key")
    monkeypatch.setattr(wig20, "LLM_USE_WEB_SEARCH", enabled)
    search = Mock(return_value=result, side_effect=error)
    plain_chat = Mock(side_effect=AssertionError("unexpected plain chat"))
    monkeypatch.setattr(wig20, "_query_with_web_search", search)
    monkeypatch.setattr(wig20, "_query_chat", plain_chat, raising=False)
    monkeypatch.setattr(llm, "_query_chat", plain_chat)

    with pytest.raises((RuntimeError, ValueError), match=match):
        wig20.refresh_wig20_tickers()

    assert search.call_count == int(enabled)
    plain_chat.assert_not_called()
    assert cache.read_text() == previous
    assert wig20.get_wig20_tickers() == wig20.DEFAULT_WIG20_TICKERS


def test_parse_tickers_plain():
    assert wig20._parse_tickers('["PKO.WA", "PKN.WA"]') == ["PKO.WA", "PKN.WA"]


def test_parse_tickers_strips_code_fence():
    content = '```json\n["PKO.WA", "PKN.WA"]\n```'
    assert wig20._parse_tickers(content) == ["PKO.WA", "PKN.WA"]


def test_parse_tickers_extracts_array_from_prose():
    content = 'Here is the list: ["PKO.WA", "PKN.WA"] hope it helps.'
    assert wig20._parse_tickers(content) == ["PKO.WA", "PKN.WA"]


def test_parse_tickers_invalid_raises():
    with pytest.raises(ValueError):
        wig20._parse_tickers("no array here")


def test_parse_tickers_empty_raises_descriptive():
    with pytest.raises(ValueError, match="empty response"):
        wig20._parse_tickers("")


def test_parse_tickers_whitespace_raises_descriptive():
    with pytest.raises(ValueError, match="empty response"):
        wig20._parse_tickers("   \n  ")


def test_parse_tickers_prose_without_array_raises_descriptive():
    with pytest.raises(ValueError, match="no JSON array"):
        wig20._parse_tickers("here is some prose with no array")


def test_get_wig20_tickers_uses_only_reviewed_history(tmp_path, monkeypatch):
    monkeypatch.setattr(wig20, "WIG20_CACHE_FILE", str(tmp_path / "cache.json"))
    path = tmp_path / "diagnostics.log"
    monkeypatch.setattr(wig20, "DIAGNOSTICS_LOG_FILE", str(path))
    older = [f"A{i:02}.WA" for i in range(20)]
    newer = [f"B{i:02}.WA" for i in range(20)]
    records = [{"answer": json.dumps(older), "validated": True},
               {"answer": json.dumps(newer)}]
    with open(tmp_path / "cache.json", "w") as f:
        json.dump({"tickers": newer, "updated_at": time.time()}, f)
    path.write_text('\n\n'.join(map(json.dumps, records)))
    assert wig20.get_wig20_tickers() == older
    records[-1]["validated"] = True
    path.write_text('\n\n'.join(map(json.dumps, records)))
    assert wig20.get_wig20_tickers() == newer
    path.write_text(json.dumps(records[0]))
    assert wig20.get_wig20_tickers() == older
    path.write_text('')
    assert wig20.get_wig20_tickers() == wig20.DEFAULT_WIG20_TICKERS


def test_get_wig20_tickers_falls_back_to_default_when_no_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(wig20, "DIAGNOSTICS_LOG_FILE", str(tmp_path / "diagnostics.log"))
    assert wig20.get_wig20_tickers() == wig20.DEFAULT_WIG20_TICKERS


def test_cache_is_stale_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(wig20, "WIG20_CACHE_FILE", str(tmp_path / "cache.json"))
    assert wig20._cache_is_stale() is True


def test_cache_is_stale_when_updated_on_an_earlier_day(tmp_path, monkeypatch):
    monkeypatch.setattr(wig20, "WIG20_CACHE_FILE", str(tmp_path / "cache.json"))
    with open(tmp_path / "cache.json", "w") as f:
        json.dump({"tickers": ["AAA.WA"], "updated_at": time.time() - 2 * 24 * 3600}, f)
    assert wig20._cache_is_stale() is True


def test_cache_is_not_stale_when_updated_today(tmp_path, monkeypatch):
    monkeypatch.setattr(wig20, "WIG20_CACHE_FILE", str(tmp_path / "cache.json"))
    with open(tmp_path / "cache.json", "w") as f:
        json.dump({"tickers": ["AAA.WA"], "updated_at": time.time()}, f)
    assert wig20._cache_is_stale() is False


def test_normalize_tickers_fixes_orlen_alias():
    assert wig20._normalize_tickers(["ORLEN.WA", "PKO.WA"]) == ["PKN.WA", "PKO.WA"]


def test_normalize_tickers_adds_suffix_and_dedupes():
    assert wig20._normalize_tickers(["PKN", "PKN.WA", "  pko  "]) == ["PKN.WA", "PKO.WA"]


def test_normalize_tickers_drops_invalid():
    assert wig20._normalize_tickers(["ABCDEF", "ab"]) == []


def _responses_payload():
    """Minimal OpenAI Responses API payload exercising both URL sources."""
    return {
        "output_text": '["PKO.WA"]',
        "output": [
            {
                "type": "web_search_call",
                "action": {
                    "sources": [
                        {"url": "https://www.gpw.pl/a", "title": "GPW A",
                         "hostname": "www.gpw.pl"},
                        {"url": "https://www.gpw.pl/b", "title": "GPW B",
                         "hostname": "www.gpw.pl"},
                        {"url": "https://www.reddit.com/r/x", "title": "Reddit",
                         "hostname": "www.reddit.com"},
                        {"url": "https://stooq.pl", "title": "Stooq", "hostname": "stooq.pl"},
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


def test_extract_sources_splits_cited_and_searched():
    cited, searched = openai_responses.extract_sources(_responses_payload())
    assert [e["url"] for e in cited] == ["https://www.gpw.pl/a"]
    assert [e["url"] for e in searched] == [
        "https://www.gpw.pl/a",
        "https://www.gpw.pl/b",
        "https://www.reddit.com/r/x",
        "https://stooq.pl",
    ]


def test_source_entry_extracts_hostname_from_url_when_missing():
    entry = openai_responses.source_entry({"url": "https://www.Gpw.pl/path", "title": "t"})
    assert entry["hostname"] == "gpw.pl"
    assert entry["url"] == "https://www.Gpw.pl/path"


def test_dedupe_by_hostname_keeps_first_per_hostname():
    entries = [
        {"url": "https://a.com/1", "hostname": "a.com"},
        {"url": "https://a.com/2", "hostname": "a.com"},
        {"url": "https://b.com/1", "hostname": "b.com"},
    ]
    result = wig20._dedupe_by_hostname(entries)
    assert [e["url"] for e in result] == ["https://a.com/1", "https://b.com/1"]


def test_filter_noise_drops_denylisted_hostnames():
    entries = [
        {"url": "https://gpw.pl", "hostname": "gpw.pl"},
        {"url": "https://reddit.com/r/x", "hostname": "reddit.com"},
    ]
    result = wig20._filter_noise(entries, {"reddit.com"})
    assert [e["url"] for e in result] == ["https://gpw.pl"]


def test_diff_tickers_reports_added_and_removed():
    added, removed = wig20._diff_tickers(["A.WA", "B.WA", "C.WA"], ["B.WA", "C.WA", "D.WA"])
    assert added == ["D.WA"]
    assert removed == ["A.WA"]


def test_diff_tickers_no_change():
    added, removed = wig20._diff_tickers(["A.WA", "B.WA"], ["B.WA", "A.WA"])
    assert added == []
    assert removed == []


def test_diagnostics_to_dict_includes_requested_at():
    diag = wig20.Wig20Diagnostics(model="gpt-test")
    d = diag.to_dict()
    assert "requested_at" in d
    # ISO-8601 timestamp parses back to a datetime.
    from datetime import datetime
    parsed = datetime.fromisoformat(d["requested_at"])
    assert parsed <= datetime.now()
