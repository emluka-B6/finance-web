"""Tests for ``llm_research.web_search`` and the provider classes.

These cover the pure/formatting surface that the refactor moved around: the
provider registry, result normalisation (now delegated to each provider's
``to_sources``), the recency-window helpers and the grounded-message builder.
No network, no keys.
"""

import json

import pytest

from llm_research import parallel_search, web_search


TAVILY_PAYLOAD = {
    "answer": "A short answer.",
    "results": [
        {
            "title": "T",
            "url": "https://t.example",
            "published_date": "2024-01-02",
            "content": "body",
            "score": 0.91,
        }
    ],
}

PARALLEL_PAYLOAD = {
    "results": [
        {
            "title": "P",
            "url": "https://p.example",
            "publish_date": "2023-05-06",
            "excerpts": ["first part", "second\npart"],
        }
    ]
}

GLM_PAYLOAD = {
    "search_result": [
        {
            "title": "G",
            "link": "https://g.example",
            "publish_date": "2022-03-04",
            "content": "zai body",
            "media": "Z.ai",
        }
    ]
}


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def test_provider_registry():
    assert web_search.WEB_PROVIDERS == ("tavily", "parallel", "glm")
    assert web_search.DEFAULT_WEB_PROVIDER == "tavily"
    assert web_search.PROVIDER_DEFAULT_MAX_RESULTS == {
        "tavily": 5,
        "parallel": 10,
        "glm": 5,
    }
    for name in web_search.WEB_PROVIDERS:
        assert web_search.get_provider(name).name == name


def test_unknown_provider_raises():
    with pytest.raises(ValueError):
        web_search.get_provider("bogus")


# --------------------------------------------------------------------------- #
# Result normalisation (delegated to each provider's to_sources)
# --------------------------------------------------------------------------- #
def test_to_sources_tavily():
    assert web_search.bind_provider("tavily").to_sources(TAVILY_PAYLOAD) == [
        {"title": "T", "date": "2024-01-02", "url": "https://t.example", "text": "body"}
    ]


def test_to_sources_parallel_joins_excerpts():
    assert web_search.bind_provider("parallel").to_sources(PARALLEL_PAYLOAD) == [
        {
            "title": "P",
            "date": "2023-05-06",
            "url": "https://p.example",
            "text": "first part ... second part",
        }
    ]


def test_to_sources_glm_reads_link_key():
    assert web_search.bind_provider("glm").to_sources(GLM_PAYLOAD) == [
        {
            "title": "G",
            "date": "2022-03-04",
            "url": "https://g.example",
            "text": "zai body",
        }
    ]


def test_normalise_queries():
    assert web_search.normalise_queries("a, b , c") == ["a", "b", "c"]
    assert web_search.normalise_queries(["x", "y"]) == ["x", "y"]
    assert web_search.normalise_queries(None) == []


# --------------------------------------------------------------------------- #
# Recency helpers (moved to the providers, re-exported by web_search)
# --------------------------------------------------------------------------- #
def test_normalise_time_range():
    assert web_search.normalise_time_range("none") is None
    assert web_search.normalise_time_range(None) is None
    assert web_search.normalise_time_range("week") == "week"


def test_time_range_after_date():
    assert web_search.time_range_after_date("day") == parallel_search.news_after_date(1)
    assert web_search.time_range_after_date("none") is None
    assert web_search.time_range_after_date(None) is None


# --------------------------------------------------------------------------- #
# Grounded messages
# --------------------------------------------------------------------------- #
def test_build_grounded_messages_tavily_includes_summary():
    response = web_search.bind_provider("tavily").to_response(TAVILY_PAYLOAD)
    messages = web_search.bind_provider("tavily").build_grounded_messages_from_response(
        "Q?", response
    )
    assert "ONLY the web search results" in messages[0]["content"]
    assert "Question: Q?" in messages[1]["content"]
    assert "Tavily's own summary: A short answer." in messages[1]["content"]
    assert "https://t.example" in messages[1]["content"]


def test_build_grounded_messages_parallel_has_no_summary():
    response = web_search.bind_provider("parallel").to_response(PARALLEL_PAYLOAD)
    messages = web_search.bind_provider("parallel").build_grounded_messages_from_response(
        "Q?", response
    )
    assert "own summary" not in messages[1]["content"]
    assert "https://p.example" in messages[1]["content"]


# --------------------------------------------------------------------------- #
# Bound provider (provider + its options, bound once at the boundary)
# --------------------------------------------------------------------------- #
def test_bind_provider_wraps_registered_provider():
    bound = web_search.bind_provider("parallel", approach="sdk")
    assert bound.name == "parallel"
    assert bound.approach == "sdk"
    assert bound.provider is web_search.get_provider("parallel")


def test_bound_provider_exposes_immutable_normalized_options():
    bound = web_search.bind_provider(
        "parallel",
        max_results=3,
        queries="fed rate, fomc decision",
        time_range="week",
        live=True,
    )
    assert bound.options.max_results == 3
    assert bound.options.queries == ("fed rate", "fomc decision")
    assert bound.options.time_range == "week"
    assert bound.options.live is True


def test_bind_provider_unknown_name_raises():
    with pytest.raises(ValueError):
        web_search.bind_provider("bogus")


def test_bound_provider_search_applies_call_overrides(monkeypatch):
    bound = web_search.bind_provider("tavily", time_range="week", max_results=3)
    captured = {}

    def fake_search(prompt, **kwargs):
        captured["prompt"] = prompt
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(bound.provider, "search", fake_search)
    bound.search("Q?", time_range=None, max_results=7)
    assert captured["prompt"] == "Q?"
    assert captured["approach"] == "requests"
    options = captured["options"]
    assert options.time_range == "week"  # bound value kept when not overridden
    assert options.max_results == 7      # per-call override wins


def test_bound_provider_as_tool_result_forwards_tavily_answer():
    response = web_search.bind_provider("tavily").to_response(TAVILY_PAYLOAD)
    parsed = json.loads(
        web_search.bind_provider("tavily").as_tool_result_from_response(response)
    )
    assert parsed["answer"] == "A short answer."
    assert parsed["results"][0]["title"] == "T"


def test_bound_provider_as_tool_result_omits_answer_for_parallel():
    response = web_search.bind_provider("parallel").to_response(PARALLEL_PAYLOAD)
    parsed = json.loads(
        web_search.bind_provider("parallel").as_tool_result_from_response(response)
    )
    assert "answer" not in parsed


def test_bound_provider_builds_normalized_messages_from_response():
    response = web_search.bind_provider("tavily").to_response(TAVILY_PAYLOAD)
    messages = web_search.bind_provider("tavily").build_grounded_messages_from_response(
        "Q?", response
    )
    assert messages[0]["role"] == "system"
    assert "Tavily's own summary: A short answer." in messages[1]["content"]
    assert "https://t.example" in messages[1]["content"]
