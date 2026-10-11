"""Tests for normalized search output and shared LLM/search orchestration."""

import json

from tools import grounded_runner, llm_providers, web_search


class _SearchProvider:
    name = "fake"
    approach = "requests"

    def __init__(self):
        self.searches = []

    def run_search_response(self, prompt):
        self.searches.append(prompt)
        return web_search.SearchResponse(
            results=(
                web_search.SearchResult(
                    title="Federal Reserve",
                    url="https://example.test/fed",
                    text="The rate is 5 percent.",
                    date="2026-01-01",
                ),
            )
        )

    def build_grounded_messages_from_response(self, prompt, response):
        return [
            {"role": "system", "content": "Use only sources."},
            {"role": "user", "content": f"{prompt}: {response.results[0].text}"},
        ]

    def run_search(self, prompt, *, chat_label="chat", time_range=None, max_results=None):
        self.searches.append(prompt)
        return {"results": []}

    def as_tool_result(self, payload):
        return json.dumps({"results": []})


def test_bound_provider_normalizes_payload_into_response():
    response = web_search.bind_provider("tavily").to_response(
        {
            "answer": "Summary",
            "results": [
                {
                    "title": "Title",
                    "url": "https://example.test",
                    "content": "Text",
                    "published_date": "2026-01-01",
                }
            ],
        }
    )
    assert response.answer == "Summary"
    assert response.results[0].title == "Title"
    assert response.results[0].date == "2026-01-01"


def test_search_first_uses_shared_runner_and_normalized_messages():
    observed = {}

    def answer_messages(messages):
        observed["messages"] = messages
        return "Grounded answer [1]."

    llm = llm_providers.LlmProvider(
        name="Test LLM",
        model="test-model",
        answer_messages=answer_messages,
        chat_turn=lambda *_args, **_kwargs: {},
    )
    search = _SearchProvider()

    answer = grounded_runner.GroundedAnswerRunner(llm, search).search_first("Rate?")

    assert answer.text == "Grounded answer [1]."
    assert search.searches == ["Rate?"]
    assert observed["messages"][1]["content"] == "Rate?: The rate is 5 percent."


def test_tool_call_uses_llm_adapter_chat_callable():
    search = _SearchProvider()
    replies = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query": "fed"}'},
                }
            ],
        },
        {"role": "assistant", "content": "Grounded answer."},
    ]

    llm = llm_providers.LlmProvider(
        name="Test LLM",
        model="test-model",
        answer_messages=lambda _messages: "unused",
        chat_turn=lambda *_args, **_kwargs: replies.pop(0),
    )

    answer = grounded_runner.GroundedAnswerRunner(llm, search).tool_call("Rate?")

    assert answer.text == "Grounded answer."
    assert search.searches == ["fed"]