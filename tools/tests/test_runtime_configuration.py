"""Regression tests for lazy tools configuration resolution.

The tools are importable as a library.  Credentials and model selections must
therefore be read when an API operation is executed, not frozen while a module
is imported.
"""

from tools import common, deepseek, glm, gpt
from llm_research import tavily_search


class _Response:
    ok = True

    def json(self):
        return {"output_text": "ok"}


def test_llm_builders_read_model_from_current_environment(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-test")
    monkeypatch.setenv("ZAI_MODEL", "zai-test")
    monkeypatch.setenv("OPENAI_MODEL", "openai-test")

    assert deepseek.build_llm().model == "deepseek-test"
    assert glm.build_llm("requests").model == "zai-test"
    assert gpt.build_llm("requests").model == "openai-test"


def test_openai_requests_read_current_key_and_model(monkeypatch):
    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return _Response()

    monkeypatch.setenv("OPENAI_API_KEY", "new-openai-key")
    monkeypatch.setenv("OPENAI_MODEL", "new-openai-model")
    monkeypatch.setattr(common.requests, "post", fake_post)

    gpt.openai_response_requests("hello")

    assert captured["headers"]["Authorization"] == "Bearer new-openai-key"
    assert captured["json"]["model"] == "new-openai-model"


def test_tavily_requests_read_current_key(monkeypatch):
    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return _Response()

    monkeypatch.setenv("TAVILY_API_KEY", "new-tavily-key")
    monkeypatch.setattr(common.requests, "post", fake_post)

    tavily_search.tavily_search_requests("hello")

    assert captured["headers"]["Authorization"] == "Bearer new-tavily-key"