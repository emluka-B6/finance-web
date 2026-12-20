from server import llm


def test_deepseek_plain_chat_uses_provider_bound_requests(monkeypatch):
    monkeypatch.setenv("LLM_CHAT_BACKEND", "default")
    monkeypatch.setattr(llm, "get_llm_provider", lambda: "deepseek")
    monkeypatch.setattr(llm, "get_llm_model", lambda: "deepseek-chat")
    monkeypatch.setattr(llm, "get_llm_api_key", lambda: "test-key")

    def completions(provider, api_key, model, messages, *, tools, tool_choice, timeout):
        assert provider is llm.llm_chat.ChatProvider.DEEPSEEK
        assert (api_key, model) == ("test-key", "deepseek-chat")
        assert messages == [{"role": "user", "content": "Verify evidence"}]
        assert tools is None and tool_choice is None
        return {"choices": [{"message": {"content": "{}"}}]}

    monkeypatch.setattr(llm.llm_chat, "chat_completions", completions)
    assert llm._query_chat("Verify evidence") == "{}"