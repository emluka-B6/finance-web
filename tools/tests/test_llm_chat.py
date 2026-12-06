"""Tests for the payload readers in ``llm_research.llm_chat``.

``field_value`` and ``chat_message_dict`` read a chat payload back out of either
a plain dict (the ``requests`` paths) or a typed SDK model (the ``sdk`` paths).
They are shared by ``tools/glm.py`` and ``server/llm.py``, both of which flatten
Z.ai SDK messages (whose models cannot be dumped).
"""

from llm_research import llm_chat


def test_field_value_reads_dicts_and_objects():
    assert llm_chat.field_value({"a": 1}, "a") == 1
    assert llm_chat.field_value({"a": 1}, "missing", "fallback") == "fallback"

    class _Obj:
        a = 2

    assert llm_chat.field_value(_Obj(), "a") == 2
    assert llm_chat.field_value(_Obj(), "missing", "fallback") == "fallback"


def test_chat_message_dict_flattens_typed_tool_calls():
    class _Function:
        name = "web_search"
        arguments = '{"query": "fed"}'

    class _Call:
        id = "call_1"
        type = "function"
        function = _Function()

    class _Message:
        role = "assistant"
        content = None
        tool_calls = [_Call()]

    assert llm_chat.chat_message_dict(_Message()) == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "web_search", "arguments": '{"query": "fed"}'},
            }
        ],
    }


def test_chat_message_dict_passes_through_plain_dicts():
    message = {"role": "assistant", "content": "hi"}

    assert llm_chat.chat_message_dict(message) == {
        "role": "assistant",
        "content": "hi",
    }


def test_chat_message_dict_omits_empty_tool_calls():
    class _Message:
        role = "assistant"
        content = "hi"
        tool_calls = None

    assert llm_chat.chat_message_dict(_Message()) == {
        "role": "assistant",
        "content": "hi",
    }
