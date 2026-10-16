#!/usr/bin/env python3
"""Shared OpenAI-compatible chat helpers for the model wrappers.

``tools/deepseek.py``, ``tools/glm.py`` and ``tools/gpt.py`` all post to an
OpenAI-compatible ``/chat/completions`` endpoint -- DeepSeek's and Z.ai's own,
and OpenAI's for the ``--tool-call`` path. The request shape (Bearer auth, a
JSON body with optional ``tools``/``tool_choice``, the ``choices[0].message``
extraction and the ``"{name} returned {status}: {text}"`` error) is identical
across the three, so it lives here instead of being copied into each wrapper.

This module imports only ``tools.common`` (for the shared JSON POST helper), so
it stays low in the dependency graph and importable without an import cycle. It
also holds the two helpers that read a chat payload back out: ``field_value``
(tolerant of plain dicts and typed SDK models) and ``chat_message_dict``, which
flattens an SDK assistant message into the mapping the shared tool-call driver
reads -- used by ``tools/glm.py`` and ``server/llm.py`` for Z.ai, whose SDK
models cannot be dumped.
"""

from . import common

# Reasoning models can spend minutes before returning, so mirror the generous
# timeout used by ``server/llm.py``.
DEFAULT_TIMEOUT = 240


def chat_message(data: dict) -> dict:
    """Return the assistant ``message`` from an OpenAI-compatible chat payload."""
    return data["choices"][0]["message"]


def chat_content(data: dict) -> str:
    """Pull the assistant text out of an OpenAI-compatible chat response."""
    return data["choices"][0]["message"]["content"]


def field_value(obj, name, default=None):
    """Read ``name`` from a plain mapping or a typed (SDK) object alike.

    The ``requests`` paths carry plain dicts while the ``sdk`` paths carry typed
    models, so payload readers go through here instead of assuming one shape.
    """
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def chat_message_dict(message) -> dict:
    """Flatten an SDK chat message into the mapping the tool-call driver reads.

    ``tool_call.answer_with_tool_call`` expects a ``{"role", "content",
    "tool_calls"}`` mapping. The OpenAI SDK message dumps cleanly, but Z.ai's
    models are built with ``defer_build`` so ``model_dump()`` raises (see
    ``tools/glm_search.py``), hence the attribute-by-attribute rebuild here.
    ``tool_calls`` is omitted when empty so the message can be sent straight back
    to the SDK on the next turn.
    """
    tool_calls = []
    for call in field_value(message, "tool_calls") or []:
        function = field_value(call, "function") or {}
        tool_calls.append(
            {
                "id": field_value(call, "id"),
                "type": field_value(call, "type") or "function",
                "function": {
                    "name": field_value(function, "name"),
                    "arguments": field_value(function, "arguments"),
                },
            }
        )
    result = {
        "role": field_value(message, "role") or "assistant",
        "content": field_value(message, "content"),
    }
    if tool_calls:
        result["tool_calls"] = tool_calls
    return result


def chat_completions(
    url: str,
    api_key: str,
    model: str,
    messages: list,
    tools: list | None = None,
    tool_choice: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    name: str = "LLM",
    api_key_name: str = "LLM_API_KEY",
) -> dict:
    """POST one OpenAI-compatible chat turn and return the raw JSON response.

    ``name``/``api_key_name`` only shape the error messages ("DeepSeek returned
    ...", "DEEPSEEK_API_KEY is not set ..."), so each wrapper keeps its own
    wording. ``tools``/``tool_choice`` are added only when tools are passed,
    matching the wrappers' plain-chat calls.
    """
    if not api_key:
        raise RuntimeError(f"{api_key_name} is not set. Add it to .env first.")

    body = {"model": model, "messages": messages, "stream": False}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = tool_choice or "auto"

    return common.post_json(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        body=body,
        timeout=timeout,
        name=name,
    )


def chat_turn(
    url: str,
    api_key: str,
    model: str,
    messages: list,
    tools: list | None = None,
    tool_choice: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    name: str = "LLM",
    api_key_name: str = "LLM_API_KEY",
) -> dict:
    """POST one chat turn and return the assistant ``message`` dict.

    The ``chat`` callable shape the shared tool-call driver expects (see
    ``tools/web_search.py``): ``chat_turn(messages, tools=None, tool_choice=None)``
    once the URL/key/model (and error labels) are bound by the wrapper.
    """
    return chat_message(
        chat_completions(
            url,
            api_key,
            model,
            messages,
            tools=tools,
            tool_choice=tool_choice,
            timeout=timeout,
            name=name,
            api_key_name=api_key_name,
        )
    )
