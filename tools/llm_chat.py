#!/usr/bin/env python3
"""Shared OpenAI-compatible chat helpers for the model wrappers.

``tools/deepseek.py``, ``tools/glm.py`` and ``tools/gpt.py`` all post to an
OpenAI-compatible ``/chat/completions`` endpoint -- DeepSeek's and Z.ai's own,
and OpenAI's for the ``--tool-call`` path. The request shape (Bearer auth, a
JSON body with optional ``tools``/``tool_choice``, the ``choices[0].message``
extraction and the ``"{name} returned {status}: {text}"`` error) is identical
across the three, so it lives here instead of being copied into each wrapper.

This module imports nothing from the rest of ``tools``, so any provider or
wrapper can import it without an import cycle.
"""

import requests

# Reasoning models can spend minutes before returning, so mirror the generous
# timeout used by ``server/llm.py``.
DEFAULT_TIMEOUT = 240


def chat_message(data: dict) -> dict:
    """Return the assistant ``message`` from an OpenAI-compatible chat payload."""
    return data["choices"][0]["message"]


def chat_content(data: dict) -> str:
    """Pull the assistant text out of an OpenAI-compatible chat response."""
    return data["choices"][0]["message"]["content"]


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

    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=body,
        timeout=timeout,
    )
    if not response.ok:
        raise RuntimeError(f"{name} returned {response.status_code}: {response.text}")
    return response.json()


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
