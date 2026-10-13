#!/usr/bin/env python3
"""Shared OpenAI Responses API helper for the model integrations.

``tools/llm_chat.py`` centralises the OpenAI-compatible ``/chat/completions``
request shape; this module is its counterpart for the OpenAI **Responses API**
(``POST /v1/responses``). Two callers post to that endpoint with the same body
shape:

* ``tools/gpt.py`` -- the comparison CLI (``openai_response_requests``), for the
  native web-search tool and the externally grounded answers.
* ``server/llm.py`` -- the WIG20 lookup's web-search grounding
  (``_query_with_web_search``).

Both used to build the ``{"model", "input", ...}`` body and post it themselves
(``server/llm.py`` through its own ``requests`` call, ``tools/gpt.py`` through
``tools/common.post_json``). This module holds the single implementation so the
two cannot drift, exactly as ``tools/llm_chat.py`` does for chat completions;
each caller still owns its transport selection (URL, key, model, name).

The helper is generic: ``tools``/``tool_choice``/``include`` are added to the
body only when the caller passes them, so a plain Responses call is possible too.
The functions are pure (dict in, dict out) and import only ``tools.common``, so
either package can import this module without an import cycle.
"""

from . import common

# Reasoning models can spend minutes before returning, so mirror the generous
# timeout used by ``tools/llm_chat.py`` and ``server/llm.py``.
DEFAULT_TIMEOUT = 240


def responses_completions(
    url: str,
    api_key: str,
    model: str,
    input,
    tools: list | None = None,
    tool_choice=None,
    include: list | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    name: str = "LLM",
    api_key_name: str = "LLM_API_KEY",
) -> dict:
    """POST one OpenAI Responses API call and return the raw JSON response.

    ``input`` is a plain prompt string or a list of Responses ``input`` items.
    ``tools``/``tool_choice``/``include`` are added to the body only when given,
    so a caller that wants the native ``web_search`` tool passes them
    (``tools=[{"type": "web_search"}]``, ``tool_choice={"type": "web_search"}``,
    ``include=["web_search_call.action.sources"]``) while a plain call omits
    them. ``name``/``api_key_name`` only shape the error messages ("OpenAI
    returned ...", "OPENAI_API_KEY is not set ...").
    """
    if not api_key:
        raise RuntimeError(f"{api_key_name} is not set. Add it to .env first.")

    body: dict = {"model": model, "input": input}
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if include is not None:
        body["include"] = include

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
