#!/usr/bin/env python3
"""Test a web-search-grounded prompt against OpenAI (GPT).

This file is named ``gpt.py`` after the model family rather than ``openai.py``:
a script at ``tools/openai.py`` would shadow the installed ``openai`` SDK
package in ``site-packages`` once ``tools/`` lands on ``sys.path`` (the default
when running ``python tools/gpt.py``), breaking ``from openai import OpenAI`` --
the same conflict ``tools/glm.py``, ``llm_research.tavily_search`` and
``llm_research.parallel_search`` avoid.

OpenAI has native **web search** as a built-in tool. Unlike Z.ai, there is no
standalone search endpoint that returns raw results: the only search surface is
the ``web_search`` tool attached to a model call. Grounding the answer works
three ways, selected with ``--web-provider``:

* ``native`` (default) -- OpenAI's own web search: the ``web_search`` tool is
  attached to the Responses API call (``POST /v1/responses``) with::

      "tools": [{"type": "web_search"}]

  The model searches and answers in one shot. The current tool name is
  ``web_search``; the older ``web_search_preview`` is still accepted for legacy
  integrations but ignores the newer controls (``filters``,
  ``search_context_size``). ``tool_choice`` defaults to ``auto`` and lets the
  model decide whether to search, so this script pins it to the search tool to
  guarantee grounding. ``include`` asks the response to carry every source the
  tool retrieved (``web_search_call.action.sources``), while the URLs actually
  cited in the answer come back as ``url_citation`` annotations -- the same two
  lists ``server/llm.py`` extracts.
* ``none`` -- no search at all: a plain Chat Completions call, the ungrounded
  baseline the other two modes are measured against.
* ``tavily`` / ``parallel`` / ``glm`` -- an external web provider
  (``llm_research.tavily_search`` / ``llm_research.parallel_search`` /
  ``llm_research.glm_search``) is searched first and its results are passed to the
  Responses API as context, exactly as ``tools/deepseek.py`` and
  ``tools/glm.py`` do. This lets the same question be compared across providers
  on identical evidence; the shared web provider plumbing lives in
  ``llm_research.web_search``.

A further mode, ``--tool-call``, lets the model drive the search itself the way
``tools/deepseek.py`` does. Because the Responses API's function calling differs
from the shared driver's shape, this mode uses the Chat Completions endpoint
(``POST /v1/chat/completions``) with the external web provider exposed as a
``web_search`` *function* tool: the prompt goes straight to the model, the model
chooses the query, and -- for a fair comparison with the search-first mode --
exactly one search runs. It needs an external ``--web-provider``; ``native``
uses OpenAI's own tool and ``none`` performs no search.

Chat Completions can also search, but only through dedicated search models
(e.g. ``gpt-5-search-api``, ``gpt-4o-search-preview``) rather than the plain
``tools`` array; the Responses API is the recommended path and is what this
script uses for both the native tool and the grounded answers.

Two approaches are demonstrated, differing in the implementation (``requests``
vs the official ``openai`` SDK). Each one covers every grounding mode above and,
when an external web provider is selected, that provider's own implementation:

1. ``requests-chat`` -- OpenAI Responses API via raw HTTP (native, none, or
   grounded).
2. ``sdk-chat``      -- OpenAI Responses API via the ``openai`` SDK (native,
   none, or grounded).

Environment variables (see the project ``.env``):

    OPENAI_API_KEY    OpenAI API key.
    OPENAI_MODEL      Model name (default: ``gpt-5-mini``).
    TAVILY_API_KEY    Tavily key (needed for ``--web-provider tavily``).
    PARALLEL_API_KEY  Parallel key (needed for ``--web-provider parallel``).
    ZAI_API_KEY       Z.ai key (needed for ``--web-provider glm``).

Usage::

    python tools/gpt.py --approach requests-chat --prompt "Who won Euro 2024?"
    python tools/gpt.py --approach sdk-chat
    python tools/gpt.py --web-provider none --approach sdk-chat
    python tools/gpt.py --web-provider tavily --approach sdk-chat
    python tools/gpt.py --web-provider parallel

    # Let the model call the external web search itself via a tool call:
    python tools/gpt.py --tool-call --web-provider tavily
    python tools/gpt.py --tool-call --web-provider glm --approach sdk-chat

    # Standalone web provider results, without the OpenAI step:
    python -m llm_research.tavily_search --approach sdk
    python -m llm_research.parallel_search --approach sdk
    python -m llm_research.glm_search --approach sdk
"""

import argparse
import json
from typing import Any, cast

if __package__ in (None, ""):  # Support ``python tools/gpt.py``.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# ``tools/deepseek.py`` and ``tools/glm.py``.
from tools import common, llm_cli
from llm_research import (
    llm_chat,
    llm_providers,
    llm_responses,
    openai_responses,
    search_format,
    web_search,
)

OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_RESPONSES_URL = f"{OPENAI_BASE_URL}/responses"
OPENAI_CHAT_URL = f"{OPENAI_BASE_URL}/chat/completions"
DEFAULT_OPENAI_MODEL = "gpt-6.2-sol"

# Grounding sources selectable through ``--web-provider``: OpenAI's own
# Responses API ``web_search`` tool (``native``), no search at all (``none``),
# or an external web provider whose results feed the model, the way
# ``tools/deepseek.py`` and ``tools/glm.py`` do. The external-provider registry
# and its default result caps live in ``llm_research.web_search``.
WEB_PROVIDERS = ("native", "none") + tuple(web_search.WEB_PROVIDERS)
DEFAULT_WEB_PROVIDER = "native"

# Web-search calls can spend minutes on reasoning models before returning, so
# mirror the generous timeout used by server/llm.py for both paths.
REQUEST_TIMEOUT = 240

# A question that benefits from live search grounding.
DEFAULT_PROMPT = common.DEFAULT_PROMPT


def _api_key() -> str:
    return common.environment_value("OPENAI_API_KEY")


def _model() -> str:
    return llm_cli.resolve_model("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _build_web_search_tool() -> dict[str, str]:
    """Build the ``web_search`` tool entry for a Responses API request."""
    return {"type": "web_search"}


def _print_sources(data: dict) -> None:
    """Print the cited URLs and the raw sources the search tool retrieved."""
    cited, searched = openai_responses.extract_sources(data)

    print("\n--- Cited URLs (url_citation annotations) ---")
    if not cited:
        print("(none -- the model answered without citing a source)")
    for i, entry in enumerate(cited, 1):
        print(f"[{i}] {entry['title']}")
        print(f"    {entry['url']}")

    print("\n--- Searched sources (web_search_call.action.sources) ---")
    if not searched:
        print("(none -- the response contains no web_search_call item)")
    for i, entry in enumerate(searched, 1):
        print(f"[{i}] {entry['title']}")
        print(f"    {entry['url']}")


# --------------------------------------------------------------------------- #
# requests implementation
# --------------------------------------------------------------------------- #
def openai_response_requests(
    prompt_or_messages, tools: list | None = None
) -> dict:
    """Call the Responses API via raw HTTP with the given input and tools.

    ``prompt_or_messages`` is either a plain prompt string (the native path) or
    a list of grounded ``{"role", "content"}`` messages. The native grounding
    path passes the ``web_search`` tool plus its forcing/diagnostic parameters;
    the grounded path sends plain messages whose context is the web provider's
    results. The request body is built by the shared ``llm_research.llm_responses``
    helper, which ``server/llm.py`` uses too.
    """
    return llm_responses.responses_completions(
        OPENAI_RESPONSES_URL,
        _api_key(),
        _model(),
        prompt_or_messages,
        # Force a search instead of leaving it to the model's judgement, and
        # return every source read by the tool, for citation diagnostics.
        tools=tools,
        tool_choice={"type": "web_search"} if tools else None,
        include=["web_search_call.action.sources"] if tools else None,
        timeout=REQUEST_TIMEOUT,
        name="OpenAI",
        api_key_name="OPENAI_API_KEY",
    )


def openai_chat_plain_requests(prompt: str) -> str:
    """Call plain Chat Completions (no tools) via requests."""
    data = llm_chat.chat_completions(
        OPENAI_CHAT_URL,
        _api_key(),
        _model(),
        [{"role": "user", "content": prompt}],
        timeout=REQUEST_TIMEOUT,
        name="OpenAI",
        api_key_name="OPENAI_API_KEY",
    )
    return llm_chat.chat_content(data)


# --------------------------------------------------------------------------- #
# openai-sdk implementation
# --------------------------------------------------------------------------- #
def _get_openai_client():
    """Build an ``OpenAI`` client, with a hint if the SDK isn't installed."""
    return common.build_sdk_client(
        "openai", "OpenAI", "openai",
        _api_key(), "OPENAI_API_KEY",
    )


def openai_response_sdk(prompt_or_messages, tools: list | None = None) -> dict:
    """Call the Responses API via the official ``openai`` SDK.

    Mirrors ``openai_response_requests``: ``prompt_or_messages`` is a prompt
    string (the native path) or grounded messages, and the forcing/diagnostic
    parameters are added only when the native ``web_search`` tool is passed.
    """
    client = _get_openai_client()

    kwargs = {}
    if tools:
        kwargs = {
            "tools": [cast(Any, tool) for tool in tools],
            "tool_choice": cast(Any, {"type": "web_search"}),
            "include": ["web_search_call.action.sources"],
        }

    response = client.responses.create(
        model=_model(),
        input=cast(Any, prompt_or_messages),
        **kwargs,
    )
    # Normalize the typed SDK objects back to a plain dict so the same
    # extraction/printing helpers work for both implementations. ``output_text``
    # is a computed convenience property, so it is not part of the dump.
    return response.model_dump()


def openai_chat_plain_sdk(prompt: str) -> str | None:
    """Call plain Chat Completions (no tools) via the SDK."""
    client = _get_openai_client()

    response = client.chat.completions.create(
        model=_model(),
        messages=[{"role": "user", "content": prompt}],
    )
    if response is None or not response.choices:
        print("OpenAI SDK returned no choices in the response.")
        return None
    return response.choices[0].message.content


# --------------------------------------------------------------------------- #
# Chat Completions (function-tool calling for --tool-call)
# --------------------------------------------------------------------------- #
def _chat_requests(messages, tools=None, tool_choice=None) -> dict:
    """One Chat Completions turn via HTTP; returns the assistant ``message``.

    The ``chat`` callable passed to ``tool_call.answer_with_tool_call`` in
    ``--tool-call`` mode. Chat Completions uses the standard
    ``tools``/``tool_calls``/``role: tool`` shape the shared driver expects, so
    it works here exactly as it does for ``tools/deepseek.py`` and
    ``tools/glm.py``.
    """
    return llm_chat.chat_turn(
        OPENAI_CHAT_URL,
        _api_key(),
        _model(),
        messages,
        tools=tools,
        tool_choice=tool_choice,
        timeout=REQUEST_TIMEOUT,
        name="OpenAI",
        api_key_name="OPENAI_API_KEY",
    )


def _chat_sdk(messages, tools=None, tool_choice=None) -> dict:
    """One Chat Completions turn via the SDK; returns the assistant ``message``.

    The SDK counterpart of ``_chat_requests`` (``--approach sdk-chat``). The
    OpenAI SDK message dumps cleanly, unlike Z.ai's (see ``tools/glm.py``).
    """
    client = _get_openai_client()

    kwargs = {}
    if tools:
        kwargs = {"tools": tools, "tool_choice": tool_choice or "auto"}
    response = client.chat.completions.create(
        model=_model(),
        messages=messages,
        **kwargs,
    )
    return response.choices[0].message.model_dump()


def _answer_messages_requests(messages: list) -> str:
    """Answer grounded messages through the Responses API over HTTP."""
    return openai_responses.extract_response_text(openai_response_requests(messages))


def _answer_messages_sdk(messages: list) -> str:
    """Answer grounded messages through the Responses API SDK path."""
    return openai_responses.extract_response_text(openai_response_sdk(messages))


def build_llm(approach: str) -> llm_providers.LlmProvider:
    """Bind the chosen OpenAI transport behind the shared LLM interface."""
    if approach == "requests":
        return llm_providers.LlmProvider(
            name="OpenAI",
            model=_model(),
            answer_messages=_answer_messages_requests,
            chat_turn=_chat_requests,
            supports_native_search=True,
        )
    if approach == "sdk":
        return llm_providers.LlmProvider(
            name="OpenAI",
            model=_model(),
            answer_messages=_answer_messages_sdk,
            chat_turn=_chat_sdk,
            supports_native_search=True,
        )
    raise ValueError(f"Unknown approach: {approach!r}")


# --------------------------------------------------------------------------- #
# Native grounding: OpenAI's own web_search tool
# --------------------------------------------------------------------------- #
def approach_native_requests(prompt: str) -> None:
    """Responses API + the native web_search tool, via raw HTTP."""
    search_format.print_banner(
        "Approach: requests-chat (Responses API + native web_search tool)"
    )
    print(f"\nAsking OpenAI ({_model()}) with web search for: {prompt!r}")
    data = openai_response_requests(prompt, tools=[_build_web_search_tool()])
    print("\n--- OpenAI answer ---")
    print(openai_responses.extract_response_text(data))
    _print_sources(data)

    print("\n--- Raw response (to inspect citations/search results) ---")
    print(json.dumps(data, indent=2, ensure_ascii=False))


def approach_native_sdk(prompt: str) -> None:
    """Responses API + the native web_search tool, via the official OpenAI SDK."""
    search_format.print_banner(
        "Approach: sdk-chat (OpenAI SDK responses.create + native web_search)"
    )
    print(f"\nAsking OpenAI ({_model()}) with web search via SDK...")
    data = openai_response_sdk(prompt, tools=[_build_web_search_tool()])
    print("\n--- OpenAI answer ---")
    print(openai_responses.extract_response_text(data))
    _print_sources(data)


# --------------------------------------------------------------------------- #
# No grounding: plain Chat Completions
# --------------------------------------------------------------------------- #
def approach_none_requests(prompt: str) -> None:
    """Plain Chat Completions (no tools), via raw HTTP."""
    search_format.print_banner(
        "Approach: requests-chat (plain Chat Completions, no web search)"
    )
    print(f"\nAsking OpenAI ({_model()}) without web search for: {prompt!r}")
    print("\n--- OpenAI answer ---")
    print(openai_chat_plain_requests(prompt))


def approach_none_sdk(prompt: str) -> None:
    """Plain Chat Completions (no tools), via the official OpenAI SDK."""
    search_format.print_banner(
        "Approach: sdk-chat (OpenAI SDK chat.completions, no web search)"
    )
    print(f"\nAsking OpenAI ({_model()}) without web search via SDK...")
    answer = openai_chat_plain_sdk(prompt)
    print("\n--- OpenAI answer ---")
    if answer:
        print(answer)


# --------------------------------------------------------------------------- #



# --------------------------------------------------------------------------- #
# CLI (shared harness: tools/llm_cli.py)
# --------------------------------------------------------------------------- #
def _native_or_none_handler(approach_key: str, prompt: str, web_provider_name: str) -> None:
    """Dispatch OpenAI's own modes: native web search, or plain ungrounded chat."""
    if web_provider_name == "native":
        handler = (approach_native_requests if approach_key == "requests"
                   else approach_native_sdk)
    else:
        handler = (approach_none_requests if approach_key == "requests"
                   else approach_none_sdk)
    handler(prompt)


SPEC = llm_cli.LlmCliSpec(
    name="OpenAI",
    description="Test a web-search-grounded prompt against OpenAI (GPT), "
    "with OpenAI's own web_search tool, no search, or an external web provider.",
    model=_model,
    build_llm=build_llm,
    web_providers=WEB_PROVIDERS,
    default_web_provider=DEFAULT_WEB_PROVIDER,
    web_provider_help="Grounding source: OpenAI's own web_search tool (native), "
    "no search (none), or an external web provider whose results feed the "
    "model (default: %(default)s)",
    native_handler=_native_or_none_handler,
    native_providers=("native", "none"),
    tool_call_help="Let OpenAI call the web search itself via a web_search "
    "function tool over Chat Completions, backed by the external "
    "--web-provider: the prompt goes straight to the model (needs a "
    "non-native web provider)",
    tool_call_blocked=("native", "none"),
    tool_call_hint="--tool-call needs an external --web-provider (tavily, "
    "parallel, glm); 'native' uses OpenAI's own tool and 'none' does not search.",
)


def parse_arguments() -> argparse.Namespace:
    return llm_cli.parse_arguments(SPEC)


def main() -> int:
    return llm_cli.main(SPEC)


if __name__ == "__main__":
    raise SystemExit(main())
