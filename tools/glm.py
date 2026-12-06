#!/usr/bin/env python3
"""Test a web-search-grounded prompt against Z.ai (GLM).

This file is named ``glm.py`` after the model family rather than ``zai.py``: a
script at ``tools/zai.py`` would shadow the installed ``zai`` SDK package in
``site-packages`` once ``tools/`` lands on ``sys.path`` (the default when running
``python tools/zai.py``), breaking ``from zai import ZaiClient``.

Z.ai has native web search. Two surfaces are available:

* **Web Search in Chat** -- pass a ``web_search`` tool to
  ``POST /paas/v4/chat/completions`` and the model answers with cited sources
  in a single call (search engine ``search_pro_jina``).
* **Web Search API** -- ``POST /paas/v4/web_search`` returns raw structured
  results (title/url/summary) without an LLM answer (search engine
  ``search-prime``).

Grounding the answer works two ways, selected with ``--web-provider``:

* ``native`` (default) -- Z.ai's own Web Search in Chat surface: the
  ``web_search`` tool is attached to the chat call, which searches and answers
  in one shot. This is the surface described above, and it still borrows
  ``glm_search`` for the API config, SDK client, and source formatting.
* ``tavily`` / ``parallel`` -- an external web provider (``llm_research.tavily_search``
  / ``llm_research.parallel_search``) is searched first and its results are passed
  to the chat as context, exactly as ``tools/deepseek.py`` does. This lets the
  same question be compared across providers on identical evidence; the shared
  web provider plumbing lives in ``llm_research.web_search``.

A third mode, ``--tool-call``, lets Z.ai drive the search itself the way
``tools/deepseek.py`` does: the prompt goes straight to the model with a
``web_search`` function declaration backed by the external web provider, Z.ai
chooses the query, and (for a fair comparison with the search-first mode)
exactly one search runs. It therefore needs an external ``--web-provider``;
``native`` already searches with Z.ai's own tool, so the two are mutually
exclusive.

Two approaches are demonstrated, differing in the implementation (``requests``
vs the official ``zai-sdk``). Each one covers both the Z.ai chat call and, when
an external web provider is selected, that web provider's own implementation:

1. ``requests-chat`` -- Z.ai chat via raw HTTP (native tool, or grounded).
2. ``sdk-chat``      -- Z.ai chat via the ``zai-sdk`` (native, or grounded).

Environment variables (see the project ``.env``):

    ZAI_API_KEY       Z.ai API key.
    ZAI_MODEL         Model name (default: ``glm-5.3-Flash``).
    TAVILY_API_KEY    Tavily key (needed for ``--web-provider tavily``).
    PARALLEL_API_KEY  Parallel key (needed for ``--web-provider parallel``).

Usage::

    python tools/glm.py --approach requests-chat --prompt "Who won Euro 2024?"
    python tools/glm.py --approach sdk-chat
    python tools/glm.py --web-provider tavily --approach sdk-chat
    python tools/glm.py --web-provider parallel

    # Let Z.ai call the web search itself via a tool call (external web provider):
    python tools/glm.py --tool-call --web-provider parallel
    python tools/glm.py --tool-call --web-provider tavily --approach sdk-chat

    # Recency/scope: widen or disable the search window, and let the model run
    # more than one search before it must answer (--max-searches):
    python tools/glm.py --web-provider tavily --time-range month
    python tools/glm.py --web-provider parallel --news 3 --live
    python tools/glm.py --tool-call --web-provider tavily --max-searches 3

    # Standalone Web Search API, without the chat step:
    python -m llm_research.glm_search --approach sdk
"""

import argparse
import json

if __package__ in (None, ""):  # Support ``python tools/glm.py``.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# The Z.ai API config and the standalone Web Search API live in their own
# module so they can be reused -- and run on their own -- without this chat
# wrapper, the same split ``tools/deepseek.py`` uses for Tavily/Parallel.
# ``llm_research.web_search`` holds the external-provider abstraction shared with
# ``tools/deepseek.py`` (Tavily/Parallel, selected with ``--web-provider``).
from tools import common, llm_cli
from llm_research import (
    glm_search,
    llm_chat,
    llm_providers,
    search_format,
    web_search,
)

# The base URL is shared with ``llm_research.glm_search``; credentials and the
# model are resolved lazily so importing this module has no configuration side
# effects.
ZAI_BASE_URL = glm_search.ZAI_BASE_URL
ZAI_CHAT_URL = f"{ZAI_BASE_URL}/chat/completions"
DEFAULT_ZAI_MODEL = "glm-5.3-Flash"

# Grounding sources selectable through ``--web-provider``: Z.ai's own
# ``web_search`` chat tool (``native``) or an external web provider whose results
# feed the chat, the way ``tools/deepseek.py`` does. The external-provider
# registry and its default result caps live in ``llm_research.web_search``; Z.ai's
# standalone Web Search API (``glm``) is left out because ``native`` already
# covers Z.ai here.
WEB_PROVIDERS = ("native",) + tuple(
    web_provider for web_provider in web_search.WEB_PROVIDERS if web_provider != "glm"
)
DEFAULT_WEB_PROVIDER = "native"

# A question that benefits from live search grounding.
DEFAULT_PROMPT = common.DEFAULT_PROMPT


def _api_key() -> str:
    return common.environment_value("ZAI_API_KEY")


def _model() -> str:
    return llm_cli.resolve_model("ZAI_MODEL", DEFAULT_ZAI_MODEL)


def _build_web_search_tool(query: str) -> dict:
    """Build the ``web_search`` tool entry for the chat-completions request."""
    return {
        "type": "web_search",
        "web_search": {
            # The chat tool only supports the "search_pro_jina" engine.
            "search_engine": "search_pro_jina",
            # A non-empty search_query forces the search to run for this query.
            "search_query": query,
            "enable": True,
            # Return the raw search results in the response (for citation info).
            "search_result": True,
        },
    }


# --------------------------------------------------------------------------- #
# Z.ai chat (requests + SDK)
# --------------------------------------------------------------------------- #
def zai_chat_requests(
    messages: list,
    tools: list | None = None,
    tool_choice: str | None = None,
) -> dict:
    """Call /chat/completions via raw HTTP with the given messages and tools.

    The native grounding path passes Z.ai's ``web_search`` tool; the
    external-provider path sends plain messages whose context is the provider's
    results; the ``--tool-call`` path passes the shared ``web_search`` function
    tool together with ``tool_choice``.
    """
    return llm_chat.chat_completions(
        ZAI_CHAT_URL,
        _api_key(),
        _model(),
        messages,
        tools=tools,
        tool_choice=tool_choice,
        name="Z.ai",
        api_key_name="ZAI_API_KEY",
    )


def zai_chat_sdk(
    messages: list,
    tools: list | None = None,
    tool_choice: str | None = None,
):
    """Call /chat/completions via the official Z.ai SDK.

    The SDK client builder and its "zai-sdk not installed" hint are shared from
    ``llm_research.glm_search``, which needs the same client for ``--approach sdk``.
    """
    client = glm_search._get_zai_client()

    kwargs = {}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice or "auto"
    return client.chat.completions.create(
        model=_model(),
        messages=messages,
        stream=False,
        **kwargs,
    )


def _chat_requests(messages, tools=None, tool_choice=None) -> dict:
    """One Z.ai chat turn via HTTP; returns the assistant ``message`` dict.

    The ``chat`` callable passed to ``tool_call.answer_with_tool_call`` in
    ``--tool-call`` mode (``--approach requests-chat``).
    """
    return llm_chat.chat_turn(
        ZAI_CHAT_URL,
        _api_key(),
        _model(),
        messages,
        tools=tools,
        tool_choice=tool_choice,
        name="Z.ai",
        api_key_name="ZAI_API_KEY",
    )


def _chat_sdk(messages, tools=None, tool_choice=None) -> dict:
    """One Z.ai chat turn via the SDK; returns the assistant ``message`` dict.

    The SDK counterpart of ``_chat_requests`` (``--approach sdk-chat``). The
    typed SDK message is flattened by the shared ``llm_chat.chat_message_dict``
    (Z.ai's models cannot be dumped; see ``llm_research.llm_chat``).
    """
    response = zai_chat_sdk(messages, tools=tools, tool_choice=tool_choice)
    return llm_chat.chat_message_dict(response.choices[0].message)


def _answer_messages_requests(messages: list) -> str:
    """Answer grounded messages through Z.ai's HTTP chat implementation."""
    return llm_chat.chat_content(zai_chat_requests(messages))


def _answer_messages_sdk(messages: list) -> str:
    """Answer grounded messages through Z.ai's SDK chat implementation."""
    return zai_chat_sdk(messages).choices[0].message.content


def build_llm(approach: str) -> llm_providers.LlmProvider:
    """Bind the chosen Z.ai transport behind the shared LLM interface."""
    if approach == "requests":
        return llm_providers.LlmProvider(
            name="Z.ai",
            model=_model(),
            answer_messages=_answer_messages_requests,
            chat_turn=_chat_requests,
            supports_native_search=True,
        )
    if approach == "sdk":
        return llm_providers.LlmProvider(
            name="Z.ai",
            model=_model(),
            answer_messages=_answer_messages_sdk,
            chat_turn=_chat_sdk,
            supports_native_search=True,
        )
    raise ValueError(f"Unknown approach: {approach!r}")


# --------------------------------------------------------------------------- #
# Native grounding: Z.ai's own web_search chat tool
# --------------------------------------------------------------------------- #
def approach_native_requests(prompt: str) -> None:
    """Web Search in Chat (Z.ai's own tool), via raw HTTP."""
    search_format.print_banner(
        "Approach: requests-chat (Z.ai chat + native web_search tool)"
    )
    print(f"\nAsking Z.ai ({_model()}) with web search for: {prompt!r}")
    data = zai_chat_requests(
        [{"role": "user", "content": prompt}],
        tools=[_build_web_search_tool(prompt)],
    )
    print("\n--- Z.ai answer ---")
    print(llm_chat.chat_content(data))

    print("\n--- Sources (pages read by the web_search tool) ---")
    glm_search.print_chat_sources(data)

    print("\n--- Raw response (to inspect citations/search results) ---")
    print(json.dumps(data, indent=2, ensure_ascii=False))


def approach_native_sdk(prompt: str) -> None:
    """Web Search in Chat (Z.ai's own tool), via the official Z.ai SDK."""
    search_format.print_banner(
        "Approach: sdk-chat (ZaiClient chat + native web_search tool)"
    )
    print(f"\nAsking Z.ai ({_model()}) with the web_search tool via SDK...")
    response = zai_chat_sdk(
        [{"role": "user", "content": prompt}],
        tools=[_build_web_search_tool(prompt)],
    )
    print("\n--- Z.ai answer ---")
    print(response.choices[0].message.content)

    # The typed SDK response is accepted as-is: the shared extractor reads the
    # same keys from typed objects and plain dicts (the SDK's model_dump is
    # unusable, see ``glm_search._result_dict``).
    print("\n--- Sources (pages read by the web_search tool) ---")
    glm_search.print_chat_sources(response)


# ---------------------------------------------------------------------------



# --------------------------------------------------------------------------- #
# CLI (shared harness: tools/llm_cli.py)
# --------------------------------------------------------------------------- #
def _native_handler(approach_key: str, prompt: str, web_provider_name: str) -> None:
    """Dispatch the native Web Search in Chat mode to the bound transport."""
    if approach_key == "requests":
        approach_native_requests(prompt)
    else:
        approach_native_sdk(prompt)


SPEC = llm_cli.LlmCliSpec(
    name="Z.ai",
    description="Test a web-search-grounded prompt against Z.ai (GLM), "
    "with Z.ai's own web_search tool or an external web provider.",
    model=_model,
    build_llm=build_llm,
    web_providers=WEB_PROVIDERS,
    default_web_provider=DEFAULT_WEB_PROVIDER,
    web_provider_help="Grounding source: Z.ai's own web_search chat tool "
    "(native) or external web provider whose results feed the chat "
    "(default: %(default)s)",
    native_handler=_native_handler,
    native_providers=(DEFAULT_WEB_PROVIDER,),
    tool_call_help="Let Z.ai call the web search itself via a web_search function "
    "backed by the external --web-provider: the prompt goes straight to "
    "the model, which decides what to search (needs a non-native web provider)",
    tool_call_blocked=(DEFAULT_WEB_PROVIDER,),
    tool_call_hint="--tool-call needs an external --web-provider (tavily, "
    "parallel); 'native' already searches with Z.ai's own tool.",
)


def parse_arguments() -> argparse.Namespace:
    return llm_cli.parse_arguments(SPEC)


def main() -> int:
    return llm_cli.main(SPEC)



if __name__ == "__main__":
    raise SystemExit(main())
