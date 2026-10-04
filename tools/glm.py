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
* ``tavily`` / ``parallel`` -- an external provider (``tools/tavily_search.py``
  / ``tools/parallel_search.py``) is searched first and its results are passed
  to the chat as context, exactly as ``tools/deepseek.py`` does. This lets the
  same question be compared across providers on identical evidence; the shared
  provider plumbing lives in ``tools/web_search.py``.

A third mode, ``--tool-call``, lets Z.ai drive the search itself the way
``tools/deepseek.py`` does: the prompt goes straight to the model with a
``web_search`` function declaration backed by the external provider, Z.ai
chooses the query, and (for a fair comparison with the search-first mode)
exactly one search runs. It therefore needs an external ``--web-provider``;
``native`` already searches with Z.ai's own tool, so the two are mutually
exclusive.

Two approaches are demonstrated, differing in the implementation (``requests``
vs the official ``zai-sdk``). Each one covers both the Z.ai chat call and, when
an external provider is selected, that provider's own implementation:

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

    # Let Z.ai call the web search itself via a tool call (external provider):
    python tools/glm.py --tool-call --web-provider parallel
    python tools/glm.py --tool-call --web-provider tavily --approach sdk-chat

    # Standalone Web Search API, without the chat step:
    python tools/glm_search.py --approach sdk
"""

import argparse
import json
import os

import requests
from dotenv import load_dotenv

# The Z.ai API config and the standalone Web Search API live in their own
# module so they can be reused -- and run on their own -- without this chat
# wrapper, the same split ``tools/deepseek.py`` uses for Tavily/Parallel.
# ``tools/web_search.py`` holds the external-provider abstraction shared with
# ``tools/deepseek.py`` (Tavily/Parallel, selected with ``--web-provider``).
# Running ``python tools/glm.py`` puts ``tools/`` on ``sys.path``, so the bare
# imports resolve; importing this module as ``tools.glm`` needs the fallback.
try:  # ``python tools/glm.py``
    import glm_search
    import search_format
    import web_search
except ImportError:  # ``import tools.glm``
    from tools import glm_search
    from tools import search_format
    from tools import web_search

# Load .env into os.environ before reading keys, mirroring server/app.py.
load_dotenv()

# The API key and base URL are shared with ``tools/glm_search.py``; the model
# name is chat-only, so it stays here.
ZAI_API_KEY = glm_search.ZAI_API_KEY
ZAI_BASE_URL = glm_search.ZAI_BASE_URL
ZAI_CHAT_URL = f"{ZAI_BASE_URL}/chat/completions"
ZAI_MODEL = os.environ.get("ZAI_MODEL", "glm-5.3-Flash")

# Grounding sources selectable through ``--web-provider``: Z.ai's own
# ``web_search`` chat tool (``native``) or an external provider whose results
# feed the chat, the way ``tools/deepseek.py`` does. The external-provider
# registry and its default result caps live in ``tools/web_search.py``; Z.ai's
# standalone Web Search API (``glm``) is left out because ``native`` already
# covers Z.ai here.
WEB_PROVIDERS = ("native",) + tuple(
    provider for provider in web_search.WEB_PROVIDERS if provider != "glm"
)
DEFAULT_WEB_PROVIDER = "native"

# A question that benefits from live search grounding.
DEFAULT_PROMPT = (
    "What is the current Fed interest rate, and when was it last changed? "
    "Provide only the date of the last change and the rate value."
)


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


def _extract_chat_content(data: dict) -> str:
    """Pull the assistant text out of an OpenAI-compatible chat response."""
    return data["choices"][0]["message"]["content"]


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
    if not ZAI_API_KEY:
        raise RuntimeError("ZAI_API_KEY is not set. Add it to .env first.")

    body = {
        "model": ZAI_MODEL,
        "messages": messages,
        "stream": False,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = tool_choice or "auto"

    response = requests.post(
        ZAI_CHAT_URL,
        headers={
            "Authorization": f"Bearer {ZAI_API_KEY}",
            "Content-Type": "application/json",
        },
        json=body,
        timeout=240,
    )
    if not response.ok:
        raise RuntimeError(f"Z.ai returned {response.status_code}: {response.text}")
    return response.json()


def zai_chat_sdk(
    messages: list,
    tools: list | None = None,
    tool_choice: str | None = None,
):
    """Call /chat/completions via the official Z.ai SDK.

    The SDK client builder and its "zai-sdk not installed" hint are shared from
    ``tools/glm_search.py``, which needs the same client for ``--approach sdk``.
    """
    client = glm_search._get_zai_client()

    kwargs = {}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice or "auto"
    return client.chat.completions.create(
        model=ZAI_MODEL,
        messages=messages,
        stream=False,
        **kwargs,
    )


def _adjust_tool_call(message) -> dict:
    """Normalise an SDK chat message to the dict the shared tool-call driver reads.

    ``web_search.answer_with_tool_call`` expects a plain ``message`` mapping, so
    the typed Z.ai SDK message is flattened here (``glm_search._field`` reads
    plain dicts and typed objects alike). ``tool_calls`` is omitted when empty so
    the message can be sent straight back to the SDK on the next turn.
    """
    tool_calls = []
    for call in glm_search._field(message, "tool_calls") or []:
        function = glm_search._field(call, "function") or {}
        tool_calls.append(
            {
                "id": glm_search._field(call, "id"),
                "type": glm_search._field(call, "type") or "function",
                "function": {
                    "name": glm_search._field(function, "name"),
                    "arguments": glm_search._field(function, "arguments"),
                },
            }
        )
    adjusted_msg = {
        "role": glm_search._field(message, "role") or "assistant",
        "content": glm_search._field(message, "content"),
    }
    if tool_calls:
        adjusted_msg["tool_calls"] = tool_calls
    return adjusted_msg


def _chat_requests(messages, tools=None, tool_choice=None) -> dict:
    """One Z.ai chat turn via HTTP; returns the assistant ``message`` dict.

    The ``chat`` callable passed to ``web_search.answer_with_tool_call`` in
    ``--tool-call`` mode (``--approach requests-chat``).
    """
    data = zai_chat_requests(messages, tools=tools, tool_choice=tool_choice)
    return data["choices"][0]["message"]


def _chat_sdk(messages, tools=None, tool_choice=None) -> dict:
    """One Z.ai chat turn via the SDK; returns the assistant ``message`` dict.

    The SDK counterpart of ``_chat_requests`` (``--approach sdk-chat``).
    """
    response = zai_chat_sdk(messages, tools=tools, tool_choice=tool_choice)
    return _adjust_tool_call(response.choices[0].message)


def _banner(title: str) -> None:
    """Print the ``=``-framed approach banner shared by both approaches."""
    search_format.print_banner(f"Approach: {title}")


# --------------------------------------------------------------------------- #
# Native grounding: Z.ai's own web_search chat tool
# --------------------------------------------------------------------------- #
def approach_native_requests(prompt: str) -> None:
    """Web Search in Chat (Z.ai's own tool), via raw HTTP."""
    print(f"\nAsking Z.ai ({ZAI_MODEL}) with web search for: {prompt!r}")
    data = zai_chat_requests(
        [{"role": "user", "content": prompt}],
        tools=[_build_web_search_tool(prompt)],
    )
    print("\n--- Z.ai answer ---")
    print(_extract_chat_content(data))

    print("\n--- Sources (pages read by the web_search tool) ---")
    glm_search.print_chat_sources(data)

    print("\n--- Raw response (to inspect citations/search results) ---")
    print(json.dumps(data, indent=2, ensure_ascii=False))


def approach_native_sdk(prompt: str) -> None:
    """Web Search in Chat (Z.ai's own tool), via the official Z.ai SDK."""
    print(f"\nAsking Z.ai ({ZAI_MODEL}) with the web_search tool via SDK...")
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


# --------------------------------------------------------------------------- #
# External grounding: Tavily / Parallel results passed to the chat
# --------------------------------------------------------------------------- #
def _grounded_messages(
    prompt: str, web_provider: str, approach: str
) -> list:
    """Search ``web_provider`` and return the messages that ground the answer.

    ``approach`` is the provider-local implementation (``"requests"`` or
    ``"sdk"``); the shared provider module does the search, its console output,
    and the system/user messages built from the results.
    """
    search_payload = web_search.run_provider_search(
        prompt, web_provider=web_provider, approach=approach
    )
    system, user = web_search.build_grounded_messages(
        prompt, search_payload, web_provider
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _grounded_requests(prompt: str, web_provider: str) -> None:
    """Search ``web_provider`` (requests), then a grounded Z.ai answer."""
    messages = _grounded_messages(prompt, web_provider, "requests")
    print(f"\nAsking Z.ai ({ZAI_MODEL})...")
    data = zai_chat_requests(messages)
    print("\n--- Z.ai answer ---")
    print(_extract_chat_content(data))


def _grounded_sdk(prompt: str, web_provider: str) -> None:
    """Search ``web_provider`` (SDK), then answer grounded via the Z.ai SDK."""
    messages = _grounded_messages(prompt, web_provider, "sdk")
    print(f"\nAsking Z.ai ({ZAI_MODEL}) via SDK...")
    response = zai_chat_sdk(messages)
    print("\n--- Z.ai answer ---")
    print(response.choices[0].message.content)


# --------------------------------------------------------------------------- #
# Model-driven search: the model calls the external provider via a tool call
# --------------------------------------------------------------------------- #
def _require_external_provider(web_provider: str) -> None:
    """Reject ``--tool-call`` with a provider that cannot back the function."""
    if web_provider == DEFAULT_WEB_PROVIDER:
        raise SystemExit(
            "--tool-call needs an external --web-provider (tavily, parallel); "
            f"{DEFAULT_WEB_PROVIDER!r} already searches with Z.ai's own tool."
        )


def _run_tool_call_approach(
    prompt: str, web_provider: str, search_approach: str
) -> None:
    """Let Z.ai drive a single provider search itself, then answer.

    The prompt goes straight to the model through the shared one-search driver
    (``web_search.answer_with_tool_call``), backed by the external provider. The
    ``chat`` callable is Z.ai's own HTTP/SDK chat, matching ``--approach``.
    """
    search_format.print_banner(
        f"Approach: {search_approach}-tool-call "
        f"({web_provider} {search_approach}, LLM-driven)"
    )
    print(f"\nAsking Z.ai ({ZAI_MODEL}) with a web_search tool...")
    chat = _chat_requests if search_approach == "requests" else _chat_sdk
    answer = web_search.answer_with_tool_call(
        prompt, chat, web_provider=web_provider, approach=search_approach
    )
    print("\n--- Z.ai answer ---")
    print(answer)


# --------------------------------------------------------------------------- #
# Approaches
# --------------------------------------------------------------------------- #
def approach_requests_chat(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    tool_call: bool = False,
) -> None:
    """Z.ai chat via raw HTTP: native, grounded, or model-driven tool call."""
    if tool_call:
        _require_external_provider(web_provider)
        _run_tool_call_approach(prompt, web_provider, "requests")
    elif web_provider == DEFAULT_WEB_PROVIDER:
        _banner("requests-chat (Z.ai chat + native web_search tool)")
        approach_native_requests(prompt)
    else:
        _grounded_requests(prompt, web_provider)


def approach_sdk_chat(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    tool_call: bool = False,
) -> None:
    """Z.ai chat via the SDK: native, grounded, or model-driven tool call."""
    if tool_call:
        _require_external_provider(web_provider)
        _run_tool_call_approach(prompt, web_provider, "sdk")
    elif web_provider == DEFAULT_WEB_PROVIDER:
        _banner("sdk-chat (ZaiClient chat + native web_search tool)")
        approach_native_sdk(prompt)
    else:
        _grounded_sdk(prompt, web_provider)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test a web-search-grounded prompt against Z.ai (GLM), "
        "with Z.ai's own web_search tool or an external provider."
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Question to answer (default: %(default)r)",
    )
    parser.add_argument(
        "--web-provider",
        choices=list(WEB_PROVIDERS),
        default=DEFAULT_WEB_PROVIDER,
        help="Grounding source: Z.ai's own web_search chat tool (native) or "
        "external provider whose results feed the chat (default: %(default)s)",
    )
    parser.add_argument(
        "--approach",
        choices=[
            "requests-chat",
            "sdk-chat",
        ],
        default="requests-chat",
        help="Which implementation to exercise, for the Z.ai chat and (with "
        "an external provider) the provider search (default: %(default)s)",
    )
    parser.add_argument(
        "--tool-call",
        action="store_true",
        help="Let Z.ai call the web search itself via a web_search function "
        "backed by the external --web-provider: the prompt goes straight to "
        "the model, which decides what to search (needs a non-native provider)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    approaches = {
        "requests-chat": approach_requests_chat,
        "sdk-chat": approach_sdk_chat,
    }
    options = {"web_provider": args.web_provider, "tool_call": args.tool_call}

    approaches[args.approach](args.prompt, **options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

