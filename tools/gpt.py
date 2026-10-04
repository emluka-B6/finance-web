#!/usr/bin/env python3
"""Test a web-search-grounded prompt against OpenAI (GPT).

This file is named ``gpt.py`` after the model family rather than ``openai.py``:
a script at ``tools/openai.py`` would shadow the installed ``openai`` SDK
package in ``site-packages`` once ``tools/`` lands on ``sys.path`` (the default
when running ``python tools/gpt.py``), breaking ``from openai import OpenAI`` --
the same conflict ``tools/glm.py``, ``tools/tavily_search.py`` and
``tools/parallel_search.py`` avoid.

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
* ``tavily`` / ``parallel`` / ``glm`` -- an external provider
  (``tools/tavily_search.py`` / ``tools/parallel_search.py`` /
  ``tools/glm_search.py``) is searched first and its results are passed to the
  Responses API as context, exactly as ``tools/deepseek.py`` and
  ``tools/glm.py`` do. This lets the same question be compared across providers
  on identical evidence; the shared provider plumbing lives in
  ``tools/web_search.py``.

A further mode, ``--tool-call``, lets the model drive the search itself the way
``tools/deepseek.py`` does. Because the Responses API's function calling differs
from the shared driver's shape, this mode uses the Chat Completions endpoint
(``POST /v1/chat/completions``) with the external provider exposed as a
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
when an external provider is selected, that provider's own implementation:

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

    # Standalone provider results, without the OpenAI step:
    python tools/tavily_search.py --approach sdk
    python tools/parallel_search.py --approach sdk
    python tools/glm_search.py --approach sdk
"""

import argparse
import json
import os
from typing import Any, cast
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

# The external-provider abstraction (Tavily/Parallel/Z.ai, selected with
# ``--web-provider``) is shared with ``tools/deepseek.py`` and ``tools/glm.py``.
# Running ``python tools/gpt.py`` puts ``tools/`` on ``sys.path``, so the bare
# import resolves; importing this module as ``tools.gpt`` needs the fallback.
try:  # ``python tools/gpt.py``
    import search_format
    import web_search
except ImportError:  # ``import tools.gpt``
    from tools import search_format
    from tools import web_search

# Load .env into os.environ before reading keys, mirroring server/app.py.
load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_RESPONSES_URL = f"{OPENAI_BASE_URL}/responses"
OPENAI_CHAT_URL = f"{OPENAI_BASE_URL}/chat/completions"
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-5-mini")

# Grounding sources selectable through ``--web-provider``: OpenAI's own
# Responses API ``web_search`` tool (``native``), no search at all (``none``),
# or an external provider whose results feed the model, the way
# ``tools/deepseek.py`` and ``tools/glm.py`` do. The external-provider registry
# and its default result caps live in ``tools/web_search.py``.
WEB_PROVIDERS = ("native", "none") + tuple(web_search.WEB_PROVIDERS)
DEFAULT_WEB_PROVIDER = "native"

# Web-search calls can spend minutes on reasoning models before returning, so
# mirror the generous timeout used by server/llm.py for both paths.
REQUEST_TIMEOUT = 240

# A question that benefits from live search grounding.
DEFAULT_PROMPT = (
    "What is the current Fed interest rate, and when was it last changed? "
    "Provide only the date of the last change and the rate value."
)


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _build_web_search_tool() -> dict[str, str]:
    """Build the ``web_search`` tool entry for a Responses API request."""
    return {"type": "web_search"}


def _banner(title: str) -> None:
    """Print the ``=``-framed approach banner shared by both approaches."""
    search_format.print_banner(f"Approach: {title}")


def _extract_chat_content(data: dict) -> str:
    """Pull the assistant text out of an OpenAI-compatible chat response."""
    return data["choices"][0]["message"]["content"]


def _extract_response_text(data: dict) -> str:
    """Extract the assistant's text from an OpenAI Responses API payload."""
    if data.get("output_text"):
        return data["output_text"]

    parts = []
    for item in data.get("output", []) or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for block in item.get("content", []) or []:
            if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                parts.append(block.get("text", ""))
    return "".join(parts)


def _source_entry(src: dict) -> dict:
    """Normalize a web-search source/annotation dict into a URL entry."""
    url = src.get("url") or ""
    hostname = (src.get("hostname") or "").lower().lstrip("www.")
    if not hostname:
        hostname = urlparse(url).netloc.lower().lstrip("www.")
    return {"url": url, "title": src.get("title") or "", "hostname": hostname}


def _extract_sources(data: dict) -> tuple:
    """Collect URLs from an OpenAI Responses API payload.

    Returns a tuple ``(cited, searched)`` of URL entry dicts::

        {"url": str, "title": str, "hostname": str}

    ``cited`` are the URLs referenced in the assistant's final answer
    (``url_citation`` annotations); ``searched`` are every source the web-search
    tool retrieved (``web_search_call.action.sources``).
    """
    searched = []
    for item in data.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "web_search_call":
            for src in (item.get("action") or {}).get("sources", []) or []:
                if isinstance(src, dict) and src.get("url"):
                    searched.append(_source_entry(src))

    cited = []
    for item in data.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for block in item.get("content", []) or []:
                if not isinstance(block, dict):
                    continue
                for ann in block.get("annotations", []) or []:
                    if isinstance(ann, dict) and ann.get("url"):
                        cited.append(_source_entry(ann))

    return cited, searched


def _print_sources(data: dict) -> None:
    """Print the cited URLs and the raw sources the search tool retrieved."""
    cited, searched = _extract_sources(data)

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
    the grounded path sends plain messages whose context is the provider's
    results.
    """
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env first.")

    body = {
        "model": OPENAI_MODEL,
        "input": prompt_or_messages,
    }
    if tools:
        body["tools"] = tools
        # Force a search instead of leaving it to the model's judgement.
        body["tool_choice"] = {"type": "web_search"}
        # Return every source read by the tool, for citation diagnostics.
        body["include"] = ["web_search_call.action.sources"]

    response = requests.post(
        OPENAI_RESPONSES_URL,
        headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
        },
        json=body,
        timeout=REQUEST_TIMEOUT,
    )
    if not response.ok:
        raise RuntimeError(f"OpenAI returned {response.status_code}: {response.text}")
    return response.json()


def openai_chat_plain_requests(prompt: str) -> str:
    """Call plain Chat Completions (no tools) via requests."""
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env first.")

    response = requests.post(
        OPENAI_CHAT_URL,
        headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": OPENAI_MODEL,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=REQUEST_TIMEOUT,
    )
    if not response.ok:
        raise RuntimeError(f"OpenAI returned {response.status_code}: {response.text}")
    return _extract_chat_content(response.json())


# --------------------------------------------------------------------------- #
# openai-sdk implementation
# --------------------------------------------------------------------------- #
def _get_openai_client():
    """Build an ``OpenAI`` client, with a hint if the SDK isn't installed."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit(
            "The 'openai' package is not installed. "
            "Install it with: pip install openai"
        ) from exc

    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env first.")
    return OpenAI(api_key=OPENAI_API_KEY)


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
        model=OPENAI_MODEL,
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
        model=OPENAI_MODEL,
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

    The ``chat`` callable passed to ``web_search.answer_with_tool_call`` in
    ``--tool-call`` mode. Chat Completions uses the standard
    ``tools``/``tool_calls``/``role: tool`` shape the shared driver expects, so
    it works here exactly as it does for ``tools/deepseek.py`` and
    ``tools/glm.py``.
    """
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env first.")

    body = {"model": OPENAI_MODEL, "messages": messages}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = tool_choice or "auto"

    response = requests.post(
        OPENAI_CHAT_URL,
        headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
        },
        json=body,
        timeout=REQUEST_TIMEOUT,
    )
    if not response.ok:
        raise RuntimeError(f"OpenAI returned {response.status_code}: {response.text}")
    return response.json()["choices"][0]["message"]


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
        model=OPENAI_MODEL,
        messages=messages,
        **kwargs,
    )
    return response.choices[0].message.model_dump()


# --------------------------------------------------------------------------- #
# Native grounding: OpenAI's own web_search tool
# --------------------------------------------------------------------------- #
def approach_native_requests(prompt: str) -> None:
    """Responses API + the native web_search tool, via raw HTTP."""
    print(f"\nAsking OpenAI ({OPENAI_MODEL}) with web search for: {prompt!r}")
    data = openai_response_requests(prompt, tools=[_build_web_search_tool()])
    print("\n--- OpenAI answer ---")
    print(_extract_response_text(data))
    _print_sources(data)

    print("\n--- Raw response (to inspect citations/search results) ---")
    print(json.dumps(data, indent=2, ensure_ascii=False))


def approach_native_sdk(prompt: str) -> None:
    """Responses API + the native web_search tool, via the official OpenAI SDK."""
    print(f"\nAsking OpenAI ({OPENAI_MODEL}) with web search via SDK...")
    data = openai_response_sdk(prompt, tools=[_build_web_search_tool()])
    print("\n--- OpenAI answer ---")
    print(_extract_response_text(data))
    _print_sources(data)


# --------------------------------------------------------------------------- #
# No grounding: plain Chat Completions
# --------------------------------------------------------------------------- #
def approach_none_requests(prompt: str) -> None:
    """Plain Chat Completions (no tools), via raw HTTP."""
    print(f"\nAsking OpenAI ({OPENAI_MODEL}) without web search for: {prompt!r}")
    print("\n--- OpenAI answer ---")
    print(openai_chat_plain_requests(prompt))


def approach_none_sdk(prompt: str) -> None:
    """Plain Chat Completions (no tools), via the official OpenAI SDK."""
    print(f"\nAsking OpenAI ({OPENAI_MODEL}) without web search via SDK...")
    answer = openai_chat_plain_sdk(prompt)
    print("\n--- OpenAI answer ---")
    if answer:
        print(answer)


# --------------------------------------------------------------------------- #
# External grounding: Tavily / Parallel / GLM results passed to the model
# --------------------------------------------------------------------------- #
def _grounded_messages(prompt: str, web_provider: str, approach: str) -> list:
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
    """Search ``web_provider`` (requests), then a grounded OpenAI answer."""
    messages = _grounded_messages(prompt, web_provider, "requests")
    print(f"\nAsking OpenAI ({OPENAI_MODEL})...")
    data = openai_response_requests(messages)
    print("\n--- OpenAI answer ---")
    print(_extract_response_text(data))


def _grounded_sdk(prompt: str, web_provider: str) -> None:
    """Search ``web_provider`` (SDK), then answer grounded via the OpenAI SDK."""
    messages = _grounded_messages(prompt, web_provider, "sdk")
    print(f"\nAsking OpenAI ({OPENAI_MODEL}) via SDK...")
    data = openai_response_sdk(messages)
    print("\n--- OpenAI answer ---")
    print(_extract_response_text(data))


# --------------------------------------------------------------------------- #
# Model-driven search: the model calls the external provider via a tool call
# --------------------------------------------------------------------------- #
def _require_external_provider(web_provider: str) -> None:
    """Reject ``--tool-call`` with a provider that cannot back the function."""
    if web_provider in ("native", "none"):
        raise SystemExit(
            "--tool-call needs an external --web-provider (tavily, parallel, "
            "glm); 'native' uses OpenAI's own tool and 'none' does not search."
        )


def _run_tool_call_approach(
    prompt: str, web_provider: str, search_approach: str
) -> None:
    """Let OpenAI drive a single provider search itself, then answer.

    The prompt goes straight to the model through the shared one-search driver
    (``web_search.answer_with_tool_call``), backed by the external provider. The
    ``chat`` callable is OpenAI Chat Completions (HTTP or SDK), matching
    ``--approach``.
    """
    search_format.print_banner(
        f"Approach: {search_approach}-tool-call "
        f"({web_provider} {search_approach}, LLM-driven)"
    )
    print(f"\nAsking OpenAI ({OPENAI_MODEL}) with a web_search tool...")
    chat = _chat_requests if search_approach == "requests" else _chat_sdk
    answer = web_search.answer_with_tool_call(
        prompt, chat, web_provider=web_provider, approach=search_approach
    )
    print("\n--- OpenAI answer ---")
    print(answer)


# --------------------------------------------------------------------------- #
# Approaches
# --------------------------------------------------------------------------- #
def approach_requests_chat(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    tool_call: bool = False,
) -> None:
    """OpenAI via raw HTTP: native, ungrounded, grounded, or model-driven."""
    if tool_call:
        _require_external_provider(web_provider)
        _run_tool_call_approach(prompt, web_provider, "requests")
    elif web_provider == "native":
        _banner("requests-chat (Responses API + native web_search tool)")
        approach_native_requests(prompt)
    elif web_provider == "none":
        _banner("requests-chat (plain Chat Completions, no web search)")
        approach_none_requests(prompt)
    else:
        _grounded_requests(prompt, web_provider)


def approach_sdk_chat(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    tool_call: bool = False,
) -> None:
    """OpenAI via the SDK: native, ungrounded, grounded, or model-driven."""
    if tool_call:
        _require_external_provider(web_provider)
        _run_tool_call_approach(prompt, web_provider, "sdk")
    elif web_provider == "native":
        _banner("sdk-chat (OpenAI SDK responses.create + native web_search)")
        approach_native_sdk(prompt)
    elif web_provider == "none":
        _banner("sdk-chat (OpenAI SDK chat.completions, no web search)")
        approach_none_sdk(prompt)
    else:
        _grounded_sdk(prompt, web_provider)

# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test a web-search-grounded prompt against OpenAI (GPT), "
        "with OpenAI's own web_search tool, no search, or an external provider."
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
        help="Grounding source: OpenAI's own web_search tool (native), no "
        "search (none), or an external provider whose results feed the model "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--approach",
        choices=[
            "requests-chat",
            "sdk-chat",
        ],
        default="requests-chat",
        help="Which implementation to exercise, for the OpenAI call and (with "
        "an external provider) the provider search (default: %(default)s)",
    )
    parser.add_argument(
        "--tool-call",
        action="store_true",
        help="Let OpenAI call the web search itself via a web_search function "
        "tool over Chat Completions, backed by the external --web-provider: the "
        "prompt goes straight to the model (needs a non-native provider)",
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
