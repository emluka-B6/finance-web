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

Only the **Web Search in Chat** surface is exercised here; the standalone Web
Search API lives in ``tools/glm_search.py`` (drawn up with the same API as
``tools/tavily_search.py`` and ``tools/parallel_search.py``). This tool still
uses ``glm_search`` -- it borrows that module's API config, SDK client, and
source formatting to print the pages its chat search read.

Two approaches are demonstrated, differing in the implementation (``requests``
vs the official ``zai-sdk``):

1. ``requests-chat`` -- Web Search in Chat via raw HTTP.
2. ``sdk-chat``      -- Web Search in Chat via the ``zai-sdk``.

Environment variables (see the project ``.env``):

    ZAI_API_KEY  Z.ai API key.
    ZAI_MODEL    Model name (default: ``glm-5.3-Flash``).

Usage::

    python tools/glm.py --approach requests-chat --prompt "Who won Euro 2024?"
    python tools/glm.py --approach sdk-chat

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
# Running ``python tools/glm.py`` puts ``tools/`` on ``sys.path``, so the bare
# import resolves; importing this module as ``tools.glm`` needs the fallback.
try:  # ``python tools/glm.py``
    import glm_search
except ImportError:  # ``import tools.glm``
    from tools import glm_search

# Load .env into os.environ before reading keys, mirroring server/app.py.
load_dotenv()

# The API key and base URL are shared with ``tools/glm_search.py``; the model
# name is chat-only, so it stays here.
ZAI_API_KEY = glm_search.ZAI_API_KEY
ZAI_BASE_URL = glm_search.ZAI_BASE_URL
ZAI_CHAT_URL = f"{ZAI_BASE_URL}/chat/completions"
ZAI_MODEL = os.environ.get("ZAI_MODEL", "glm-5.3-Flash")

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
# Approach 1: requests + Web Search in Chat
# --------------------------------------------------------------------------- #
def zai_chat_with_web_search_requests(prompt: str) -> dict:
    """Call /chat/completions with the ``web_search`` tool via requests."""
    if not ZAI_API_KEY:
        raise RuntimeError("ZAI_API_KEY is not set. Add it to .env first.")

    response = requests.post(
        ZAI_CHAT_URL,
        headers={
            "Authorization": f"Bearer {ZAI_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": ZAI_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "tools": [_build_web_search_tool(prompt)],
            "stream": False,
        },
        timeout=240,
    )
    if not response.ok:
        raise RuntimeError(f"Z.ai returned {response.status_code}: {response.text}")
    return response.json()


def approach_requests_chat(prompt: str) -> None:
    """Web Search in Chat, via raw HTTP."""
    print("=" * 70)
    print("Approach: requests-chat (Z.ai chat + web_search tool)")
    print("=" * 70)

    print(f"\nAsking Z.ai ({ZAI_MODEL}) with web search for: {prompt!r}")
    data = zai_chat_with_web_search_requests(prompt)
    print("\n--- Z.ai answer ---")
    print(_extract_chat_content(data))

    print("\n--- Sources (pages read by the web_search tool) ---")
    glm_search.print_chat_sources(data)

    print("\n--- Raw response (to inspect citations/search results) ---")
    print(json.dumps(data, indent=2, ensure_ascii=False))


# --------------------------------------------------------------------------- #
# Approach 2: zai-sdk + Web Search in Chat
# --------------------------------------------------------------------------- #
def approach_sdk_chat(prompt: str) -> None:
    """Web Search in Chat, via the official Z.ai SDK."""
    print("=" * 70)
    print("Approach: sdk-chat (ZaiClient chat + web_search tool)")
    print("=" * 70)

    # The SDK client builder and its "zai-sdk not installed" hint are shared
    # from ``tools/glm_search.py``, which needs the same client for --approach sdk.
    client = glm_search._get_zai_client()

    print(f"\nAsking Z.ai ({ZAI_MODEL}) with the web_search tool via SDK...")
    response = client.chat.completions.create(
        model=ZAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        tools=[_build_web_search_tool(prompt)],
        stream=False,
    )
    print("\n--- Z.ai answer ---")
    print(response.choices[0].message.content)

    # The typed SDK response is accepted as-is: the shared extractor reads the
    # same keys from typed objects and plain dicts (the SDK's model_dump is
    # unusable, see ``glm_search._result_dict``).
    print("\n--- Sources (pages read by the web_search tool) ---")
    glm_search.print_chat_sources(response)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test a web-search-grounded prompt against Z.ai (GLM)."
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Question to answer (default: %(default)r)",
    )
    parser.add_argument(
        "--approach",
        choices=[
            "requests-chat",
            "sdk-chat",
        ],
        default="requests-chat",
        help="Which implementation to exercise (default: %(default)s)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    approaches = {
        "requests-chat": approach_requests_chat,
        "sdk-chat": approach_sdk_chat,
    }

    approaches[args.approach](args.prompt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

