#!/usr/bin/env python3
"""Test a web-search-grounded prompt against DeepSeek via Tavily, Parallel or GLM.

DeepSeek's API has no built-in web-search tool, so live results are pulled from
an external web-search provider and passed to DeepSeek as context. The provider
plumbing -- registry, normalisation, ``search_web``, console output, and the
grounding messages -- lives in ``tools/web_search.py`` and is shared with
``tools/glm.py``, which grounds Z.ai the same way. Three providers are
supported and selected with ``--web-provider``:

* ``tavily``   -- ``tools/tavily_search.py``; returns results plus a short
  LLM-generated ``answer``.
* ``parallel`` -- ``tools/parallel_search.py``; returns relevance-ranked
  ``excerpts`` but no answer, so only the raw results feed DeepSeek.
* ``glm``      -- ``tools/glm_search.py``; Z.ai's standalone Web Search API
  returns raw ``content`` but no answer, so only the raw results feed DeepSeek.

Two approaches are demonstrated, differing only in how the provider is called
(``requests`` vs its SDK); both finish with a grounded DeepSeek answer:

1. ``requests-chat`` -- provider via ``requests``, then a grounded DeepSeek answer.
2. ``sdk-chat``      -- provider via its SDK, then a grounded DeepSeek answer.

Either approach can also let DeepSeek drive the search itself: with
``--tool-call`` the prompt goes straight to the model together with a
``web_search`` function declaration, and DeepSeek chooses the query. To keep the
two modes directly comparable, exactly one search runs in either mode: the tool
is forced once, that single call goes through the selected provider, and its
results are returned to the model as a ``tool`` message before it answers. The
provider implementation (``requests`` or the SDK) still follows ``--approach``;
the provider itself still follows ``--web-provider``. Without ``--tool-call`` the
provider is searched first and its results are passed to DeepSeek as context,
exactly as before.

DeepSeek chat stays on ``requests`` in every approach because DeepSeek ships no
official Python SDK (its API is OpenAI-compatible). Raw provider results, without
DeepSeek, are printed by the provider modules themselves, so they are not
duplicated here.

Environment variables (see the project ``.env``):

    TAVILY_API_KEY    Tavily search API key (needed for ``--web-provider tavily``).
    PARALLEL_API_KEY  Parallel search API key (needed for ``--web-provider parallel``).
    ZAI_API_KEY       Z.ai API key (needed for ``--web-provider glm``).
    DEEPSEEK_API_KEY  DeepSeek API key.
    DEEPSEEK_MODEL    Model name (default: ``deepseek-flash``).

Usage::

    python tools/deepseek.py --approach requests-chat --prompt "Who won Euro 2024?"
    python tools/deepseek.py --web-provider parallel --approach sdk-chat
    python tools/deepseek.py --web-provider glm --approach requests-chat

    # Let DeepSeek call the web search itself via a tool call:
    python tools/deepseek.py --tool-call --prompt "Who won Euro 2024?"
    python tools/deepseek.py --tool-call --web-provider parallel --approach sdk-chat

    # Raw provider results only, without DeepSeek:
    python tools/tavily_search.py --approach sdk
    python tools/parallel_search.py --approach sdk
    python tools/glm_search.py --approach sdk
"""

import argparse
import os

import requests
from dotenv import load_dotenv

# The provider registry, normalisation, console output and the shared tool-call
# driver live in their own modules so they can be reused -- and run on their own
# -- without this DeepSeek wrapper, and so ``tools/glm.py``/``tools/gpt.py``
# ground their models through the same code. Running ``python tools/deepseek.py``
# puts ``tools/`` on ``sys.path``, so the bare imports resolve; importing this
# module as ``tools.deepseek`` from the project root needs the fallback below.
try:  # ``python tools/deepseek.py``
    import search_format
    import web_search
except ImportError:  # ``import tools.deepseek``
    from tools import search_format
    from tools import web_search

# Load .env into os.environ before reading keys, mirroring server/app.py.
load_dotenv()

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")

# Web-search providers selectable through ``--web-provider``; the registry and
# the per-provider default result caps live in ``tools/web_search.py``, shared
# with ``tools/glm.py``.
WEB_PROVIDERS = web_search.WEB_PROVIDERS
DEFAULT_WEB_PROVIDER = web_search.DEFAULT_WEB_PROVIDER

# A question DeepSeek cannot answer from its training data alone, forcing it to
# rely on the live provider results we provide.
DEFAULT_PROMPT = (
    "What is the current Fed interest rate, and when was it last changed? "
    "Provide only the date of the last change and the rate value."
)


# --------------------------------------------------------------------------- #
# DeepSeek chat (requests)
# --------------------------------------------------------------------------- #
def deepseek_answer_requests(
    prompt: str,
    search_payload: dict,
    web_provider: str = DEFAULT_WEB_PROVIDER,
) -> str:
    """Ask DeepSeek to answer ``prompt`` grounded in ``search_payload``."""
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY is not set. Add it to .env first.")

    # The grounding instructions and context block are built by the shared
    # provider module, so Z.ai receives the exact same prompt (see
    # ``tools/glm.py``).
    system, user = web_search.build_grounded_messages(
        prompt, search_payload, web_provider
    )

    response = requests.post(
        DEEPSEEK_CHAT_URL,
        headers={
            "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": DEEPSEEK_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
        },
        timeout=240,
    )
    if not response.ok:
        raise RuntimeError(
            f"DeepSeek returned {response.status_code}: {response.text}"
        )
    return response.json()["choices"][0]["message"]["content"]


# --------------------------------------------------------------------------- #
# DeepSeek chat turn (the ``chat`` callable for the shared tool-call driver)
# --------------------------------------------------------------------------- #
def _post_chat(messages: list, tools=None, tool_choice=None) -> dict:
    """POST one chat turn to DeepSeek and return the assistant ``message``.

    Passed as the ``chat`` callable to ``web_search.answer_with_tool_call`` in
    ``--tool-call`` mode. Omitting ``tools`` produces a plain chat turn, which is
    how the final answer is requested after the single search is returned.
    """
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY is not set. Add it to .env first.")

    body = {"model": DEEPSEEK_MODEL, "messages": messages, "stream": False}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = tool_choice or "auto"

    response = requests.post(
        DEEPSEEK_CHAT_URL,
        headers={
            "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
            "Content-Type": "application/json",
        },
        json=body,
        timeout=240,
    )
    if not response.ok:
        raise RuntimeError(
            f"DeepSeek returned {response.status_code}: {response.text}"
        )
    return response.json()["choices"][0]["message"]



# --------------------------------------------------------------------------- #
# Approach runners (search-first vs model-driven)
# --------------------------------------------------------------------------- #
def _run_grounded_approach(
    prompt: str,
    web_provider: str,
    search_approach: str,
    max_results: int | None,
    queries,
) -> None:
    """Search with one provider implementation, then ask DeepSeek to answer.

    The search-first mode: ``web_search.run_provider_search`` prints the banner,
    sources and usage, then the results ground the answer.
    """
    search_payload = web_search.run_provider_search(
        prompt,
        web_provider=web_provider,
        approach=search_approach,
        max_results=max_results,
        queries=queries,
    )
    print(f"\nAsking DeepSeek ({DEEPSEEK_MODEL})...")
    answer = deepseek_answer_requests(prompt, search_payload, web_provider)
    print("\n--- DeepSeek answer ---")
    print(answer)


def _run_tool_call_approach(
    prompt: str,
    web_provider: str,
    search_approach: str,
    max_results: int | None,
) -> None:
    """Let DeepSeek drive a single provider search itself, then answer.

    The prompt goes straight to the model through the shared one-search driver
    (``web_search.answer_with_tool_call``), which reuses ``_post_chat`` and
    prints the per-search banner, sources and usage.
    """
    search_format.print_banner(
        f"Approach: {search_approach}-tool-call "
        f"({web_provider} {search_approach}, LLM-driven)"
    )
    print(f"\nAsking DeepSeek ({DEEPSEEK_MODEL}) with a web_search tool...")
    answer = web_search.answer_with_tool_call(
        prompt,
        _post_chat,
        web_provider=web_provider,
        approach=search_approach,
        max_results=max_results,
    )
    print("\n--- DeepSeek answer ---")
    print(answer)


def approach_requests_chat(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    max_results: int | None = None,
    queries=None,
    tool_call: bool = False,
) -> None:
    """Provider via ``requests``, then a grounded DeepSeek answer.

    With ``tool_call`` the prompt goes straight to DeepSeek, which drives the
    ``requests``-based provider search itself.
    """
    if tool_call:
        _run_tool_call_approach(prompt, web_provider, "requests", max_results)
    else:
        _run_grounded_approach(
            prompt, web_provider, "requests", max_results, queries
        )


def approach_sdk_chat(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    max_results: int | None = None,
    queries=None,
    tool_call: bool = False,
) -> None:
    """Provider via its SDK, then a grounded DeepSeek answer.

    With ``tool_call`` the prompt goes straight to DeepSeek, which drives the
    SDK-based provider search itself.
    """
    if tool_call:
        _run_tool_call_approach(prompt, web_provider, "sdk", max_results)
    else:
        _run_grounded_approach(prompt, web_provider, "sdk", max_results, queries)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test a web-search-grounded prompt against DeepSeek "
        "via Tavily, Parallel or GLM."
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
        help="Web-search provider feeding DeepSeek (default: %(default)s)",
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
    parser.add_argument(
        "--max-results",
        type=int,
        default=None,
        help="Results to request; defaults to 5 (tavily), 10 (parallel) "
        "or 5 (glm)",
    )
    parser.add_argument(
        "--queries",
        default=None,
        help="Comma-separated keyword queries, used by the parallel provider "
        "only (default: the prompt itself)",
    )
    parser.add_argument(
        "--tool-call",
        action="store_true",
        help="Let DeepSeek call the web search itself via a web_search tool: "
        "the prompt goes straight to the model, which decides what to search "
        "(default: search first, then ground the answer)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    approaches = {
        "requests-chat": approach_requests_chat,
        "sdk-chat": approach_sdk_chat,
    }
    options = {
        "web_provider": args.web_provider,
        "max_results": args.max_results,
        "queries": args.queries,
        "tool_call": args.tool_call,
    }

    approaches[args.approach](args.prompt, **options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
