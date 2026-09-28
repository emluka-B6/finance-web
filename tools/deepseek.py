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

    # Raw provider results only, without DeepSeek:
    python tools/tavily_search.py --approach sdk
    python tools/parallel_search.py --approach sdk
    python tools/glm_search.py --approach sdk
"""

import argparse
import os

import requests
from dotenv import load_dotenv

# The provider registry, normalisation and console output live in their own
# module so they can be reused -- and run on their own -- without this DeepSeek
# wrapper, and so ``tools/glm.py`` grounds Z.ai through the same code. Running
# ``python tools/deepseek.py`` puts ``tools/`` on ``sys.path``, so the bare
# import resolves; importing this module as ``tools.deepseek`` from the project
# root needs the fallback below.
try:  # ``python tools/deepseek.py``
    import web_search
except ImportError:  # ``import tools.deepseek``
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
# Grounded chat approaches (provider-agnostic)
# --------------------------------------------------------------------------- #
def _run_approach(
    prompt: str,
    web_provider: str,
    search_approach: str,
    max_results: int | None,
    queries,
) -> None:
    """Search with one provider implementation, then ask DeepSeek to answer.

    ``search_approach`` is the provider-local implementation (``"requests"`` or
    ``"sdk"``). The banner and the source/usage printing are shared with
    ``tools/glm.py`` (``web_search.run_provider_search``).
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


def approach_requests_chat(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    max_results: int | None = None,
    queries=None,
) -> None:
    """Provider via ``requests``, then a grounded DeepSeek answer."""
    _run_approach(prompt, web_provider, "requests", max_results, queries)


def approach_sdk_chat(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    max_results: int | None = None,
    queries=None,
) -> None:
    """Provider via its SDK, then a grounded DeepSeek answer."""
    _run_approach(prompt, web_provider, "sdk", max_results, queries)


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
    }

    approaches[args.approach](args.prompt, **options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
