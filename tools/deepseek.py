#!/usr/bin/env python3
"""Test a web-search-grounded prompt against DeepSeek via Tavily or Parallel.

DeepSeek's API has no built-in web-search tool, so live results are pulled from
an external web-search provider and passed to DeepSeek as context. Two providers
are supported and selected with ``--web-provider``:

* ``tavily``   -- ``tools/tavily_search.py``; returns results plus a short
  LLM-generated ``answer``.
* ``parallel`` -- ``tools/parallel_search.py``; returns relevance-ranked
  ``excerpts`` but no answer, so only the raw results feed DeepSeek.

Four approaches are demonstrated, crossing two dimensions -- the provider's
search implementation (``requests`` vs its SDK, both imported from the provider
module) and the surface (full grounded answer vs raw search results):

1. ``requests-chat``   -- provider via ``requests``, then a grounded DeepSeek answer.
2. ``requests-search`` -- provider via ``requests``, raw results only (no LLM).
3. ``sdk-chat``        -- provider via its SDK, then a grounded DeepSeek answer.
4. ``sdk-search``      -- provider via its SDK, raw results only (no LLM).

DeepSeek chat stays on ``requests`` in every approach because DeepSeek ships no
official Python SDK (its API is OpenAI-compatible).

Environment variables (see the project ``.env``):

    TAVILY_API_KEY    Tavily search API key (needed for ``--web-provider tavily``).
    PARALLEL_API_KEY  Parallel search API key (needed for ``--web-provider parallel``).
    DEEPSEEK_API_KEY  DeepSeek API key.
    DEEPSEEK_MODEL    Model name (default: ``deepseek-flash``).

Usage::

    python tools/deepseek.py --approach requests-chat --prompt "Who won Euro 2024?"
    python tools/deepseek.py --web-provider parallel --approach sdk-search

    # Raw provider results only, without DeepSeek:
    python tools/tavily_search.py --approach sdk
    python tools/parallel_search.py --approach sdk
"""

import argparse
import os

import requests
from dotenv import load_dotenv

# Provider search lives in its own module so it can be reused, and run on its
# own, without this DeepSeek wrapper. Running ``python tools/deepseek.py`` puts
# ``tools/`` on ``sys.path``, so the bare imports resolve; importing this module
# as ``tools.deepseek`` from the project root needs the fallback below.
try:  # ``python tools/deepseek.py``
    import parallel_search
    import tavily_search
except ImportError:  # ``import tools.deepseek``
    from tools import parallel_search
    from tools import tavily_search

# Load .env into os.environ before reading keys, mirroring server/app.py.
load_dotenv()

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")

# Web-search providers selectable through ``--web-provider``, with their default
# result caps (Tavily defaults to 5, Parallel to 10).
WEB_PROVIDERS = ("tavily", "parallel")
DEFAULT_WEB_PROVIDER = "tavily"
PROVIDER_DEFAULT_MAX_RESULTS = {"tavily": 5, "parallel": 10}

# A question DeepSeek cannot answer from its training data alone, forcing it to
# rely on the live provider results we provide.
DEFAULT_PROMPT = (
    "What is the current Fed interest rate, and when was it last changed? "
    "Provide only the date of the last change and the rate value."
)


# --------------------------------------------------------------------------- #
# Web-search provider abstraction
# --------------------------------------------------------------------------- #
def _join_excerpts(result: dict) -> str:
    """Join a Parallel result's ``excerpts`` list into a single line."""
    excerpts = result.get("excerpts") or []
    return " ... ".join(str(excerpt).replace("\n", " ") for excerpt in excerpts)


def _normalise_result(result: dict, web_provider: str = DEFAULT_WEB_PROVIDER) -> dict:
    """Map a provider result onto common title/url/date/text keys.

    Tavily returns ``content``/``published_date``; Parallel returns
    ``excerpts``/``publish_date`` and has no short answer.
    """
    if web_provider == "parallel":
        return {
            "title": result.get("title", ""),
            "url": result.get("url", ""),
            "date": result.get("publish_date"),
            "text": _join_excerpts(result),
        }
    return {
        "title": result.get("title", ""),
        "url": result.get("url", ""),
        "date": result.get("published_date"),
        "text": result.get("content", ""),
    }


def _normalise_results(
    search_payload: dict, web_provider: str = DEFAULT_WEB_PROVIDER
) -> list:
    """Normalise every result in ``search_payload`` for provider-agnostic use."""
    return [
        _normalise_result(result, web_provider)
        for result in search_payload.get("results", [])
    ]


def _normalise_queries(search_queries) -> list:
    """Accept a list or a comma-separated string of keyword queries."""
    if not search_queries:
        return []
    if isinstance(search_queries, str):
        search_queries = search_queries.split(",")
    return [str(query).strip() for query in search_queries if str(query).strip()]


def search_web(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    approach: str = "requests",
    max_results: int | None = None,
    queries=None,
) -> dict:
    """Search with the selected provider and return its native payload.

    ``approach`` is the provider-local implementation (``"requests"`` or
    ``"sdk"``). Parallel is objective-first, so the prompt becomes the
    ``objective`` and, unless ``queries`` is given, the sole keyword query.
    """
    if web_provider not in WEB_PROVIDERS:
        raise ValueError(
            f"Unknown web provider: {web_provider!r} (use 'tavily' or 'parallel')"
        )
    if max_results is None:
        max_results = PROVIDER_DEFAULT_MAX_RESULTS[web_provider]
    if web_provider == "tavily":
        return tavily_search.search(
            prompt, approach=approach, max_results=max_results
        )
    return parallel_search.search(
        prompt,
        search_queries=_normalise_queries(queries) or [prompt],
        approach=approach,
        max_results=max_results,
    )


def print_web_summary(
    search_payload: dict,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    max_chars: int = 600,
) -> None:
    """Print the provider's own summary/details, if it returns any.

    Tavily returns an LLM-generated ``answer``; Parallel has no answer field and
    instead reports billed ``usage`` and validation ``warnings``.
    """
    if web_provider == "tavily":
        print(f"Tavily summary:\n {search_payload.get('answer', '')[:max_chars]}")
    elif web_provider == "parallel":
        parallel_search.print_usage(search_payload)


def print_web_results_detail(
    search_payload: dict, web_provider: str = DEFAULT_WEB_PROVIDER
) -> None:
    """Print a compact date/title/url line for every result found."""
    results = search_payload.get("results", [])
    print(f"Sources found:\n {len(results)}")
    for normalised in _normalise_results(search_payload, web_provider):
        print(
            f'date: {normalised["date"]}, title: {normalised["title"]}, '
            f'\n                  url: {normalised["url"]}'
        )


def print_web_sources(
    search_payload: dict,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    max_chars: int = 600,
) -> None:
    """Print results as numbered title/url/text entries."""
    for i, normalised in enumerate(
        _normalise_results(search_payload, web_provider), 1
    ):
        print(f"[{i}] {normalised['title']}")
        print(f"    {normalised['url']}")
        print(f"    {normalised['text'][:max_chars]}")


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

    # Build a compact context block from the provider's normalised results.
    results = _normalise_results(search_payload, web_provider)
    context = "\n\n".join(
        f"[{i + 1}] {r['title']}\n{r['url']}\n{r['text']}"
        for i, r in enumerate(results)
    )
    # Only Tavily returns a short LLM-generated answer; Parallel returns excerpts.
    provider_summary = ""
    if web_provider == "tavily":
        provider_summary = (
            f"Tavily's own summary: {search_payload.get('answer', '')}\n\n"
        )

    system = (
        "You are a helpful assistant. Answer the user's question using ONLY the "
        "web search results provided below. Cite sources by their [number] when "
        "you use them. If the results do not contain the answer, say so."
    )
    user = (
        f"Question: {prompt}\n\n"
        f"{provider_summary}"
        f"Web search results:\n{context}"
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
# Comparison approaches (provider-agnostic)
# --------------------------------------------------------------------------- #
def _run_approach(
    prompt: str,
    web_provider: str,
    search_approach: str,
    max_results: int | None,
    queries,
    with_chat: bool,
) -> None:
    """Run one search surface for the selected provider.

    ``search_approach`` is the provider-local implementation (``"requests"`` or
    ``"sdk"``) and ``with_chat`` picks the surface: a full grounded DeepSeek
    answer, or the raw provider results only.
    """
    surface = "chat" if with_chat else "search"
    print("=" * 70)
    print(
        f"Approach: {search_approach}-{surface} "
        f"({web_provider} {search_approach})"
    )
    print("=" * 70)

    print(f"\nSearching {web_provider} ({search_approach}) for:\n {prompt!r}")
    search_payload = search_web(
        prompt,
        web_provider=web_provider,
        approach=search_approach,
        max_results=max_results,
        queries=queries,
    )
    print_web_summary(search_payload, web_provider)

    if not with_chat:
        print("\n--- Sources ---")
        print_web_sources(search_payload, web_provider)
        return

    print_web_results_detail(search_payload, web_provider)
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
    """``requests`` search, then a grounded DeepSeek answer via requests."""
    _run_approach(
        prompt, web_provider, "requests", max_results, queries, with_chat=True
    )


def approach_requests_search(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    max_results: int | None = None,
    queries=None,
) -> None:
    """``requests`` search, printing raw results (no LLM answer)."""
    _run_approach(
        prompt, web_provider, "requests", max_results, queries, with_chat=False
    )


def approach_sdk_chat(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    max_results: int | None = None,
    queries=None,
) -> None:
    """SDK search, then a grounded DeepSeek answer via requests."""
    _run_approach(
        prompt, web_provider, "sdk", max_results, queries, with_chat=True
    )


def approach_sdk_search(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    max_results: int | None = None,
    queries=None,
) -> None:
    """SDK search, printing raw results (no LLM answer)."""
    _run_approach(
        prompt, web_provider, "sdk", max_results, queries, with_chat=False
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test a web-search-grounded prompt against DeepSeek "
        "via Tavily or Parallel."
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
            "requests-search",
            "sdk-chat",
            "sdk-search",
            "all",
        ],
        default="all",
        help="Which implementation to exercise (default: %(default)s)",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=None,
        help="Results to request; defaults to 5 (tavily) or 10 (parallel)",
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
        "requests-search": approach_requests_search,
        "sdk-chat": approach_sdk_chat,
        "sdk-search": approach_sdk_search,
    }
    options = {
        "web_provider": args.web_provider,
        "max_results": args.max_results,
        "queries": args.queries,
    }

    if args.approach == "all":
        for fn in approaches.values():
            print()
            fn(args.prompt, **options)
    else:
        approaches[args.approach](args.prompt, **options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
