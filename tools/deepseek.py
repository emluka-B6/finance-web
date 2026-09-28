#!/usr/bin/env python3
"""Test a web-search-grounded prompt against DeepSeek via Tavily, Parallel or GLM.

DeepSeek's API has no built-in web-search tool, so live results are pulled from
an external web-search provider and passed to DeepSeek as context. Three
providers are supported and selected with ``--web-provider``:

* ``tavily``   -- ``tools/tavily_search.py``; returns results plus a short
  LLM-generated ``answer``.
* ``parallel`` -- ``tools/parallel_search.py``; returns relevance-ranked
  ``excerpts`` but no answer, so only the raw results feed DeepSeek.
* ``glm``      -- ``tools/glm_search.py``; Z.ai's standalone Web Search API
  returns raw ``content`` but no answer, so only the raw results feed DeepSeek.

Two approaches are demonstrated, differing only in how the provider is called
(``requests`` vs its SDK, both imported from the provider module); both finish
with a grounded DeepSeek answer:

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

# Provider search lives in its own module so it can be reused, and run on its
# own, without this DeepSeek wrapper. Running ``python tools/deepseek.py`` puts
# ``tools/`` on ``sys.path``, so the bare imports resolve; importing this module
# as ``tools.deepseek`` from the project root needs the fallback below.
try:  # ``python tools/deepseek.py``
    import glm_search
    import parallel_search
    import search_format
    import tavily_search
except ImportError:  # ``import tools.deepseek``
    from tools import glm_search
    from tools import parallel_search
    from tools import search_format
    from tools import tavily_search

# Load .env into os.environ before reading keys, mirroring server/app.py.
load_dotenv()

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")

# Web-search providers selectable through ``--web-provider``, with their default
# result caps (Tavily defaults to 5, Parallel to 10, Z.ai to 5).
WEB_PROVIDERS = ("tavily", "parallel", "glm")
DEFAULT_WEB_PROVIDER = "tavily"
PROVIDER_DEFAULT_MAX_RESULTS = {
    "tavily": 5,
    "parallel": 10,
    "glm": glm_search.DEFAULT_MAX_RESULTS,
}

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
    ``excerpts``/``publish_date``; Z.ai returns ``content``/``link``/
    ``publish_date``. Only Tavily has a short answer.
    """
    if web_provider == "parallel":
        return {
            "title": result.get("title", ""),
            "url": result.get("url", ""),
            "date": result.get("publish_date"),
            "text": _join_excerpts(result),
        }
    if web_provider == "glm":
        return {
            "title": result.get("title", ""),
            "url": result.get("link", ""),
            "date": result.get("publish_date"),
            "text": result.get("content", ""),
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
    """Normalise every result in ``search_payload`` for provider-agnostic use.

    Tavily and Parallel list their results under ``results``; Z.ai's standalone
    Web Search API uses ``search_result`` instead.
    """
    key = "search_result" if web_provider == "glm" else "results"
    return [
        _normalise_result(result, web_provider)
        for result in search_payload.get(key, [])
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
    ``objective`` and, unless ``queries`` is given, the sole keyword query;
    Tavily and Z.ai (GLM) take the prompt as their plain query.
    """
    if web_provider not in WEB_PROVIDERS:
        raise ValueError(
            f"Unknown web provider: {web_provider!r} "
            "(use 'tavily', 'parallel' or 'glm')"
        )
    if max_results is None:
        max_results = PROVIDER_DEFAULT_MAX_RESULTS[web_provider]
    if web_provider == "tavily":
        return tavily_search.search(
            prompt, approach=approach, max_results=max_results
        )
    if web_provider == "glm":
        return glm_search.search(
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
    """Print the provider's own short summary, if it returns one.

    Only Tavily returns an LLM-generated ``answer``. Parallel and Z.ai have no
    answer field: Parallel's billed ``usage`` and validation ``warnings`` are
    provider metadata printed after the source list instead (see
    ``print_web_usage``), while Z.ai returns only raw results.
    """
    if web_provider == "tavily":
        print(f"Tavily summary:\n {search_payload.get('answer', '')[:max_chars]}")


def print_web_usage(
    search_payload: dict, web_provider: str = DEFAULT_WEB_PROVIDER
) -> None:
    """Print provider metadata/billing, if the provider reports any.

    Only Parallel reports billed ``usage``/``warnings``; Tavily and Z.ai report
    none.
    """
    if web_provider == "parallel":
        parallel_search.print_usage(search_payload)


def print_web_results_detail(
    search_payload: dict, web_provider: str = DEFAULT_WEB_PROVIDER
) -> None:
    """Print a numbered date/title/url block for every result found.

    The source content is deliberately left out: it is sent to DeepSeek as
    context, not dumped to the console. Run the provider modules directly to
    inspect the raw results and their content.
    """
    search_format.print_sources(
        _normalise_results(search_payload, web_provider), include_text=False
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

    # Build a compact context block from the provider's normalised results.
    results = _normalise_results(search_payload, web_provider)
    context = "\n\n".join(
        f"[{i + 1}] {r['title']}\n{r['url']}\n{r['text']}"
        for i, r in enumerate(results)
    )
    # Only Tavily returns a short LLM-generated answer; Parallel returns
    # excerpts and Z.ai returns raw content, neither with an answer.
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
    ``"sdk"``).
    """
    print("=" * 70)
    print(f"Approach: {search_approach}-chat ({web_provider} {search_approach})")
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

    print_web_results_detail(search_payload, web_provider)
    print_web_usage(search_payload, web_provider)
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
