#!/usr/bin/env python3
"""Web search via Tavily (an external web-search provider).

Extracted from ``tools/deepseek.py`` so the Tavily plumbing can be reused -- and
exercised on its own -- without dragging in an LLM provider.

This file is deliberately **not** called ``tavily.py``: a script at
``tools/tavily.py`` would shadow the installed ``tavily`` SDK package in
``site-packages`` once ``tools/`` lands on ``sys.path`` (the default for
``python tools/tavily.py``), which is exactly the conflict ``tools/zai.py`` had
with the ``zai`` package before it was renamed to ``tools/glm.py``.

Two search implementations are provided; ``tools/deepseek.py`` reuses them for
its grounded-answer approaches, while running this module exercises them on
their own and prints the raw results:

1. ``requests`` -- raw ``POST https://api.tavily.com/search`` with a Bearer token.
2. ``sdk``      -- the ``tavily-python`` SDK (``TavilyClient.search``).

Environment variables (see the project ``.env``):

    TAVILY_API_KEY    Tavily search API key (required).

Usage::

    python tools/tavily_search.py --approach requests --prompt "Who won Euro 2024?"
    python tools/tavily_search.py --approach sdk
"""

import argparse
import os

import requests
from dotenv import load_dotenv

# Shared result formatting, so this tool prints sources the same way as
# ``tools/parallel_search.py`` and ``tools/deepseek.py``. Running
# ``python tools/tavily_search.py`` puts ``tools/`` on ``sys.path``, so the bare
# import resolves; importing this module as ``tools.tavily_search`` needs the
# fallback below.
try:  # ``python tools/tavily_search.py``
    import common
    import providers
    import search_format
except ImportError:  # ``import tools.tavily_search``
    from tools import common
    from tools import providers
    from tools import search_format

# Load .env into os.environ before reading keys, mirroring server/app.py.
load_dotenv()

TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")
TAVILY_SEARCH_URL = "https://api.tavily.com/search"

# A question that only live web results can answer.
DEFAULT_PROMPT = common.DEFAULT_PROMPT


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _get_tavily_client():
    """Build a ``TavilyClient``, with a helpful hint if the SDK isn't installed."""
    return common.build_sdk_client(
        "tavily", "TavilyClient", "tavily-python",
        TAVILY_API_KEY, "TAVILY_API_KEY",
    )


def normalise_time_range(time_range):
    """Map a shared ``--time-range`` window to Tavily's literal, or ``None``.

    Tavily accepts the ``day``/``week``/``month``/``year`` literals directly;
    the shared ``none`` sentinel means "leave the field out".
    """
    if not time_range or time_range == "none":
        return None
    return time_range


def print_tavily_summary(search_payload: dict, max_chars: int = 600) -> None:
    """Print Tavily's own short LLM-generated answer for the query."""
    print(f"Tavily summary:\n {search_payload.get('answer', '')[:max_chars]}")


def to_sources(search_payload: dict) -> list:
    """Map Tavily results onto the shared title/date/url/text source shape.

    Tavily returns ``content``/``published_date``/``url`` and a relevance
    ``score``; the score is display-only, so it is added by ``print_sources``
    rather than included here (the grounded prompts and tool messages read only
    the canonical four keys).
    """
    return [
        {
            "title": result.get("title", ""),
            "date": result.get("published_date"),
            "url": result.get("url", ""),
            "text": result.get("content", ""),
        }
        for result in search_payload.get("results", [])
    ]


def print_sources(search_payload: dict) -> None:
    """Print each Tavily result as its own separated, numbered source block."""
    sources = to_sources(search_payload)
    for source, result in zip(sources, search_payload.get("results", [])):
        if result.get("score") is not None:
            source["note"] = f"score {result['score']}"
    search_format.print_sources(sources)


# --------------------------------------------------------------------------- #
# Tavily search (requests + SDK)
# --------------------------------------------------------------------------- #
def tavily_search_requests(
    query: str,
    max_results: int = 5,
    time_range: str | None = "week",
    topic: str | None = "news",
) -> dict:
    """Search the web with Tavily using a raw ``requests`` POST.

    Tavily's REST API is ``POST https://api.tavily.com/search`` with a Bearer
    token in the ``Authorization`` header and a JSON body. ``include_answer``
    asks Tavily to return a short LLM-generated answer alongside the raw
    results, which we pass through to the LLM for synthesis.

    ``time_range`` (``day``/``week``/``month``/``year``) filters by publication
    date and ``topic`` selects ``general``/``news``/``finance``; either may be
    ``None`` to leave the field out and use Tavily's own default. The defaults
    here (``week``/``news``) preserve the standalone CLI's historical behaviour;
    the shared ``tools/web_search.py`` path passes its own values instead.
    """
    if not TAVILY_API_KEY:
        raise RuntimeError("TAVILY_API_KEY is not set. Add it to .env first.")

    body = {
        "query": query,
        "search_depth": "basic",
        "max_results": max_results,
        "include_answer": True,
        "include_published_date": True,
    }
    if time_range:
        body["time_range"] = time_range
    if topic:
        body["topic"] = topic

    response = requests.post(
        TAVILY_SEARCH_URL,
        headers={"Authorization": f"Bearer {TAVILY_API_KEY}"},
        json=body,
        timeout=60,
    )
    if not response.ok:
        raise RuntimeError(
            f"Tavily returned {response.status_code}: {response.text}"
        )
    return response.json()


def tavily_search_sdk(
    query: str,
    max_results: int = 5,
    time_range: str | None = "week",
    topic: str | None = None,
) -> dict:
    """Search the web with Tavily using the ``tavily-python`` SDK.

    Mirrors ``tavily_search_requests``; ``time_range`` and ``topic`` may be
    ``None`` to use Tavily's defaults. The SDK path historically left ``topic``
    unset (Tavily's ``general``), so its default stays ``None``.
    """
    client = _get_tavily_client()
    # TavilyClient.search() returns a plain dict with "results"/"answer" keys.
    kwargs = {
        "query": query,
        "search_depth": "basic",  #or "advanced" +1 credit for search
        "max_results": max_results,
        "include_answer": True,
        "include_published_date": True,
    }
    if time_range:
        kwargs["time_range"] = time_range
    if topic:
        kwargs["topic"] = topic
    return client.search(**kwargs)


def search(
    query: str,
    approach: str = "requests",
    max_results: int = 5,
    time_range: str | None = "week",
    topic: str | None = None,
) -> dict:
    """Dispatch to the ``"requests"`` or ``"sdk"`` Tavily implementation.

    An explicit ``topic`` is forwarded as-is; when it is ``None`` the requests
    path keeps its historical ``news`` default while the SDK path stays on
    Tavily's ``general`` default.
    """
    if approach == "requests":
        return tavily_search_requests(
            query,
            max_results=max_results,
            time_range=time_range,
            topic="news" if topic is None else topic,
        )
    if approach == "sdk":
        return tavily_search_sdk(
            query, max_results=max_results, time_range=time_range, topic=topic
        )
    raise ValueError(f"Unknown approach: {approach!r} (use 'requests' or 'sdk')")


# --------------------------------------------------------------------------- #
# Provider (the provider-agnostic interface used by tools/web_search.py)
# --------------------------------------------------------------------------- #
class TavilyProvider(providers.WebSearchProvider):
    """Tavily behind the shared ``WebSearchProvider`` interface.

    Tavily is the only provider that returns an LLM-generated ``answer`` (used
    both as a console summary and as extra grounding context) and the only one
    with a relevance ``score``; both are surfaced here.
    """

    name = "tavily"
    default_max_results = 5

    def search(
        self,
        prompt: str,
        *,
        approach: str = "requests",
        max_results: int | None = None,
        queries=None,
        time_range: str | None = None,
        topic: str | None = None,
        mode: str | None = None,
        after_date: str | None = None,
        live: bool = False,
        location: str | None = None,
    ) -> dict:
        """Search Tavily with the prompt as the plain query (queries ignored)."""
        return search(
            prompt,
            approach=approach,
            max_results=(
                max_results if max_results is not None else self.default_max_results
            ),
            time_range=normalise_time_range(time_range),
            topic=topic,
        )

    def to_sources(self, payload: dict) -> list:
        return to_sources(payload)

    def summary(self, payload: dict, max_chars: int = 600) -> None:
        print_tavily_summary(payload, max_chars)

    def describe(
        self,
        *,
        time_range: str | None = None,
        topic: str | None = None,
        mode: str | None = None,
        after_date: str | None = None,
        live: bool = False,
    ) -> str:
        if time_range:
            return f"Time range: {time_range!r}, topic: {topic!r}"
        return ""

    def answer_text(self, payload: dict):
        return payload.get("answer") or None

    def grounded_summary_text(self, payload: dict) -> str:
        return f"Tavily's own summary: {payload.get('answer', '')}\n\n"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run_search(
    query: str,
    approach: str = "requests",
    max_results: int = 5,
    time_range: str | None = "week",
    topic: str | None = None,
) -> None:
    """Search Tavily and print the raw results (no LLM step)."""
    search_format.print_banner(
        f"Approach: {approach}-search (Tavily {approach}, raw results)"
    )

    print(f"\nSearching Tavily ({approach}) for:\n {query!r}")
    print(f"Time range: {time_range!r}, topic: {topic!r}")
    search_payload = search(
        query,
        approach=approach,
        max_results=max_results,
        time_range=time_range,
        topic=topic,
    )
    print_tavily_summary(search_payload)
    print("\n--- Sources ---")
    print_sources(search_payload)


# Filters accepted by ``--time-range``; ``none`` leaves Tavily's field unset.
TIME_RANGE_CHOICES = ("none", "day", "week", "month", "year")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search the web with Tavily (requests or the tavily-python SDK)."
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Query to search for (default: %(default)r)",
    )
    parser.add_argument(
        "--approach",
        choices=["requests", "sdk"],
        default="requests",
        help="Tavily implementation to exercise (default: %(default)s)",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=5,
        help="Maximum number of results to request (default: %(default)s)",
    )
    parser.add_argument(
        "--time-range",
        choices=list(TIME_RANGE_CHOICES),
        default="week",
        help="Only pages published within this window; 'none' disables the "
        "filter (default: %(default)s)",
    )
    parser.add_argument(
        "--topic",
        choices=["general", "news", "finance"],
        default=None,
        help="Tavily topic; requests defaults to 'news', sdk to 'general' "
        "(default: %(default)s)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    time_range = None if args.time_range == "none" else args.time_range
    print()
    run_search(
        args.prompt,
        approach=args.approach,
        max_results=args.max_results,
        time_range=time_range,
        topic=args.topic,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

