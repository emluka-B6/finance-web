#!/usr/bin/env python3
"""Web search via Parallel (Parallel Web Systems' Search API).

Mirrors ``tools/tavily_search.py`` for a second provider, so both can be queried
and compared with the same shapes. Parallel is objective-first: you send an
``objective`` (the question) plus short keyword ``search_queries`` and it returns
relevance-ranked excerpts already compressed for an LLM. There is no Tavily-style
"answer" field -- the excerpts are what you feed to a model.

This file is deliberately **not** called ``parallel.py``: the official SDK ships
as the ``parallel`` module (``pip install parallel-web``), so ``tools/parallel.py``
would shadow it once ``tools/`` lands on ``sys.path`` -- the same conflict that
``tools/tavily_search.py`` and ``tools/glm.py`` avoid.

Latest news: the Search API limits results by publication date through
``advanced_settings.source_policy.after_date`` (``--news`` / ``--after-date``
below) and can skip cached index content for fresher pages through
``advanced_settings.fetch_policy`` (``--live``).

Two search implementations are provided; ``tools/deepseek.py`` reuses them for
its grounded-answer approaches, while running this module exercises them on
their own and prints the raw results:

1. ``requests`` -- raw ``POST https://api.parallel.ai/v1/search`` (``x-api-key``).
2. ``sdk``      -- the ``parallel-web`` SDK (``from parallel import Parallel``).

Environment variables (see the project ``.env``):

    PARALLEL_API_KEY    Parallel API key (required).

Usage::

    python tools/parallel_search.py --approach requests
    python tools/parallel_search.py --approach sdk --mode advanced
    python tools/parallel_search.py --approach requests --news 3 --live
"""

import argparse
import datetime

if __package__ in (None, ""):  # Support ``python tools/parallel_search.py``.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Shared result formatting, so this tool prints sources the same way as
# ``tools/tavily_search.py`` and ``tools/deepseek.py``.
from tools import common, providers, search_format
from tools.models import SearchOptions

PARALLEL_SEARCH_URL = "https://api.parallel.ai/v1/search"

# Search modes, ordered by latency and cost. "fast" (~700ms) is Parallel's
# recommendation for most agents; the API defaults to "advanced" when omitted.
PARALLEL_MODES = ("turbo", "fast", "basic", "advanced")
DEFAULT_MODE = "fast"

# Public Search modes cap results at 20 (the API default is 10).
DEFAULT_MAX_RESULTS = 10
MAX_RESULTS_CAP = 20

# Freshness knobs: ``after_date`` filters by publication date; fetch_policy's
# minimum ``max_age_seconds`` is 600 (10 minutes), so anything fresher means a
# live fetch instead of cached index content.
DEFAULT_NEWS_DAYS = 7
LIVE_MAX_AGE_SECONDS = 600

# The same question the other tools ask, so providers can be compared directly.
DEFAULT_OBJECTIVE = common.DEFAULT_PROMPT
DEFAULT_SEARCH_QUERIES = [
    "Fed interest rate",
    "federal funds rate change",
    "latest FOMC decision",
]


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _get_parallel_client():
    """Build a ``Parallel`` client, with a hint if the SDK isn't installed."""
    return common.build_sdk_client(
        "parallel", "Parallel", "parallel-web",
        common.environment_value("PARALLEL_API_KEY"), "PARALLEL_API_KEY",
    )


def news_after_date(days: int = DEFAULT_NEWS_DAYS) -> str:
    """RFC 3339 ``YYYY-MM-DD`` date ``days`` back, for latest-news filtering."""
    return (datetime.date.today() - datetime.timedelta(days=days)).isoformat()


# Shared ``--time-range`` windows mapped to day counts; Parallel has only a
# lower bound (``source_policy.after_date``), so a window becomes "N days ago".
TIME_RANGE_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}


def time_range_after_date(time_range):
    """Convert a shared recency window into an ``after_date`` (or ``None``)."""
    days = TIME_RANGE_DAYS.get(time_range or "")
    if days is None:
        return None
    return news_after_date(days)


def normalise_queries(search_queries) -> list:
    """Accept a list or a comma-separated string of keyword queries.

    Public because ``tools/web_search.py`` reuses it for its provider-agnostic
    query handling instead of keeping a second copy.
    """
    if not search_queries:
        return []
    if isinstance(search_queries, str):
        search_queries = search_queries.split(",")
    return [str(query).strip() for query in search_queries if str(query).strip()]


def build_advanced_settings(
    max_results: int = DEFAULT_MAX_RESULTS,
    after_date: str | None = None,
    location: str | None = None,
    live: bool = False,
) -> dict:
    """Assemble the ``advanced_settings`` object from the individual knobs."""
    settings: dict = {}
    if max_results:
        settings["max_results"] = max_results
    if after_date:
        # Search-API-only freshness filter (earliest publication date).
        settings["source_policy"] = {"after_date": after_date}
        # before_date — only sources published before a given date.
        # allowed_domains — restrict results to specified domains.
        # blocked_domains — exclude specified domains.
    if live:
        # Anything younger than the minimum age forces a live page fetch, otherwise cached page
        settings["fetch_policy"] = {"max_age_seconds": LIVE_MAX_AGE_SECONDS}
        # max_chars_total  → how much fetched content to process
    if location:
        settings["location"] = location
    return settings


def build_payload(
    objective: str | None = None,
    search_queries = None,
    mode: str = DEFAULT_MODE,
    max_results: int = DEFAULT_MAX_RESULTS,
    after_date: str | None = None,
    location: str | None = None,
    live: bool = False,
) -> dict:
    """Build the JSON body for ``POST /v1/search`` (also the SDK kwargs)."""
    payload: dict = {
        "search_queries": normalise_queries(search_queries)
        or DEFAULT_SEARCH_QUERIES,
    }
    if objective:
        payload["objective"] = objective
    if mode:
        payload["mode"] = mode
    advanced_settings = build_advanced_settings(
        max_results=max_results,
        after_date=after_date,
        location=location,
        live=live,
    )
    # payload["session_id"] #for reuse if multiple similar calles
    # payload["client_model"] #to optimize output for llm
    if advanced_settings:
        payload["advanced_settings"] = advanced_settings
    return payload


def excerpt_text(result: dict) -> str:
    """Join a result's ``excerpts`` list into a single line.

    Public because ``tools/web_search.py`` reuses it when normalising Parallel
    results instead of keeping a second copy.
    """
    excerpts = result.get("excerpts") or []
    return " ... ".join(str(excerpt).replace("\n", " ") for excerpt in excerpts)


def print_sources(search_payload: dict, max_content: int = 600) -> None:
    """Print each Parallel result as its own separated, numbered source block."""
    search_format.print_sources(to_sources(search_payload), max_chars=max_content)


def to_sources(search_payload: dict) -> list:
    """Map Parallel results onto the shared title/date/url/text source shape.

    Parallel returns relevance-ranked ``excerpts`` rather than a single content
    blob, so ``excerpt_text`` joins them; its date key is ``publish_date``.
    """
    return [
        {
            "title": result.get("title", ""),
            "date": result.get("publish_date"),
            "url": result.get("url", ""),
            "text": excerpt_text(result),
        }
        for result in search_payload.get("results", [])
    ]


def _format_usage_entry(entry) -> str:
    """Render one usage/warning entry as ``key=value`` pairs instead of a dict."""
    if isinstance(entry, dict):
        return ", ".join(f"{key}={value}" for key, value in entry.items())
    return str(entry)


def print_usage(search_payload: dict) -> None:
    """Print input-validation warnings and the billed usage entries, if any.

    Parallel bills per SKU, so ``usage`` is a list like
    ``[{"name": "sku_search", "count": 1}]``; printing it as ``name=...,
    count=...`` lines makes clear what the numbers are.
    """
    warnings = search_payload.get("warnings")
    if warnings:
        if isinstance(warnings, dict):
            warnings = [warnings]
        print("\n--- Warnings (input validation) ---")
        for warning in warnings:
            print(f" {_format_usage_entry(warning)}")
    usage = search_payload.get("usage")
    if usage:
        if isinstance(usage, dict):
            usage = [usage]
        print("\n--- Usage (billed) ---")
        for entry in usage:
            print(f" {_format_usage_entry(entry)}")


# --------------------------------------------------------------------------- #
# Parallel search (requests + SDK)
# --------------------------------------------------------------------------- #
def parallel_search_requests(
    objective: str | None = None,
    search_queries=None,
    mode: str = DEFAULT_MODE,
    max_results: int = DEFAULT_MAX_RESULTS,
    after_date: str | None = None,
    location: str | None = None,
    live: bool = False,
) -> dict:
    """Search the web with Parallel using a raw ``requests`` POST.

    Parallel's REST API is ``POST https://api.parallel.ai/v1/search`` with the
    key in the ``x-api-key`` header and the objective/queries in the JSON body.
    The timeout is generous because ``advanced`` mode plus a live fetch can take
    close to a minute.
    """
    api_key = common.environment_value("PARALLEL_API_KEY")
    if not api_key:
        raise RuntimeError("PARALLEL_API_KEY is not set. Add it to .env first.")

    return common.post_json(
        PARALLEL_SEARCH_URL,
        headers={
            "x-api-key": api_key,
            "Content-Type": "application/json",
        },
        body=build_payload(
            objective=objective,
            search_queries=search_queries,
            mode=mode,
            max_results=max_results,
            after_date=after_date,
            location=location,
            live=live,
        ),
        timeout=120,
        name="Parallel",
    )


def parallel_search_sdk(
    objective: str | None = None,
    search_queries=None,
    mode: str = DEFAULT_MODE,
    max_results: int = DEFAULT_MAX_RESULTS,
    after_date: str | None = None,
    location: str | None = None,
    live: bool = False,
) -> dict:
    """Search the web with Parallel using the ``parallel-web`` SDK."""
    client = _get_parallel_client()
    # The SDK mirrors the REST body one-for-one, so the payload doubles as kwargs.
    result = client.search(
        **build_payload(
            objective=objective,
            search_queries=search_queries,
            mode=mode,
            max_results=max_results,
            after_date=after_date,
            location=location,
            live=live,
        )
    )
    # SDK responses are Pydantic models; the requests path returns plain dicts.
    if hasattr(result, "model_dump"):
        return result.model_dump()
    return result


def search(
    objective: str | None = None,
    search_queries=None,
    approach: str = "requests",
    mode: str = DEFAULT_MODE,
    max_results: int = DEFAULT_MAX_RESULTS,
    after_date: str | None = None,
    location: str | None = None,
    live: bool = False,
) -> dict:
    """Dispatch to the ``"requests"`` or ``"sdk"`` Parallel implementation."""
    options = dict(
        mode=mode,
        max_results=max_results,
        after_date=after_date,
        location=location,
        live=live,
    )
    if approach == "requests":
        return parallel_search_requests(objective, search_queries, **options)
    if approach == "sdk":
        return parallel_search_sdk(objective, search_queries, **options)
    raise common.unknown_approach(approach)


# --------------------------------------------------------------------------- #
# Provider (the provider-agnostic interface used by tools/web_search.py)
# --------------------------------------------------------------------------- #
class ParallelProvider(providers.WebSearchProvider):
    """Parallel behind the shared ``WebSearchProvider`` interface.

    Parallel is objective-first (the prompt is the ``objective``) and accepts
    more knobs than the others (``queries``, ``mode``, ``after_date``, ``live``,
    ``location``); it is also the only provider that reports billed ``usage``.
    """

    name = "parallel"
    label = "Parallel"
    default_max_results = 10

    def search(
        self,
        prompt: str,
        *,
        approach: str = "requests",
        options: SearchOptions | None = None,
    ) -> dict:
        """Search Parallel; ``time_range`` becomes an ``after_date`` lower bound."""
        options = options or SearchOptions()
        return search(
            prompt,
            search_queries=normalise_queries(options.queries) or [prompt],
            approach=approach,
            mode=options.mode or DEFAULT_MODE,
            max_results=(
                options.max_results
                if options.max_results is not None
                else self.default_max_results
            ),
            after_date=(
                options.after_date or time_range_after_date(options.time_range)
            ),
            location=options.location,
            live=options.live,
        )

    def to_sources(self, payload: dict) -> list:
        return to_sources(payload)

    def usage(self, payload: dict) -> None:
        print_usage(payload)

    def describe(self, *, options: SearchOptions | None = None) -> str:
        options = options or SearchOptions()
        effective_after_date = options.after_date or time_range_after_date(
            options.time_range
        )
        return (
            f"Parallel mode: {options.mode or DEFAULT_MODE}, "
            f"time_range: {options.time_range!r}, "
            f"after_date: {effective_after_date!r}, "
            f"live: {options.live}"
        )

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--mode",
            choices=list(PARALLEL_MODES),
            default=None,
            help="Parallel search mode (default: parallel's own 'fast')",
        )
        parser.add_argument(
            "--news",
            type=int,
            nargs="?",
            const=DEFAULT_NEWS_DAYS,
            default=None,
            metavar="DAYS",
            help="Parallel only: keep results published in the last DAYS days",
        )
        parser.add_argument(
            "--after-date",
            default=None,
            metavar="YYYY-MM-DD",
            help="Parallel only: earliest publication date; overrides --news and "
            "--time-range",
        )
        parser.add_argument(
            "--live",
            action="store_true",
            help="Parallel only: skip cached index content (fresher but slower)",
        )
        parser.add_argument(
            "--location",
            default=None,
            metavar="CC",
            help="Parallel only: ISO 3166-1 alpha-2 country code for geo-targeted "
            "results, e.g. 'us', 'pl', 'gb'",
        )

    def option_values(self, args) -> dict:
        """Resolve ``--news``/``--after-date`` into a single ``after_date``.

        An explicit ``--after-date`` wins over ``--news`` (a day-count lower
        bound), mirroring the standalone CLI's ``main``.
        """
        after_date = args.after_date
        if after_date is None and getattr(args, "news", None) is not None:
            after_date = news_after_date(args.news)
        return {
            "mode": args.mode,
            "after_date": after_date,
            "live": args.live,
            "location": args.location,
        }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run_search(
    objective: str | None = None,
    search_queries=None,
    approach: str = "requests",
    mode: str = DEFAULT_MODE,
    max_results: int = DEFAULT_MAX_RESULTS,
    after_date: str | None = None,
    location: str | None = None,
    live: bool = False,
) -> None:
    """Search Parallel and print the raw results (no LLM step)."""
    search_format.print_banner(
        f"Approach: {approach}-search (Parallel {approach}, raw results)"
    )

    print(f"\nSearching Parallel ({approach}, mode={mode}) for:\n {objective!r}")
    queries = normalise_queries(search_queries) or DEFAULT_SEARCH_QUERIES
    print(f"Queries: {', '.join(queries)}")
    if after_date:
        print(f"Published after: {after_date}")
    if live:
        print(f"Live fetch: enabled (max_age_seconds={LIVE_MAX_AGE_SECONDS})")
    if location:
        print(f"Location: {location}")

    search_payload = search(
        objective,
        search_queries=search_queries,
        approach=approach,
        mode=mode,
        max_results=max_results,
        after_date=after_date,
        location=location,
        live=live,
    )
    print("\n--- Sources ---")
    print_sources(search_payload)
    print_usage(search_payload)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search the web with Parallel (requests or the parallel-web SDK)."
    )
    parser.add_argument(
        "--objective",
        "--prompt",
        dest="objective",
        default=DEFAULT_OBJECTIVE,
        help="Natural-language goal driving the search (default: %(default)r)",
    )
    parser.add_argument(
        "--queries",
        default=", ".join(DEFAULT_SEARCH_QUERIES),
        help="Comma-separated keyword queries, 3-6 words each (default: %(default)r)",
    )
    parser.add_argument(
        "--approach",
        choices=list(common.SEARCH_APPROACHES),
        default="requests",
        help="Parallel implementation to exercise (default: %(default)s)",
    )
    parser.add_argument(
        "--mode",
        choices=list(PARALLEL_MODES),
        default=DEFAULT_MODE,
        help="Search mode preset, lowest latency first (default: %(default)s)",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=DEFAULT_MAX_RESULTS,
        help=f"Upper bound on results, API cap {MAX_RESULTS_CAP} "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--news",
        type=int,
        nargs="?",
        const=DEFAULT_NEWS_DAYS,
        default=None,
        metavar="DAYS",
        help="Only latest news: keep results published in the last DAYS days "
        f"(default: {DEFAULT_NEWS_DAYS})",
    )
    parser.add_argument(
        "--after-date",
        default=None,
        metavar="YYYY-MM-DD",
        help="Earliest publication date; overrides --news",
    )
    parser.add_argument(
        "--location",
        default=None,
        metavar="CC",
        help="ISO 3166-1 alpha-2 country code for geo-targeted results, "
        'e.g. "us", "pl", "gb"',
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Skip cached index content via "
        f"fetch_policy.max_age_seconds={LIVE_MAX_AGE_SECONDS}; fresher but slower",
    )
    return parser.parse_args()


def main() -> int:
    common.load_environment()
    args = parse_arguments()
    after_date = args.after_date
    if after_date is None and args.news is not None:
        after_date = news_after_date(args.news)
    print()
    run_search(
        args.objective,
        args.queries,
        approach=args.approach,
        mode=args.mode,
        max_results=args.max_results,
        after_date=after_date,
        location=args.location,
        live=args.live,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
