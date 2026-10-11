#!/usr/bin/env python3
"""Shared web-search provider abstraction for the grounded-answer tools.

``tools/deepseek.py`` and ``tools/glm.py`` both answer a prompt with an LLM
grounded in live web results. DeepSeek has no built-in search, so it always
borrows an external provider; Z.ai (GLM) does have native Web Search in Chat,
but can also be grounded the same way so the two models can be compared on
identical evidence.

This module is the provider abstraction and the *search-first* grounding path,
so there is one implementation of each step:

* ``PROVIDERS`` / ``get_provider`` -- the registry of ``WebSearchProvider``
  instances (see ``tools/providers.py``), keyed by ``--web-provider``.
* ``BoundProvider`` / ``bind_provider`` -- the provider bound once to its
  search options (approach plus the recency/scope knobs). The wrappers create
  it at the CLI boundary and pass this single object down, so neither the
  provider name nor the option set travels through the call levels below.
* ``normalise_queries``   -- accept a list or a comma-separated query string.
* ``add_search_option_arguments`` / ``search_option_values`` -- the shared
  recency/scope CLI flags (``--time-range``, ``--topic``, ``--mode``,
  ``--news``, ``--after-date``, ``--live``, ``--location``, ``--max-results``)
  and the parsed values, reused by every model wrapper.

The provider-agnostic steps that used to be free functions taking
``web_provider`` plus the whole option set -- search, result normalisation,
console output and the grounded-message builder -- are now methods on
``BoundProvider``.

The provider-specific ``if web_provider == ...`` branches that used to live here
(dispatch, result keys, console summary/usage, the grounded summary) now sit on
the providers themselves. ``normalise_time_range`` and ``time_range_after_date``
are re-exported below for backward compatibility; their implementations moved to
``tools/tavily_search.py`` and ``tools/parallel_search.py`` respectively.

The LLM-driven ``--tool-call`` path lives in ``tools/tool_call.py`` and the
DeepSeek DSML fallback in ``tools/dsml.py``; both build on the provider
abstraction here.

The ``=``-framed console banner is shared too (``search_format.print_banner``).

Providers are ``tavily``, ``parallel`` and ``glm`` (Z.ai's standalone search
API); each provider module also runs on its own
(``tools/tavily_search.py``, ``tools/parallel_search.py``,
``tools/glm_search.py``). This file is deliberately not ``tavily.py``,
``parallel.py`` or ``zai.py``: ``tools/`` lands on ``sys.path`` whenever a
script in it is run, and any of those names would shadow the installed provider
SDK (see the notes in those modules).
"""

import json

try:
    from .models import SearchOptions, SearchResponse, SearchResult
except ImportError:  # ``python tools/deepseek.py`` / ``python tools/glm.py``
    from models import SearchOptions, SearchResponse, SearchResult

# Provider search lives in its own module so it can be reused, and run on its
# own, without this wrapper. This module is a library (no CLI of its own), but
# running ``python tools/deepseek.py``/``python tools/glm.py`` puts ``tools/``
# on ``sys.path``, so the bare imports resolve; importing this module as
# ``tools.web_search`` from the project root needs the fallback below.
try:  # ``python tools/glm.py`` / ``python tools/deepseek.py``
    import glm_search
    import parallel_search
    import search_format
    import tavily_search
except ImportError:  # ``import tools.glm`` / ``import tools.deepseek``
    from tools import glm_search
    from tools import parallel_search
    from tools import search_format
    from tools import tavily_search

# Web-search provider registry: one instance per provider, keyed by the
# ``--web-provider`` name. Each provider owns its native search parameters,
# result keys and console rendering behind ``WebSearchProvider`` (see
# ``tools/providers.py``), so this module only dispatches to it.
PROVIDERS = {
    provider.name: provider
    for provider in (
        tavily_search.TavilyProvider(),
        parallel_search.ParallelProvider(),
        glm_search.GlmProvider(),
    )
}

# Web-search providers, with their default result caps (Tavily defaults to 5,
# Parallel to 10, Z.ai to 5).
WEB_PROVIDERS = tuple(PROVIDERS)
DEFAULT_WEB_PROVIDER = "tavily"
PROVIDER_DEFAULT_MAX_RESULTS = {
    name: provider.default_max_results for name, provider in PROVIDERS.items()
}

# Shared recency window options for ``--time-range``. Tavily accepts the
# literals directly ("day"/"week"/"month"/"year"); Parallel has only a lower
# bound (``after_date``), so a window is converted to "N days ago"; Z.ai's
# standalone API has no recency control, so the value is ignored there. ``none``
# (or ``None``) disables the filter entirely.
#
# The shared default is ``month``: it is wide enough to still reach an event
# from the middle of the previous month (the "missing exact day" failure came
# from Tavily's old hardcoded ``week`` window), while keeping a mild freshness
# bias. Pass ``--time-range none`` to remove the filter (maximum recall, the old
# Parallel behaviour) or ``week``/``day`` to reproduce the previous Tavily runs.
TIME_RANGES = ("none", "day", "week", "month", "year")
DEFAULT_TIME_RANGE = "month"

# The per-provider recency translation lives on the providers themselves
# (Tavily's literal, Parallel's ``after_date``); these aliases keep the old
# ``web_search`` import surface working.
normalise_time_range = tavily_search.normalise_time_range
time_range_after_date = parallel_search.time_range_after_date


def get_provider(web_provider: str = DEFAULT_WEB_PROVIDER):
    """Return the registered provider for ``web_provider``.

    Raises ``ValueError`` for an unknown name, which is what ``bind_provider``
    relies on.
    """
    try:
        return PROVIDERS[web_provider]
    except KeyError:
        raise ValueError(
            f"Unknown web provider: {web_provider!r} "
            "(use 'tavily', 'parallel' or 'glm')"
        ) from None


# --------------------------------------------------------------------------- #
# Query helpers
# --------------------------------------------------------------------------- #
def normalise_queries(search_queries) -> list:
    """Accept a list or a comma-separated string of keyword queries.

    Delegates to ``tools/parallel_search.py`` so the splitting logic lives in a
    single place across the shared module and the provider.
    """
    return parallel_search.normalise_queries(search_queries)


# --------------------------------------------------------------------------- #
# Bound provider (provider + its search options, bound once at the boundary)
# --------------------------------------------------------------------------- #
class BoundProvider:
    """A ``WebSearchProvider`` bound to the options chosen on the command line.

    The wrappers call :func:`bind_provider` once, at the CLI boundary, and pass
    this object down instead of a provider-name string plus the whole option
    set. It forwards the provider-specific work (search, result keys, console
    summary/usage) to the wrapped provider and owns the provider-agnostic work
    (the search banner, result printing and the grounded-message builder), so
    each lower level receives one object rather than the provider name and the
    recency/scope knobs.
    """

    def __init__(
        self,
        provider,
        *,
        approach: str = "requests",
        max_results: int | None = None,
        queries=None,
        time_range: str | None = DEFAULT_TIME_RANGE,
        topic: str | None = None,
        mode: str | None = None,
        after_date: str | None = None,
        live: bool = False,
        location: str | None = None,
    ):
        self.provider = provider
        self.name = provider.name
        self.approach = approach
        self.max_results = max_results
        self.queries = queries
        self.time_range = time_range
        self.topic = topic
        self.mode = mode
        self.after_date = after_date
        self.live = live
        self.location = location

    @property
    def options(self) -> SearchOptions:
        """Return the selected CLI options as one immutable domain object.

        Existing attributes stay available during the incremental migration, but
        new orchestration code can inspect this value instead of depending on a
        growing set of provider-specific fields.
        """
        return SearchOptions(
            max_results=self.max_results,
            queries=tuple(normalise_queries(self.queries)),
            time_range=self.time_range,
            topic=self.topic,
            mode=self.mode,
            after_date=self.after_date,
            live=self.live,
            location=self.location,
        )

    # -- provider-specific work, forwarded to the wrapped provider --------- #
    def to_sources(self, search_payload: dict) -> list:
        """Map a native payload onto the shared title/date/url/text shape."""
        return self.provider.to_sources(search_payload)

    def to_response(self, search_payload: dict) -> SearchResponse:
        """Normalize a native provider payload at the integration boundary."""
        return SearchResponse(
            results=tuple(
                SearchResult(
                    title=source.get("title", ""),
                    url=source.get("url", ""),
                    text=source.get("text", ""),
                    date=source.get("date"),
                )
                for source in self.to_sources(search_payload)
            ),
            answer=self.answer_text(search_payload),
            raw_payload=search_payload,
        )

    def answer_text(self, search_payload: dict):
        """Return the provider's own short answer, or ``None``."""
        return self.provider.answer_text(search_payload)

    def grounded_summary_text(self, search_payload: dict) -> str:
        """Return the provider's labelled answer block, or ``""``."""
        return self.provider.grounded_summary_text(search_payload)

    def describe(self) -> str:
        """Return the provider-specific option line for the search banner."""
        return self.provider.describe(
            time_range=self.time_range,
            topic=self.topic,
            mode=self.mode,
            after_date=self.after_date,
            live=self.live,
        )

    # -- provider-agnostic work ------------------------------------------- #
    def search(self, prompt: str, *, time_range=None, max_results=None) -> dict:
        """Run one search, applying the tool-call overrides when given.

        ``time_range``/``max_results`` come from the model's tool-call arguments
        (``--tool-call`` mode); when they are ``None`` the bound values are used.
        The remaining knobs are applied as bound, unchanged.
        """
        return self.provider.search(
            prompt,
            approach=self.approach,
            max_results=(
                max_results if max_results is not None else self.max_results
            ),
            queries=self.queries,
            time_range=(
                time_range if time_range is not None else self.time_range
            ),
            topic=self.topic,
            mode=self.mode,
            after_date=self.after_date,
            live=self.live,
            location=self.location,
        )


    def print_results(self, search_payload: dict) -> None:
        """Print a numbered date/title/url block for every result found.

        The source content is deliberately left out: it is sent to the LLM as
        context, not dumped to the console. Run the provider modules directly to
        inspect the raw results and their content.
        """
        search_format.print_sources(
            self.to_sources(search_payload), include_text=False
        )

    def as_tool_result(self, search_payload: dict) -> str:
        """Serialise results as the JSON string a ``tool`` message carries.

        Only Tavily returns a short LLM-generated answer, forwarded alongside
        the normalised results when the provider supplies one.
        """
        result = {"results": self.to_sources(search_payload)}
        answer = self.answer_text(search_payload)
        if answer:
            result["answer"] = answer
        return json.dumps(result, ensure_ascii=False)

    def as_tool_result_from_response(self, response: SearchResponse) -> str:
        """Serialize normalized output for a function-tool ``tool`` message."""
        result = {
            "results": [
                {
                    "title": item.title,
                    "date": item.date,
                    "url": item.url,
                    "text": item.text,
                }
                for item in response.results
            ]
        }
        if response.answer:
            result["answer"] = response.answer
        return json.dumps(result, ensure_ascii=False)

    def run_search(
        self,
        prompt: str,
        *,
        chat_label: str = "chat",
        time_range=None,
        max_results=None,
    ) -> dict:
        """Search, print the provider output, and return the raw payload.

        Prints the same banner and detail blocks every wrapper uses, then
        returns the raw payload for the caller's LLM step. ``chat_label`` only
        shapes the banner: ``"chat"`` renders ``requests-chat (tavily requests)``.
        """
        search_format.print_banner(
            f"Approach: {self.approach}-{chat_label} ({self.name} {self.approach})"
        )

        print(f"\nSearching {self.name} ({self.approach}) for:\n {prompt!r}")
        description = self.describe()
        if description:
            print(description)
        search_payload = self.search(
            prompt, time_range=time_range, max_results=max_results
        )
        self.provider.summary(search_payload)
        self.print_results(search_payload)
        self.provider.usage(search_payload)
        return search_payload

    def run_search_response(
        self,
        prompt: str,
        *,
        chat_label: str = "chat",
        time_range=None,
        max_results=None,
    ) -> SearchResponse:
        """Search and return normalized output while preserving CLI rendering."""
        return self.to_response(
            self.run_search(
                prompt,
                chat_label=chat_label,
                time_range=time_range,
                max_results=max_results,
            )
        )

    def build_grounded_messages(self, prompt: str, search_payload: dict) -> tuple:
        """Build the ``system``/``user`` messages that ground the answer.

        The messages carry the shared instructions and a compact context block
        built from the provider's normalised results.

        Shared by ``tools/deepseek.py`` and ``tools/glm.py`` so both models
        receive the same instructions and the same compact context block,
        varying only in which provider filled it.
        """
        # Build a compact context block from the provider's normalised results.
        results = self.to_sources(search_payload)
        context = "\n\n".join(
            f"[{i + 1}] {r['title']}\n{r['url']}\n{r['text']}"
            for i, r in enumerate(results)
        )
        # Only Tavily returns a short LLM-generated answer; the provider supplies
        # the labelled block (or "" for Parallel/Z.ai).
        provider_summary = self.grounded_summary_text(search_payload)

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
        return system, user

    def build_grounded_messages_from_response(
        self, prompt: str, response: SearchResponse
    ) -> list:
        """Build messages from normalized output, independent of payload keys."""
        context = "\n\n".join(
            f"[{i + 1}] {result.title}\n{result.url}\n{result.text}"
            for i, result in enumerate(response.results)
        )
        provider_summary = (
            f"{self.name.title()}'s own summary: {response.answer}\n\n"
            if response.answer
            else ""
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
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def grounded_messages(
        self, prompt: str, *, time_range=None, max_results=None
    ) -> list:
        """Search and return the messages that ground the answer.

        Shared by ``tools/glm.py`` and ``tools/gpt.py``, whose external-grounding
        approaches are identical: run the provider search (which prints the
        banner, sources and usage), then wrap the results in the system/user
        messages.
        """
        search_payload = self.run_search(
            prompt, time_range=time_range, max_results=max_results
        )
        system, user = self.build_grounded_messages(prompt, search_payload)
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]


def bind_provider(
    web_provider: str = DEFAULT_WEB_PROVIDER,
    *,
    approach: str = "requests",
    **search_options,
) -> BoundProvider:
    """Look up ``web_provider`` and bind it to ``approach`` + ``search_options``.

    The single place that turns the CLI's provider name and option set into the
    object every lower level receives, so the name and the recency/scope knobs
    are resolved once instead of being threaded through each call. Raises
    ``ValueError`` for an unknown name (via :func:`get_provider`).
    """
    return BoundProvider(
        get_provider(web_provider), approach=approach, **search_options
    )


# --------------------------------------------------------------------------- #
# Wrapper helpers (shared search-option CLI flags)
# --------------------------------------------------------------------------- #
def add_search_option_arguments(parser) -> None:
    """Add the shared recency/scope flags to a wrapper's ``argparse`` parser.

    Covers the knobs that apply across the model wrappers: ``--max-results``,
    ``--time-range`` and ``--topic`` (Tavily), and ``--mode``/``--news``/
    ``--after-date``/``--live``/``--location`` (Parallel). The provider-specific
    flags are harmless no-ops for providers that do not use them.
    """
    parser.add_argument(
        "--max-results",
        type=int,
        default=None,
        help="Results to request; defaults to the provider's own cap "
        "(5 tavily, 10 parallel, 5 glm)",
    )
    parser.add_argument(
        "--time-range",
        choices=list(TIME_RANGES),
        default=DEFAULT_TIME_RANGE,
        help="Only pages published within this window ('none' disables the "
        "filter); used by tavily and converted to after_date for parallel "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--topic",
        choices=["general", "news", "finance"],
        default=None,
        help="Tavily topic (default: the provider's own)",
    )
    parser.add_argument(
        "--mode",
        choices=list(parallel_search.PARALLEL_MODES),
        default=None,
        help="Parallel search mode (default: parallel's own 'fast')",
    )
    parser.add_argument(
        "--news",
        type=int,
        nargs="?",
        const=parallel_search.DEFAULT_NEWS_DAYS,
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


def search_option_values(args) -> dict:
    """Turn a wrapper's parsed args into the search-option kwargs.

    Resolves ``--news``/``--after-date`` into a single ``after_date`` (an
    explicit ``--after-date`` wins) and maps ``--time-range none`` to ``None``,
    so the value can be forwarded straight to ``bind_provider`` /
    ``tool_call.run_tool_call``.
    """
    after_date = args.after_date
    if after_date is None and getattr(args, "news", None) is not None:
        after_date = parallel_search.news_after_date(args.news)
    time_range = args.time_range
    if time_range == "none":
        time_range = None
    return {
        "max_results": args.max_results,
        "time_range": time_range,
        "topic": args.topic,
        "mode": args.mode,
        "after_date": after_date,
        "live": args.live,
        "location": args.location,
    }


