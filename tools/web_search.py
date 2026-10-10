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
* ``search_web``          -- dispatch to the selected provider.
* ``normalise_results``   -- map provider results onto one shape (via the
  provider's ``to_sources``).
* ``normalise_queries``   -- accept a list or a comma-separated query string.
* ``print_provider_*``    -- print the provider's summary, sources and usage.
* ``build_grounded_messages`` -- turn the results into the system/user messages
  that ground the answer.
* ``run_provider_search`` -- search, print the results, and return the payload.
* ``grounded_messages``   -- search and return the system/user messages that
  ground the answer (shared by the GLM/GPT wrappers).
* ``add_search_option_arguments`` / ``search_option_values`` -- the shared
  recency/scope CLI flags (``--time-range``, ``--topic``, ``--mode``,
  ``--news``, ``--after-date``, ``--live``, ``--location``, ``--max-results``)
  and the parsed values, reused by every model wrapper.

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

    Raises ``ValueError`` for an unknown name, mirroring the check ``search_web``
    used to do inline.
    """
    try:
        return PROVIDERS[web_provider]
    except KeyError:
        raise ValueError(
            f"Unknown web provider: {web_provider!r} "
            "(use 'tavily', 'parallel' or 'glm')"
        ) from None


# --------------------------------------------------------------------------- #
# Result normalisation
# --------------------------------------------------------------------------- #
def normalise_results(
    search_payload: dict, web_provider: str = DEFAULT_WEB_PROVIDER
) -> list:
    """Normalise every result in ``search_payload`` for provider-agnostic use.

    Delegates to the provider, which knows its own result keys (Tavily/Parallel
    list ``results``; Z.ai's standalone API uses ``search_result``) and maps them
    onto the shared ``title``/``date``/``url``/``text`` shape.
    """
    return get_provider(web_provider).to_sources(search_payload)


def normalise_queries(search_queries) -> list:
    """Accept a list or a comma-separated string of keyword queries.

    Delegates to ``tools/parallel_search.py`` so the splitting logic lives in a
    single place across the shared module and the provider.
    """
    return parallel_search.normalise_queries(search_queries)


# --------------------------------------------------------------------------- #
# Provider dispatch
# --------------------------------------------------------------------------- #
def search_web(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    approach: str = "requests",
    max_results: int | None = None,
    queries=None,
    time_range: str | None = DEFAULT_TIME_RANGE,
    topic: str | None = None,
    mode: str | None = None,
    after_date: str | None = None,
    live: bool = False,
    location: str | None = None,
) -> dict:
    """Search with the selected provider and return its native payload.

    ``approach`` is the provider-local implementation (``"requests"`` or
    ``"sdk"``). The provider receives the whole shared option set and applies
    its own defaults and translations (see ``tools/providers.py`` and each
    ``*Provider``):

    * ``time_range`` (``none``/``day``/``week``/``month``/``year``) filters
      Tavily by publication date; Parallel converts it to an ``after_date``
      lower bound; GLM ignores it.
    * ``topic`` selects Tavily's ``general``/``news``/``finance`` (``None`` keeps
      Tavily's own default).
    * ``mode``/``after_date``/``live``/``location`` are Parallel-only;
      ``after_date`` takes precedence over ``time_range``.
    """
    return get_provider(web_provider).search(
        prompt,
        approach=approach,
        max_results=max_results,
        queries=queries,
        time_range=time_range,
        topic=topic,
        mode=mode,
        after_date=after_date,
        live=live,
        location=location,
    )


# --------------------------------------------------------------------------- #
# Console output
# --------------------------------------------------------------------------- #
def print_provider_summary(
    search_payload: dict,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    max_chars: int = 600,
) -> None:
    """Print the provider's own short summary, if it returns one.

    Only Tavily returns an LLM-generated ``answer``; the default provider hook
    does nothing for Parallel and Z.ai.
    """
    get_provider(web_provider).summary(search_payload, max_chars)


def print_provider_usage(
    search_payload: dict, web_provider: str = DEFAULT_WEB_PROVIDER
) -> None:
    """Print provider metadata/billing, if the provider reports any.

    Only Parallel reports billed ``usage``/``warnings``; the default hook does
    nothing for the others.
    """
    get_provider(web_provider).usage(search_payload)


def print_provider_results(
    search_payload: dict, web_provider: str = DEFAULT_WEB_PROVIDER
) -> None:
    """Print a numbered date/title/url block for every result found.

    The source content is deliberately left out: it is sent to the LLM as
    context, not dumped to the console. Run the provider modules directly to
    inspect the raw results and their content.
    """
    search_format.print_sources(
        normalise_results(search_payload, web_provider), include_text=False
    )


# --------------------------------------------------------------------------- #
# Grounded-answer plumbing
# --------------------------------------------------------------------------- #
def build_grounded_messages(
    prompt: str,
    search_payload: dict,
    web_provider: str = DEFAULT_WEB_PROVIDER,
) -> tuple:
    """Build the ``system``/``user`` messages that ground the answer.

    The messages carry the shared instructions and a compact context block
    built from the provider's normalised results.

    Shared by ``tools/deepseek.py`` and ``tools/glm.py`` so both models receive
    the same instructions and the same compact context block, varying only in
    which provider filled it.
    """
    # Build a compact context block from the provider's normalised results.
    results = normalise_results(search_payload, web_provider)
    context = "\n\n".join(
        f"[{i + 1}] {r['title']}\n{r['url']}\n{r['text']}"
        for i, r in enumerate(results)
    )
    # Only Tavily returns a short LLM-generated answer; the provider supplies
    # the labelled block (or "" for Parallel/Z.ai).
    provider_summary = get_provider(web_provider).grounded_summary_text(
        search_payload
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
    return system, user


def grounded_messages(
    prompt: str, web_provider: str, approach: str, **search_options
) -> list:
    """Search ``web_provider`` and return the messages that ground the answer.

    Shared by ``tools/glm.py`` and ``tools/gpt.py``, whose external-grounding
    approaches are identical: run the provider search (which prints the banner,
    sources and usage), then wrap the results in the system/user messages.

    ``**search_options`` are the recency/scope knobs forwarded to
    ``run_provider_search`` (``max_results``, ``queries``, ``time_range``,
    ``topic``, ``mode``, ``after_date``, ``live``, ``location``).
    """
    search_payload = run_provider_search(
        prompt, web_provider=web_provider, approach=approach, **search_options
    )
    system, user = build_grounded_messages(prompt, search_payload, web_provider)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def run_provider_search(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    approach: str = "requests",
    max_results: int | None = None,
    queries=None,
    chat_label: str = "chat",
    time_range: str | None = DEFAULT_TIME_RANGE,
    topic: str | None = None,
    mode: str | None = None,
    after_date: str | None = None,
    live: bool = False,
    location: str | None = None,
) -> dict:
    """Search with one provider implementation and print its results.

    Prints the same banner and detail blocks every wrapper uses, then returns
    the raw payload for the caller's LLM step. ``chat_label`` only shapes the
    banner: ``"chat"`` renders ``requests-chat (tavily requests)``. The remaining
    knobs are forwarded to ``search_web`` (see it for their per-provider effect).
    """
    search_format.print_banner(
        f"Approach: {approach}-{chat_label} ({web_provider} {approach})"
    )

    print(f"\nSearching {web_provider} ({approach}) for:\n {prompt!r}")
    description = get_provider(web_provider).describe(
        time_range=time_range,
        topic=topic,
        mode=mode,
        after_date=after_date,
        live=live,
    )
    if description:
        print(description)
    search_payload = search_web(
        prompt,
        web_provider=web_provider,
        approach=approach,
        max_results=max_results,
        queries=queries,
        time_range=time_range,
        topic=topic,
        mode=mode,
        after_date=after_date,
        live=live,
        location=location,
    )
    print_provider_summary(search_payload, web_provider)
    print_provider_results(search_payload, web_provider)
    print_provider_usage(search_payload, web_provider)
    return search_payload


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
    so the value can be forwarded straight to ``run_provider_search`` /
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


