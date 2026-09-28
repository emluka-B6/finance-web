#!/usr/bin/env python3
"""Shared web-search provider abstraction for the grounded-answer tools.

``tools/deepseek.py`` and ``tools/glm.py`` both answer a prompt with an LLM
grounded in live web results. DeepSeek has no built-in search, so it always
borrows an external provider; Z.ai (GLM) does have native Web Search in Chat,
but can also be grounded the same way so the two models can be compared on
identical evidence. This module holds the provider registry and the code both
wrappers share, so there is one implementation of each step:

* ``search_web``          -- call the provider (``requests`` or its SDK).
* ``normalise_result(s)`` -- map provider-specific result keys onto one shape.
* ``normalise_queries``   -- accept a list or a comma-separated query string.
* ``print_provider_*``    -- print the provider's summary, sources and usage.
* ``build_grounded_messages`` -- turn the results into the system/user messages
  that ground the answer.
* ``run_provider_search`` -- search, print the results, and return the payload.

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

# Web-search providers, with their default result caps (Tavily defaults to 5,
# Parallel to 10, Z.ai to 5).
WEB_PROVIDERS = ("tavily", "parallel", "glm")
DEFAULT_WEB_PROVIDER = "tavily"
PROVIDER_DEFAULT_MAX_RESULTS = {
    "tavily": 5,
    "parallel": 10,
    "glm": glm_search.DEFAULT_MAX_RESULTS,
}


# --------------------------------------------------------------------------- #
# Result normalisation
# --------------------------------------------------------------------------- #
def _join_excerpts(result: dict) -> str:
    """Join a Parallel result's ``excerpts`` list into a single line."""
    excerpts = result.get("excerpts") or []
    return " ... ".join(
        str(excerpt).replace("\n", " ") for excerpt in excerpts
    )


def normalise_result(result: dict, web_provider: str = DEFAULT_WEB_PROVIDER) -> dict:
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


def normalise_results(
    search_payload: dict, web_provider: str = DEFAULT_WEB_PROVIDER
) -> list:
    """Normalise every result in ``search_payload`` for provider-agnostic use.

    Tavily and Parallel list their results under ``results``; Z.ai's standalone
    Web Search API uses ``search_result`` instead.
    """
    key = "search_result" if web_provider == "glm" else "results"
    return [
        normalise_result(result, web_provider)
        for result in search_payload.get(key, [])
    ]


def normalise_queries(search_queries) -> list:
    """Accept a list or a comma-separated string of keyword queries."""
    if not search_queries:
        return []
    if isinstance(search_queries, str):
        search_queries = search_queries.split(",")
    return [str(query).strip() for query in search_queries if str(query).strip()]



# --------------------------------------------------------------------------- #
# Provider dispatch
# --------------------------------------------------------------------------- #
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
        search_queries=normalise_queries(queries) or [prompt],
        approach=approach,
        max_results=max_results,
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

    Only Tavily returns an LLM-generated ``answer``. Parallel and Z.ai have no
    answer field: Parallel's billed ``usage`` and validation ``warnings`` are
    provider metadata printed after the source list instead (see
    ``print_provider_usage``), while Z.ai returns only raw results.
    """
    if web_provider == "tavily":
        print(f"Tavily summary:\n {search_payload.get('answer', '')[:max_chars]}")


def print_provider_usage(
    search_payload: dict, web_provider: str = DEFAULT_WEB_PROVIDER
) -> None:
    """Print provider metadata/billing, if the provider reports any.

    Only Parallel reports billed ``usage``/``warnings``; Tavily and Z.ai report
    none.
    """
    if web_provider == "parallel":
        parallel_search.print_usage(search_payload)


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
    return system, user


def run_provider_search(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    approach: str = "requests",
    max_results: int | None = None,
    queries=None,
    chat_label: str = "chat",
) -> dict:
    """Search with one provider implementation and print its results.

    Prints the same banner and detail blocks every wrapper uses, then returns
    the raw payload for the caller's LLM step. ``chat_label`` only shapes the
    banner: ``"chat"`` renders ``requests-chat (tavily requests)``.
    """
    print("=" * 70)
    print(f"Approach: {approach}-{chat_label} ({web_provider} {approach})")
    print("=" * 70)

    print(f"\nSearching {web_provider} ({approach}) for:\n {prompt!r}")
    search_payload = search_web(
        prompt,
        web_provider=web_provider,
        approach=approach,
        max_results=max_results,
        queries=queries,
    )
    print_provider_summary(search_payload, web_provider)
    print_provider_results(search_payload, web_provider)
    print_provider_usage(search_payload, web_provider)
    return search_payload

