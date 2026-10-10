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
* ``answer_with_tool_call`` -- let an OpenAI-compatible chat drive a single
  provider search itself via a ``web_search`` tool call (``--tool-call``).
* ``dsml_tool_calls``     -- recover a tool call DeepSeek's thinking mode emitted
  as DSML text in ``content`` (``deepseek-v4-pro``) instead of in the structured
  ``tool_calls`` field, so the search still runs.
* ``log_dsml_tool_calls`` -- report such a DSML encounter on the console, so a
  fallback that keeps the single-search guarantee is visible rather than silent.
* ``grounded_messages``   -- search and return the system/user messages that
  ground the answer (shared by the GLM/GPT wrappers).
* ``run_tool_call``       -- print the wrapper's banner/answer lines around
  ``answer_with_tool_call`` (shared by every model wrapper).
* ``require_external_provider`` -- guard ``--tool-call`` against a provider that
  already searches natively.
* ``add_search_option_arguments`` / ``search_option_values`` -- the shared
  recency/scope CLI flags (``--time-range``, ``--topic``, ``--mode``,
  ``--news``, ``--after-date``, ``--live``, ``--location``, ``--max-results``)
  and the parsed values, reused by every model wrapper.
* ``normalise_time_range`` / ``time_range_after_date`` -- map the shared
  ``--time-range`` window onto Tavily's literal and Parallel's ``after_date``.
* ``tool_call_arguments`` -- parse a tool call's JSON arguments, so the tool-call
  driver can read the model's optional ``time_range``/``max_results``.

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
import re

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
TIME_RANGE_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
DEFAULT_TIME_RANGE = "month"


def normalise_time_range(time_range):
    """Map ``--time-range`` to Tavily's literal, or ``None`` for "no filter"."""
    if not time_range or time_range == "none":
        return None
    return time_range


def time_range_after_date(time_range):
    """Convert a recency window into a Parallel ``after_date`` (or ``None``)."""
    days = TIME_RANGE_DAYS.get(time_range or "")
    if days is None:
        return None
    return parallel_search.news_after_date(days)



# --------------------------------------------------------------------------- #
# Result normalisation
# --------------------------------------------------------------------------- #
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
            "text": parallel_search.excerpt_text(result),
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
    ``"sdk"``). Parallel is objective-first, so the prompt becomes the
    ``objective`` and, unless ``queries`` is given, the sole keyword query;
    Tavily and Z.ai (GLM) take the prompt as their plain query.

    The recency/scope knobs are provider-specific and applied per branch:

    * ``time_range`` (``none``/``day``/``week``/``month``/``year``) filters
      Tavily by publication date; for Parallel it is converted to an
      ``after_date`` lower bound (see ``time_range_after_date``); GLM ignores it.
    * ``topic`` selects Tavily's ``general``/``news``/``finance`` (``None`` keeps
      Tavily's own default).
    * ``mode``/``after_date``/``live``/``location`` are Parallel-only and are
      forwarded verbatim; ``after_date`` takes precedence over ``time_range``.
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
            prompt,
            approach=approach,
            max_results=max_results,
            time_range=normalise_time_range(time_range),
            topic=topic,
        )
    if web_provider == "glm":
        return glm_search.search(
            prompt, approach=approach, max_results=max_results
        )
    return parallel_search.search(
        prompt,
        search_queries=normalise_queries(queries) or [prompt],
        approach=approach,
        mode=mode or parallel_search.DEFAULT_MODE,
        max_results=max_results,
        after_date=after_date or time_range_after_date(time_range),
        location=location,
        live=live,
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
        tavily_search.print_tavily_summary(search_payload, max_chars)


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
    if web_provider == "tavily" and time_range:
        print(f"Time range: {time_range!r}, topic: {topic!r}")
    elif web_provider == "parallel":
        print(
            f"Parallel mode: {mode or parallel_search.DEFAULT_MODE}, "
            f"time_range: {time_range!r}, "
            f"after_date: {after_date or time_range_after_date(time_range)!r}, "
            f"live: {live}"
        )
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
# LLM-driven web search (tool calls)
# --------------------------------------------------------------------------- #
# The single function the wrappers expose when the model -- not the caller --
# drives the search (``--tool-call``). One stable ``web_search`` tool regardless
# of which provider grounds it; the provider and its implementation are chosen
# by the caller, so ``tools/deepseek.py`` and ``tools/glm.py`` can share it.
WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the live web for current information. Returns the top "
            "matching pages with their title, URL, date and content. Can be "
            "called again with a different query or a wider time_range if the "
            "first results do not answer the question."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to run.",
                },
                "time_range": {
                    "type": "string",
                    "enum": ["day", "week", "month", "year"],
                    "description": (
                        "Only return pages published within this window. Use a "
                        "wider window (e.g. 'year') to reach older pages when "
                        "the exact date or detail is missing; omit to use the "
                        "provider's default."
                    ),
                },
                "max_results": {
                    "type": "integer",
                    "description": (
                        "Maximum number of results to return. Omit to use the "
                        "provider's own cap."
                    ),
                },
            },
            "required": ["query"],
        },
    },
}

# System prompt for tool-call mode, shared by every wrapper. The pre-search mode
# keeps the grounded system/user pair from ``build_grounded_messages`` instead.
TOOL_CALL_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to a web_search tool for current "
    "information. Call it to find what you need, then answer using the results "
    "it returns and cite the sources you used. If the results do not contain "
    "the answer, or are missing a specific detail such as an exact date, call "
    "the tool again with a more targeted query or a wider time_range before "
    "answering. If the results still do not contain the answer, say so."
)


def tool_call_arguments(tool_call: dict) -> dict:
    """Parse a tool call's JSON ``arguments`` into a dict.

    Returns an empty dict when the arguments are missing or malformed, so the
    caller can fall back to its own defaults rather than the turn failing.
    """
    arguments = tool_call.get("function", {}).get("arguments") or "{}"
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        parsed = {}
    return parsed if isinstance(parsed, dict) else {}


def tool_call_query(tool_call: dict, fallback: str) -> str:
    """Extract the search query from a tool call's JSON ``arguments``.

    Falls back to ``fallback`` if the model omitted or malformed the argument,
    so a search still happens rather than the turn failing.
    """
    return tool_call_arguments(tool_call).get("query") or fallback


def tool_search_result(
    search_payload: dict, web_provider: str = DEFAULT_WEB_PROVIDER
) -> str:
    """Serialise provider results as the JSON string a ``tool`` message carries."""
    payload = {"results": normalise_results(search_payload, web_provider)}
    # Only Tavily returns a short LLM-generated answer worth forwarding.
    if web_provider == "tavily" and search_payload.get("answer"):
        payload["answer"] = search_payload["answer"]
    return json.dumps(payload, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# DeepSeek DSML tool calls (thinking-mode fallback)
# --------------------------------------------------------------------------- #
# DeepSeek's thinking-mode models (e.g. ``deepseek-v4-pro``) occasionally render
# a tool call as plain text in ``message.content`` instead of filling in the
# structured ``message.tool_calls`` the OpenAI schema defines. The text uses
# DeepSeek's own DSML markup -- one ``invoke`` element per call, each carrying
# ``parameter`` children -- with every tag introduced by a token built from the
# fullwidth vertical bar (U+FF5C). This mirrors the reference encoder shipped
# with the model (``encoding/encoding_dsv32.py`` in the DeepSeek-V3.2 repo), so a
# call that arrives as text is recovered here rather than let through raw as the
# answer. Tag names vary slightly across model versions (``function_calls`` vs
# ``tool_calls``), so both wrappers are accepted and angle brackets are optional.
DSML_TOKEN = "\uff5cDSML\uff5c"

# Any run of fullwidth (or ASCII) bars around ``DSML`` is collapsed to one token
# first, so ``｜｜DSML｜｜`` and ``|<->``-style variants parse identically.
_DSML_MARKER_RE = re.compile(r"[|\uff5c]+DSML[|\uff5c]+", re.IGNORECASE)
_DSML_INVOKE_RE = re.compile(
    r"<?\s*" + re.escape(DSML_TOKEN) + r"\s*invoke\s+name=\"(?P<name>[^\"]+)\"\s*>?"
    r"(?P<body>.*?)"
    r"<?\s*/\s*" + re.escape(DSML_TOKEN) + r"\s*invoke\s*>?",
    re.DOTALL,
)
_DSML_PARAMETER_RE = re.compile(
    r"<?\s*" + re.escape(DSML_TOKEN)
    + r"\s*parameter\s+name=\"(?P<name>[^\"]+)\"\s+"
    r"string=\"(?P<string>true|false)\"\s*>?"
    r"(?P<value>.*?)"
    r"<?\s*/\s*" + re.escape(DSML_TOKEN) + r"\s*parameter\s*>?",
    re.DOTALL,
)
_DSML_WRAPPER_RE = re.compile(
    r"<?\s*/?\s*" + re.escape(DSML_TOKEN)
    + r"\s*(?:function_calls|tool_calls)\s*>?"
)


def _canonicalise_dsml(text: str) -> str:
    """Collapse any run of bars around ``DSML`` onto the single DSML token."""
    return _DSML_MARKER_RE.sub(DSML_TOKEN, text)


def _dsml_parameter_value(value: str, is_string: str):
    """Decode one ``parameter`` body: raw text when ``string="true"``, else JSON."""
    value = value.strip()
    if is_string == "true":
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def dsml_tool_calls(content: str) -> tuple:
    """Recover tool calls DeepSeek emitted as DSML text in ``content``.

    Returns ``(tool_calls, cleaned_content)``. ``tool_calls`` is empty when the
    text carries no DSML call, in which case ``cleaned_content`` is ``content``
    unchanged; otherwise the calls are in the OpenAI ``tool_calls`` shape (so the
    rest of the driver needs no special casing) and ``cleaned_content`` has the
    markup stripped. Bounded and side-effect free, so it is safe to call on any
    assistant ``content``.
    """
    text = _canonicalise_dsml(content or "")
    calls = []
    for match in _DSML_INVOKE_RE.finditer(text):
        arguments = {
            param.group("name"): _dsml_parameter_value(
                param.group("value"), param.group("string")
            )
            for param in _DSML_PARAMETER_RE.finditer(match.group("body"))
        }
        calls.append(
            {
                "id": f"dsml_call_{len(calls)}",
                "type": "function",
                "function": {
                    "name": match.group("name"),
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        )
    if not calls:
        return [], content or ""
    cleaned = _DSML_INVOKE_RE.sub("", text)
    cleaned = _DSML_WRAPPER_RE.sub("", cleaned)
    cleaned = _DSML_MARKER_RE.sub("", cleaned)
    return calls, cleaned.strip()


def log_dsml_tool_calls(tool_calls: list, where: str, executed: bool) -> None:
    """Print a console note that DeepSeek returned tool calls as DSML text.

    ``where`` names the turn the markup appeared on, and ``executed`` says whether
    the recovered call was run (``True``) or only stripped because the one-search
    budget was already spent (``False``). Uses a bare ``print`` like the rest of
    ``tools``/``server`` (see ``server/wig20.py``), so the note lands next to the
    search banner without any logging configuration.
    """
    calls = ", ".join(
        f"{call['function']['name']}({tool_call_query(call, '?')})"
        for call in tool_calls
    )
    action = "recovered and run" if executed else "stripped (no extra search)"
    print(f"[web_search] DSML tool call in {where}: {action}: {calls}")


def answer_with_tool_call(
    prompt: str,
    chat,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    approach: str = "requests",
    max_results: int | None = None,
    chat_label: str = "tool-call",
    time_range: str | None = DEFAULT_TIME_RANGE,
    topic: str | None = None,
    mode: str | None = None,
    after_date: str | None = None,
    live: bool = False,
    location: str | None = None,
    max_searches: int = 1,
) -> str:
    """Run the tool-call exchange and return the model's answer.

    ``chat`` is a callable ``chat(messages, tools=None, tool_choice=None)`` that
    posts to an OpenAI-compatible chat endpoint and returns the assistant
    ``message`` dict; ``tools/deepseek.py`` and ``tools/glm.py`` pass their own
    (their auth, URL and model stay in the wrapper).

    ``max_searches`` bounds how many provider searches the model may run before
    it must answer (at least 1). The default (1) keeps the original behaviour --
    the model picks a query, the provider runs it once, and the results ground a
    tool-less answer -- so providers stay comparable with the pre-search mode.
    Raising it lets the model recover from a first search that missed a detail
    (e.g. the exact date), re-querying or widening ``time_range``.

    ``tool_choice`` stays ``"auto"`` because DeepSeek's thinking mode (the
    default ``deepseek-flash``) rejects a forced ``tool_choice`` with HTTP 400,
    so the search budget is enforced here rather than by the API.

    The one wrinkle is that DeepSeek's thinking-mode models sometimes return the
    call as DSML text in ``content`` instead of the structured ``tool_calls``
    field (see ``dsml_tool_calls``). A call recovered on a turn within budget is
    run like any other; any DSML left in the grounded answer is stripped so the
    raw markup is never printed. Either encounter is reported on the console by
    ``log_dsml_tool_calls``.

    The recency/scope knobs (``time_range``/``topic``/``mode``/``after_date``/
    ``live``/``location``) set the defaults for every search; the model may
    override ``time_range`` and ``max_results`` per call through the tool's
    arguments.
    """
    max_searches = max(1, max_searches)
    messages = [
        {"role": "system", "content": TOOL_CALL_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    searches = 0
    message = chat(messages, tools=[WEB_SEARCH_TOOL], tool_choice="auto")
    while searches < max_searches:
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            # DeepSeek's thinking mode sometimes returns the call as DSML text
            # in ``content`` instead of ``tool_calls``; recover it so the search
            # still runs rather than the raw markup being returned as the answer.
            tool_calls, cleaned = dsml_tool_calls(message.get("content") or "")
            if tool_calls:
                log_dsml_tool_calls(tool_calls, "tool-call turn", executed=True)
                message["content"] = cleaned
                message["tool_calls"] = tool_calls

        if not tool_calls:
            # The model answered without searching (or stopped asking); its
            # message already is the answer.
            break

        # Keep only the first call so a model that emits several parallel calls
        # still triggers a single search per turn.
        tool_call = tool_calls[0]
        message["tool_calls"] = [tool_call]
        messages.append(message)

        # The model may widen the window or ask for more results per call.
        arguments = tool_call_arguments(tool_call)
        call_time_range = arguments.get("time_range") or time_range
        call_max_results = arguments.get("max_results") or max_results

        # ``run_provider_search`` prints the per-call banner, sources and usage.
        search_payload = run_provider_search(
            arguments.get("query") or prompt,
            web_provider=web_provider,
            approach=approach,
            max_results=call_max_results,
            chat_label=chat_label,
            time_range=call_time_range,
            topic=topic,
            mode=mode,
            after_date=after_date,
            live=live,
            location=location,
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.get("id", ""),
                "content": tool_search_result(search_payload, web_provider),
            }
        )
        searches += 1

        if searches >= max_searches:
            # The search budget is spent: ask for the grounded answer, without
            # tools, from the evidence gathered so far.
            message = chat(messages)
            break
        message = chat(messages, tools=[WEB_SEARCH_TOOL], tool_choice="auto")

    # Any DSML left in the final answer is only stripped (and logged) -- the
    # search budget is spent, so it is never turned into another search.
    stray_calls, answer = dsml_tool_calls(message.get("content") or "")
    if stray_calls:
        log_dsml_tool_calls(stray_calls, "final answer", executed=False)
    return answer


# --------------------------------------------------------------------------- #
# Wrapper helpers (shared banner/answer printing for the model wrappers)
# --------------------------------------------------------------------------- #
def require_external_provider(web_provider: str, blocked, hint: str) -> None:
    """Reject ``--tool-call`` with a provider that cannot back the function tool.

    ``blocked`` is the set of providers that already search natively (Z.ai's
    ``native``, OpenAI's ``native``/``none``); ``hint`` is the wrapper-specific
    message explaining what to pass instead.
    """
    if web_provider in blocked:
        raise SystemExit(hint)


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
    ``run_tool_call``.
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


def run_tool_call(
    prompt: str,
    chat,
    name: str,
    model: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    approach: str = "requests",
    max_results: int | None = None,
    time_range: str | None = DEFAULT_TIME_RANGE,
    topic: str | None = None,
    mode: str | None = None,
    after_date: str | None = None,
    live: bool = False,
    location: str | None = None,
    max_searches: int = 1,
) -> str:
    """Let ``name`` drive up to ``max_searches`` provider searches, then answer.

    Prints the ``LLM-driven`` banner and the wrapper's "Asking ..."/"--- ...
    answer ---" lines around the shared driver (``answer_with_tool_call``), which
    prints the per-search banner, sources and usage. ``name``/``model`` only
    shape the console output ("DeepSeek", "deepseek-flash"). The remaining knobs
    are forwarded to ``answer_with_tool_call``.
    """
    search_format.print_banner(
        f"Approach: {approach}-tool-call ({web_provider} {approach}, LLM-driven)"
    )
    print(
        f"\nAsking {name} ({model}) with a web_search tool "
        f"(up to {max(1, max_searches)} search(es))..."
    )
    answer = answer_with_tool_call(
        prompt,
        chat,
        web_provider=web_provider,
        approach=approach,
        max_results=max_results,
        time_range=time_range,
        topic=topic,
        mode=mode,
        after_date=after_date,
        live=live,
        location=location,
        max_searches=max_searches,
    )
    print(f"\n--- {name} answer ---")
    print(answer)
    return answer

