#!/usr/bin/env python3
"""LLM-driven web search: let a model call the provider through a tool.

Extracted from ``tools/web_search.py``. Where ``tools/web_search.py`` is the
*search-first* path (the caller searches, then grounds the answer), this module
is the *model-driven* path (``--tool-call``): the prompt goes straight to an
OpenAI-compatible chat with a ``web_search`` function tool, the model chooses
the query, and the provider search runs through the platform's registry. The
two paths stay comparable because exactly one search runs by default.

Contents: ``WEB_SEARCH_TOOL`` / ``TOOL_CALL_SYSTEM_PROMPT`` (the stable tool and
prompt every wrapper exposes), ``tool_call_arguments`` / ``tool_call_query`` /
``tool_search_result`` (parsing and serialisation), ``log_dsml_tool_calls`` (the
DeepSeek DSML report, see ``tools/dsml.py``), ``answer_with_tool_call`` (the
driver), ``run_tool_call`` (wrapper banner/answer lines) and
``require_external_provider`` (the ``--tool-call`` guard).

``answer_with_tool_call`` takes a ``chat`` callable, so the wrappers keep their
auth, URL and model (``tools/deepseek.py``, ``tools/glm.py``, ``tools/gpt.py``
each pass their own). This module imports ``tools/web_search.py`` for the
provider registry and the per-search printing; ``web_search`` does not import
it, so there is no cycle. Running ``python tools/deepseek.py`` puts ``tools/``
on ``sys.path``, so the bare imports resolve; importing this module as
``tools.tool_call`` from the project root needs the fallback below.
"""

import json

try:  # ``python tools/deepseek.py`` / ``python tools/glm.py`` / ``tools/gpt.py``
    import dsml
    import search_format
    import web_search
except ImportError:  # ``import tools.tool_call``
    from tools import dsml
    from tools import search_format
    from tools import web_search

DEFAULT_WEB_PROVIDER = web_search.DEFAULT_WEB_PROVIDER
DEFAULT_TIME_RANGE = web_search.DEFAULT_TIME_RANGE


# --------------------------------------------------------------------------- #
# The web_search tool and its system prompt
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


# --------------------------------------------------------------------------- #
# Tool-call argument and result helpers
# --------------------------------------------------------------------------- #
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
    payload = {"results": web_search.normalise_results(search_payload, web_provider)}
    # Only Tavily returns a short LLM-generated answer worth forwarding.
    answer = web_search.get_provider(web_provider).answer_text(search_payload)
    if answer:
        payload["answer"] = answer
    return json.dumps(payload, ensure_ascii=False)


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


# --------------------------------------------------------------------------- #
# The tool-call driver
# --------------------------------------------------------------------------- #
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
    field (see ``dsml.dsml_tool_calls``). A call recovered on a turn within
    budget is run like any other; any DSML left in the grounded answer is
    stripped so the raw markup is never printed. Either encounter is reported on
    the console by ``log_dsml_tool_calls``.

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
            tool_calls, cleaned = dsml.dsml_tool_calls(message.get("content") or "")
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
        search_payload = web_search.run_provider_search(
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
    stray_calls, answer = dsml.dsml_tool_calls(message.get("content") or "")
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
