#!/usr/bin/env python3
"""Test a web-search-grounded prompt against Z.ai (GLM).

This file is named ``glm.py`` after the model family rather than ``zai.py``: a
script at ``tools/zai.py`` would shadow the installed ``zai`` SDK package in
``site-packages`` once ``tools/`` lands on ``sys.path`` (the default when running
``python tools/zai.py``), breaking ``from zai import ZaiClient``.

Z.ai has native web search. Two surfaces are available:

* **Web Search in Chat** -- pass a ``web_search`` tool to
  ``POST /paas/v4/chat/completions`` and the model answers with cited sources
  in a single call (search engine ``search_pro_jina``).
* **Web Search API** -- ``POST /paas/v4/web_search`` returns raw structured
  results (title/url/summary) without an LLM answer (search engine
  ``search-prime``).

Grounding the answer works two ways, selected with ``--web-provider``:

* ``native`` (default) -- Z.ai's own Web Search in Chat surface: the
  ``web_search`` tool is attached to the chat call, which searches and answers
  in one shot. This is the surface described above, and it still borrows
  ``glm_search`` for the API config, SDK client, and source formatting.
* ``tavily`` / ``parallel`` -- an external provider (``tools/tavily_search.py``
  / ``tools/parallel_search.py``) is searched first and its results are passed
  to the chat as context, exactly as ``tools/deepseek.py`` does. This lets the
  same question be compared across providers on identical evidence; the shared
  provider plumbing lives in ``tools/web_search.py``.

A third mode, ``--tool-call``, lets Z.ai drive the search itself the way
``tools/deepseek.py`` does: the prompt goes straight to the model with a
``web_search`` function declaration backed by the external provider, Z.ai
chooses the query, and (for a fair comparison with the search-first mode)
exactly one search runs. It therefore needs an external ``--web-provider``;
``native`` already searches with Z.ai's own tool, so the two are mutually
exclusive.

Two approaches are demonstrated, differing in the implementation (``requests``
vs the official ``zai-sdk``). Each one covers both the Z.ai chat call and, when
an external provider is selected, that provider's own implementation:

1. ``requests-chat`` -- Z.ai chat via raw HTTP (native tool, or grounded).
2. ``sdk-chat``      -- Z.ai chat via the ``zai-sdk`` (native, or grounded).

Environment variables (see the project ``.env``):

    ZAI_API_KEY       Z.ai API key.
    ZAI_MODEL         Model name (default: ``glm-5.3-Flash``).
    TAVILY_API_KEY    Tavily key (needed for ``--web-provider tavily``).
    PARALLEL_API_KEY  Parallel key (needed for ``--web-provider parallel``).

Usage::

    python tools/glm.py --approach requests-chat --prompt "Who won Euro 2024?"
    python tools/glm.py --approach sdk-chat
    python tools/glm.py --web-provider tavily --approach sdk-chat
    python tools/glm.py --web-provider parallel

    # Let Z.ai call the web search itself via a tool call (external provider):
    python tools/glm.py --tool-call --web-provider parallel
    python tools/glm.py --tool-call --web-provider tavily --approach sdk-chat

    # Recency/scope: widen or disable the search window, and let the model run
    # more than one search before it must answer (--max-searches):
    python tools/glm.py --web-provider tavily --time-range month
    python tools/glm.py --web-provider parallel --news 3 --live
    python tools/glm.py --tool-call --web-provider tavily --max-searches 3

    # Standalone Web Search API, without the chat step:
    python tools/glm_search.py --approach sdk
"""

import argparse
import json

# The Z.ai API config and the standalone Web Search API live in their own
# module so they can be reused -- and run on their own -- without this chat
# wrapper, the same split ``tools/deepseek.py`` uses for Tavily/Parallel.
# ``tools/web_search.py`` holds the external-provider abstraction shared with
# ``tools/deepseek.py`` (Tavily/Parallel, selected with ``--web-provider``).
# Running ``python tools/glm.py`` puts ``tools/`` on ``sys.path``, so the bare
# imports resolve; importing this module as ``tools.glm`` needs the fallback.
try:  # ``python tools/glm.py``
    import common
    import grounded_runner
    import glm_search
    import llm_providers
    import llm_chat
    import search_format
    import tool_call
    import web_search
except ImportError:  # ``import tools.glm``
    from tools import common
    from tools import grounded_runner
    from tools import glm_search
    from tools import llm_providers
    from tools import llm_chat
    from tools import search_format
    from tools import tool_call
    from tools import web_search

# The base URL is shared with ``tools/glm_search.py``; credentials and the
# model are resolved lazily so importing this module has no configuration side
# effects.
ZAI_BASE_URL = glm_search.ZAI_BASE_URL
ZAI_CHAT_URL = f"{ZAI_BASE_URL}/chat/completions"
DEFAULT_ZAI_MODEL = "glm-5.3-Flash"

# Grounding sources selectable through ``--web-provider``: Z.ai's own
# ``web_search`` chat tool (``native``) or an external provider whose results
# feed the chat, the way ``tools/deepseek.py`` does. The external-provider
# registry and its default result caps live in ``tools/web_search.py``; Z.ai's
# standalone Web Search API (``glm``) is left out because ``native`` already
# covers Z.ai here.
WEB_PROVIDERS = ("native",) + tuple(
    provider for provider in web_search.WEB_PROVIDERS if provider != "glm"
)
DEFAULT_WEB_PROVIDER = "native"

# A question that benefits from live search grounding.
DEFAULT_PROMPT = common.DEFAULT_PROMPT


def _api_key() -> str:
    return common.environment_value("ZAI_API_KEY")


def _model() -> str:
    return common.environment_value("ZAI_MODEL", DEFAULT_ZAI_MODEL)


def _build_web_search_tool(query: str) -> dict:
    """Build the ``web_search`` tool entry for the chat-completions request."""
    return {
        "type": "web_search",
        "web_search": {
            # The chat tool only supports the "search_pro_jina" engine.
            "search_engine": "search_pro_jina",
            # A non-empty search_query forces the search to run for this query.
            "search_query": query,
            "enable": True,
            # Return the raw search results in the response (for citation info).
            "search_result": True,
        },
    }


# --------------------------------------------------------------------------- #
# Z.ai chat (requests + SDK)
# --------------------------------------------------------------------------- #
def zai_chat_requests(
    messages: list,
    tools: list | None = None,
    tool_choice: str | None = None,
) -> dict:
    """Call /chat/completions via raw HTTP with the given messages and tools.

    The native grounding path passes Z.ai's ``web_search`` tool; the
    external-provider path sends plain messages whose context is the provider's
    results; the ``--tool-call`` path passes the shared ``web_search`` function
    tool together with ``tool_choice``.
    """
    return llm_chat.chat_completions(
        ZAI_CHAT_URL,
        _api_key(),
        _model(),
        messages,
        tools=tools,
        tool_choice=tool_choice,
        name="Z.ai",
        api_key_name="ZAI_API_KEY",
    )


def zai_chat_sdk(
    messages: list,
    tools: list | None = None,
    tool_choice: str | None = None,
):
    """Call /chat/completions via the official Z.ai SDK.

    The SDK client builder and its "zai-sdk not installed" hint are shared from
    ``tools/glm_search.py``, which needs the same client for ``--approach sdk``.
    """
    client = glm_search._get_zai_client()

    kwargs = {}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice or "auto"
    return client.chat.completions.create(
        model=_model(),
        messages=messages,
        stream=False,
        **kwargs,
    )


def _adjust_tool_call(message) -> dict:
    """Normalise an SDK chat message to the dict the shared tool-call driver reads.

    ``tool_call.answer_with_tool_call`` expects a plain ``message`` mapping, so
    the typed Z.ai SDK message is flattened here (``glm_search._field`` reads
    plain dicts and typed objects alike). ``tool_calls`` is omitted when empty so
    the message can be sent straight back to the SDK on the next turn.
    """
    tool_calls = []
    for call in glm_search._field(message, "tool_calls") or []:
        function = glm_search._field(call, "function") or {}
        tool_calls.append(
            {
                "id": glm_search._field(call, "id"),
                "type": glm_search._field(call, "type") or "function",
                "function": {
                    "name": glm_search._field(function, "name"),
                    "arguments": glm_search._field(function, "arguments"),
                },
            }
        )
    adjusted_msg = {
        "role": glm_search._field(message, "role") or "assistant",
        "content": glm_search._field(message, "content"),
    }
    if tool_calls:
        adjusted_msg["tool_calls"] = tool_calls
    return adjusted_msg


def _chat_requests(messages, tools=None, tool_choice=None) -> dict:
    """One Z.ai chat turn via HTTP; returns the assistant ``message`` dict.

    The ``chat`` callable passed to ``tool_call.answer_with_tool_call`` in
    ``--tool-call`` mode (``--approach requests-chat``).
    """
    return llm_chat.chat_turn(
        ZAI_CHAT_URL,
        _api_key(),
        _model(),
        messages,
        tools=tools,
        tool_choice=tool_choice,
        name="Z.ai",
        api_key_name="ZAI_API_KEY",
    )


def _chat_sdk(messages, tools=None, tool_choice=None) -> dict:
    """One Z.ai chat turn via the SDK; returns the assistant ``message`` dict.

    The SDK counterpart of ``_chat_requests`` (``--approach sdk-chat``).
    """
    response = zai_chat_sdk(messages, tools=tools, tool_choice=tool_choice)
    return _adjust_tool_call(response.choices[0].message)


def _answer_messages_requests(messages: list) -> str:
    """Answer grounded messages through Z.ai's HTTP chat implementation."""
    return llm_chat.chat_content(zai_chat_requests(messages))


def _answer_messages_sdk(messages: list) -> str:
    """Answer grounded messages through Z.ai's SDK chat implementation."""
    return zai_chat_sdk(messages).choices[0].message.content


def build_llm(approach: str) -> llm_providers.LlmProvider:
    """Bind the chosen Z.ai transport behind the shared LLM interface."""
    if approach == "requests":
        return llm_providers.LlmProvider(
            name="Z.ai",
            model=_model(),
            answer_messages=_answer_messages_requests,
            chat_turn=_chat_requests,
            supports_native_search=True,
        )
    if approach == "sdk":
        return llm_providers.LlmProvider(
            name="Z.ai",
            model=_model(),
            answer_messages=_answer_messages_sdk,
            chat_turn=_chat_sdk,
            supports_native_search=True,
        )
    raise ValueError(f"Unknown approach: {approach!r}")


# --------------------------------------------------------------------------- #
# Native grounding: Z.ai's own web_search chat tool
# --------------------------------------------------------------------------- #
def approach_native_requests(prompt: str) -> None:
    """Web Search in Chat (Z.ai's own tool), via raw HTTP."""
    print(f"\nAsking Z.ai ({_model()}) with web search for: {prompt!r}")
    data = zai_chat_requests(
        [{"role": "user", "content": prompt}],
        tools=[_build_web_search_tool(prompt)],
    )
    print("\n--- Z.ai answer ---")
    print(llm_chat.chat_content(data))

    print("\n--- Sources (pages read by the web_search tool) ---")
    glm_search.print_chat_sources(data)

    print("\n--- Raw response (to inspect citations/search results) ---")
    print(json.dumps(data, indent=2, ensure_ascii=False))


def approach_native_sdk(prompt: str) -> None:
    """Web Search in Chat (Z.ai's own tool), via the official Z.ai SDK."""
    print(f"\nAsking Z.ai ({_model()}) with the web_search tool via SDK...")
    response = zai_chat_sdk(
        [{"role": "user", "content": prompt}],
        tools=[_build_web_search_tool(prompt)],
    )
    print("\n--- Z.ai answer ---")
    print(response.choices[0].message.content)

    # The typed SDK response is accepted as-is: the shared extractor reads the
    # same keys from typed objects and plain dicts (the SDK's model_dump is
    # unusable, see ``glm_search._result_dict``).
    print("\n--- Sources (pages read by the web_search tool) ---")
    glm_search.print_chat_sources(response)


# --------------------------------------------------------------------------- #
# External grounding: Tavily / Parallel results passed to the chat
# --------------------------------------------------------------------------- #
def _grounded_requests(prompt: str, provider) -> None:
    """Search the bound provider (requests), then a grounded Z.ai answer."""
    print(f"\nAsking Z.ai ({_model()})...")
    answer = grounded_runner.GroundedAnswerRunner(
        build_llm("requests"), provider
    ).search_first(prompt)
    print("\n--- Z.ai answer ---")
    print(answer.text)


def _grounded_sdk(prompt: str, provider) -> None:
    """Search the bound provider (SDK), then answer grounded via the Z.ai SDK."""
    print(f"\nAsking Z.ai ({_model()}) via SDK...")
    answer = grounded_runner.GroundedAnswerRunner(
        build_llm("sdk"), provider
    ).search_first(prompt)
    print("\n--- Z.ai answer ---")
    print(answer.text)


# --------------------------------------------------------------------------- #
# Model-driven search: the model calls the external provider via a tool call
# --------------------------------------------------------------------------- #
def _require_external_provider(web_provider: str) -> None:
    """Reject ``--tool-call`` with a provider that cannot back the function."""
    tool_call.require_external_provider(
        web_provider,
        (DEFAULT_WEB_PROVIDER,),
        "--tool-call needs an external --web-provider (tavily, parallel); "
        f"{DEFAULT_WEB_PROVIDER!r} already searches with Z.ai's own tool.",
    )


def _run_tool_call_approach(prompt: str, provider, max_searches: int) -> None:
    """Let Z.ai drive up to ``max_searches`` provider searches itself.

    The prompt goes straight to the model through the shared driver
    (``tool_call.run_tool_call``), backed by the bound external provider. The
    ``chat`` callable is Z.ai's own HTTP/SDK chat, matching the bound approach.
    """
    grounded_runner.GroundedAnswerRunner(
        build_llm(provider.approach), provider
    ).print_tool_call(prompt, max_searches=max_searches)


# --------------------------------------------------------------------------- #
# Approaches
# --------------------------------------------------------------------------- #
def approach_requests_chat(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    tool_call: bool = False,
    max_searches: int = 1,
    **search_options,
) -> None:
    """Z.ai chat via raw HTTP: native, grounded, or model-driven tool call."""
    if web_provider == DEFAULT_WEB_PROVIDER and not tool_call:
        search_format.print_banner(
            "Approach: requests-chat (Z.ai chat + native web_search tool)"
        )
        approach_native_requests(prompt)
        return
    if tool_call:
        _require_external_provider(web_provider)
    provider = web_search.bind_provider(
        web_provider, approach="requests", **search_options
    )
    if tool_call:
        _run_tool_call_approach(prompt, provider, max_searches)
    else:
        _grounded_requests(prompt, provider)


def approach_sdk_chat(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    tool_call: bool = False,
    max_searches: int = 1,
    **search_options,
) -> None:
    """Z.ai chat via the SDK: native, grounded, or model-driven tool call."""
    if web_provider == DEFAULT_WEB_PROVIDER and not tool_call:
        search_format.print_banner(
            "Approach: sdk-chat (ZaiClient chat + native web_search tool)"
        )
        approach_native_sdk(prompt)
        return
    if tool_call:
        _require_external_provider(web_provider)
    provider = web_search.bind_provider(
        web_provider, approach="sdk", **search_options
    )
    if tool_call:
        _run_tool_call_approach(prompt, provider, max_searches)
    else:
        _grounded_sdk(prompt, provider)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test a web-search-grounded prompt against Z.ai (GLM), "
        "with Z.ai's own web_search tool or an external provider."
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
        help="Grounding source: Z.ai's own web_search chat tool (native) or "
        "external provider whose results feed the chat (default: %(default)s)",
    )
    parser.add_argument(
        "--approach",
        choices=[
            "requests-chat",
            "sdk-chat",
        ],
        default="requests-chat",
        help="Which implementation to exercise, for the Z.ai chat and (with "
        "an external provider) the provider search (default: %(default)s)",
    )
    parser.add_argument(
        "--tool-call",
        action="store_true",
        help="Let Z.ai call the web search itself via a web_search function "
        "backed by the external --web-provider: the prompt goes straight to "
        "the model, which decides what to search (needs a non-native provider)",
    )
    parser.add_argument(
        "--max-searches",
        type=int,
        default=1,
        help="With --tool-call, how many provider searches the model may run "
        "before it must answer (default: %(default)s)",
    )
    web_search.add_search_option_arguments(parser)
    return parser.parse_args()


def main() -> int:
    common.load_environment()
    args = parse_arguments()
    approaches = {
        "requests-chat": approach_requests_chat,
        "sdk-chat": approach_sdk_chat,
    }
    options = {
        "web_provider": args.web_provider,
        "tool_call": args.tool_call,
        "max_searches": args.max_searches,
        **web_search.search_option_values(args),
    }

    approaches[args.approach](args.prompt, **options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

