#!/usr/bin/env python3
"""Test a web-search-grounded prompt against DeepSeek via Tavily, Parallel or GLM.

DeepSeek's API has no built-in web-search tool, so live results are pulled from
an external web-search provider and passed to DeepSeek as context. The provider
plumbing -- registry, normalisation, ``search_web``, console output, and the
grounding messages -- lives in ``tools/web_search.py`` and is shared with
``tools/glm.py``, which grounds Z.ai the same way. Three providers are
supported and selected with ``--web-provider``:

* ``tavily``   -- ``tools/tavily_search.py``; returns results plus a short
  LLM-generated ``answer``.
* ``parallel`` -- ``tools/parallel_search.py``; returns relevance-ranked
  ``excerpts`` but no answer, so only the raw results feed DeepSeek.
* ``glm``      -- ``tools/glm_search.py``; Z.ai's standalone Web Search API
  returns raw ``content`` but no answer, so only the raw results feed DeepSeek.

Two approaches are demonstrated, differing only in how the provider is called
(``requests`` vs its SDK); both finish with a grounded DeepSeek answer:

1. ``requests-chat`` -- provider via ``requests``, then a grounded DeepSeek answer.
2. ``sdk-chat``      -- provider via its SDK, then a grounded DeepSeek answer.

Either approach can also let DeepSeek drive the search itself: with
``--tool-call`` the prompt goes straight to the model together with a
``web_search`` function declaration, and DeepSeek chooses the query. To keep the
two modes directly comparable, exactly one search runs in either mode: the tool
is forced once, that single call goes through the selected provider, and its
results are returned to the model as a ``tool`` message before it answers. The
provider implementation (``requests`` or the SDK) still follows ``--approach``;
the provider itself still follows ``--web-provider``. Without ``--tool-call`` the
provider is searched first and its results are passed to DeepSeek as context,
exactly as before.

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

    # Let DeepSeek call the web search itself via a tool call:
    python tools/deepseek.py --tool-call --prompt "Who won Euro 2024?"
    python tools/deepseek.py --tool-call --web-provider parallel --approach sdk-chat

    # Recency/scope: widen or disable the search window, and let the model run
    # more than one search before it must answer (--max-searches):
    python tools/deepseek.py --web-provider tavily --time-range month
    python tools/deepseek.py --web-provider parallel --news 3 --live
    python tools/deepseek.py --tool-call --web-provider tavily --max-searches 3

    # Raw provider results only, without DeepSeek:
    python tools/tavily_search.py --approach sdk
    python tools/parallel_search.py --approach sdk
    python tools/glm_search.py --approach sdk
"""

import argparse
import os

from dotenv import load_dotenv

# The provider registry, normalisation, console output and the shared tool-call
# driver live in their own modules so they can be reused -- and run on their own
# -- without this DeepSeek wrapper, and so ``tools/glm.py``/``tools/gpt.py``
# ground their models through the same code. Running ``python tools/deepseek.py``
# puts ``tools/`` on ``sys.path``, so the bare imports resolve; importing this
# module as ``tools.deepseek`` from the project root needs the fallback below.
try:  # ``python tools/deepseek.py``
    import common
    import grounded_runner
    import llm_providers
    import llm_chat
    import tool_call
    import web_search
except ImportError:  # ``import tools.deepseek``
    from tools import common
    from tools import grounded_runner
    from tools import llm_providers
    from tools import llm_chat
    from tools import tool_call
    from tools import web_search

# Load .env into os.environ before reading keys, mirroring server/app.py.
load_dotenv()

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro")

# Web-search providers selectable through ``--web-provider``; the registry and
# the per-provider default result caps live in ``tools/web_search.py``, shared
# with ``tools/glm.py``.
WEB_PROVIDERS = web_search.WEB_PROVIDERS
DEFAULT_WEB_PROVIDER = web_search.DEFAULT_WEB_PROVIDER

# A question DeepSeek cannot answer from its training data alone, forcing it to
# rely on the live provider results we provide.
DEFAULT_PROMPT = common.DEFAULT_PROMPT


# --------------------------------------------------------------------------- #
# DeepSeek chat (requests)
# --------------------------------------------------------------------------- #
def deepseek_answer_requests(
    prompt: str,
    search_payload: dict,
    provider,
) -> str:
    """Ask DeepSeek to answer ``prompt`` grounded in ``search_payload``."""
    # The grounding instructions and context block are built by the bound
    # provider, so Z.ai receives the exact same prompt (see ``tools/glm.py``).
    system, user = provider.build_grounded_messages(prompt, search_payload)
    data = llm_chat.chat_completions(
        DEEPSEEK_CHAT_URL,
        DEEPSEEK_API_KEY,
        DEEPSEEK_MODEL,
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        name="DeepSeek",
        api_key_name="DEEPSEEK_API_KEY",
    )
    return llm_chat.chat_content(data)


def _answer_messages(messages: list) -> str:
    """Answer pre-built grounded messages through DeepSeek chat."""
    data = llm_chat.chat_completions(
        DEEPSEEK_CHAT_URL,
        DEEPSEEK_API_KEY,
        DEEPSEEK_MODEL,
        messages,
        name="DeepSeek",
        api_key_name="DEEPSEEK_API_KEY",
    )
    return llm_chat.chat_content(data)


# --------------------------------------------------------------------------- #
# DeepSeek chat turn (the ``chat`` callable for the shared tool-call driver)
# --------------------------------------------------------------------------- #
def _post_chat(messages: list, tools=None, tool_choice=None) -> dict:
    """POST one chat turn to DeepSeek and return the assistant ``message``.

    Passed as the ``chat`` callable to ``tool_call.answer_with_tool_call`` in
    ``--tool-call`` mode. Omitting ``tools`` produces a plain chat turn, which is
    how the final answer is requested after the single search is returned.
    """
    return llm_chat.chat_turn(
        DEEPSEEK_CHAT_URL,
        DEEPSEEK_API_KEY,
        DEEPSEEK_MODEL,
        messages,
        tools=tools,
        tool_choice=tool_choice,
        name="DeepSeek",
        api_key_name="DEEPSEEK_API_KEY",
    )


def build_llm() -> llm_providers.LlmProvider:
    """Bind DeepSeek transport details behind the shared LLM interface."""
    return llm_providers.LlmProvider(
        name="DeepSeek",
        model=DEEPSEEK_MODEL,
        answer_messages=_answer_messages,
        chat_turn=_post_chat,
    )



# --------------------------------------------------------------------------- #
# Approach runners (search-first vs model-driven)
# --------------------------------------------------------------------------- #
def _run_grounded_approach(prompt: str, provider) -> None:
    """Search with the bound provider, then ask DeepSeek to answer.

    The search-first mode: ``provider.run_search`` prints the banner, sources and
    usage, then the results ground the answer.
    """
    runner = grounded_runner.GroundedAnswerRunner(build_llm(), provider)
    print(f"\nAsking DeepSeek ({DEEPSEEK_MODEL})...")
    answer = runner.search_first(prompt)
    print("\n--- DeepSeek answer ---")
    print(answer.text)


def _run_tool_call_approach(prompt: str, provider, max_searches: int) -> None:
    """Let DeepSeek drive up to ``max_searches`` provider searches itself.

    The prompt goes straight to the model through the shared driver
    (``tool_call.run_tool_call``), which reuses ``_post_chat`` and prints the
    per-search banner, sources and usage.
    """
    grounded_runner.GroundedAnswerRunner(build_llm(), provider).print_tool_call(
        prompt, max_searches=max_searches
    )


def approach_requests_chat(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    queries=None,
    tool_call: bool = False,
    max_searches: int = 1,
    **search_options,
) -> None:
    """Provider via ``requests``, then a grounded DeepSeek answer.

    With ``tool_call`` the prompt goes straight to DeepSeek, which drives the
    ``requests``-based provider search itself. The provider is bound here, once,
    so every level below receives a single object.
    """
    provider = web_search.bind_provider(
        web_provider, approach="requests", queries=queries, **search_options
    )
    if tool_call:
        _run_tool_call_approach(prompt, provider, max_searches)
    else:
        _run_grounded_approach(prompt, provider)


def approach_sdk_chat(
    prompt: str,
    web_provider: str = DEFAULT_WEB_PROVIDER,
    queries=None,
    tool_call: bool = False,
    max_searches: int = 1,
    **search_options,
) -> None:
    """Provider via its SDK, then a grounded DeepSeek answer.

    With ``tool_call`` the prompt goes straight to DeepSeek, which drives the
    SDK-based provider search itself. The provider is bound here, once, so every
    level below receives a single object.
    """
    provider = web_search.bind_provider(
        web_provider, approach="sdk", queries=queries, **search_options
    )
    if tool_call:
        _run_tool_call_approach(prompt, provider, max_searches)
    else:
        _run_grounded_approach(prompt, provider)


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
        "--queries",
        default=None,
        help="Comma-separated keyword queries, used by the parallel provider "
        "only (default: the prompt itself)",
    )
    parser.add_argument(
        "--tool-call",
        action="store_true",
        help="Let DeepSeek call the web search itself via a web_search tool: "
        "the prompt goes straight to the model, which decides what to search "
        "(default: search first, then ground the answer)",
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
    args = parse_arguments()
    approaches = {
        "requests-chat": approach_requests_chat,
        "sdk-chat": approach_sdk_chat,
    }
    options = {
        "web_provider": args.web_provider,
        "queries": args.queries,
        "tool_call": args.tool_call,
        "max_searches": args.max_searches,
        **web_search.search_option_values(args),
    }

    approaches[args.approach](args.prompt, **options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
