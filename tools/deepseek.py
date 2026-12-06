#!/usr/bin/env python3
"""Test a web-search-grounded prompt against DeepSeek via Tavily, Parallel or GLM.

DeepSeek's API has no built-in web-search tool, so live results are pulled from
an external web-search provider and passed to DeepSeek as context. The provider
plumbing -- registry, normalisation, ``search_web``, console output, and the
grounding messages -- lives in ``llm_research.web_search`` and is shared with
``tools/glm.py``, which grounds Z.ai the same way. Three providers are
supported and selected with ``--web-provider``:

* ``tavily``   -- ``llm_research.tavily_search``; returns results plus a short
  LLM-generated ``answer``.
* ``parallel`` -- ``llm_research.parallel_search``; returns relevance-ranked
  ``excerpts`` but no answer, so only the raw results feed DeepSeek.
* ``glm``      -- ``llm_research.glm_search``; Z.ai's standalone Web Search API
  returns raw ``content`` but no answer, so only the raw results feed DeepSeek.

Two approaches are demonstrated, differing only in how the web provider is called
(``requests`` vs its SDK); both finish with a grounded DeepSeek answer:

1. ``requests-chat`` -- provider via ``requests``, then a grounded DeepSeek answer.
2. ``sdk-chat``      -- provider via its SDK, then a grounded DeepSeek answer.

Either approach can also let DeepSeek drive the search itself: with
``--tool-call`` the prompt goes straight to the model together with a
``web_search`` function declaration, and DeepSeek chooses the query. To keep the
two modes directly comparable, exactly one search runs in either mode: the tool
is forced once, that single call goes through the selected web provider, and its
results are returned to the model as a ``tool`` message before it answers. The
provider implementation (``requests`` or the SDK) still follows ``--approach``;
the web provider itself still follows ``--web-provider``. Without ``--tool-call`` the
provider is searched first and its results are passed to DeepSeek as context,
exactly as before.

DeepSeek chat stays on ``requests`` in every approach because DeepSeek ships no
official Python SDK (its API is OpenAI-compatible). Raw web provider results, without
DeepSeek, are printed by the web provider modules themselves, so they are not
duplicated here.

Environment variables (see the project ``.env``):

    TAVILY_API_KEY    Tavily search API key (needed for ``--web-provider tavily``).
    PARALLEL_API_KEY  Parallel search API key (needed for ``--web-provider parallel``).
    ZAI_API_KEY       Z.ai API key (needed for ``--web-provider glm``).
    DEEPSEEK_API_KEY  DeepSeek API key.
    DEEPSEEK_MODEL    Model name (default: ``deepseek-v4-pro``).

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

    # Raw web provider results only, without DeepSeek:
    python -m llm_research.tavily_search --approach sdk
    python -m llm_research.parallel_search --approach sdk
    python -m llm_research.glm_search --approach sdk
"""

import argparse

if __package__ in (None, ""):  # Support ``python tools/deepseek.py``.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# The web provider registry, normalisation, console output and the shared tool-call
# driver live in their own modules so they can be reused -- and run on their own
# -- without this DeepSeek wrapper, and so ``tools/glm.py``/``tools/gpt.py``
# ground their models through the same code.
from tools import common, llm_cli
from llm_research import llm_chat, llm_providers, web_search

DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"

# Web-search providers selectable through ``--web-provider``; the registry and
# the per-provider default result caps live in ``llm_research.web_search``, shared
# with ``tools/glm.py``.
WEB_PROVIDERS = web_search.WEB_PROVIDERS
DEFAULT_WEB_PROVIDER = web_search.DEFAULT_WEB_PROVIDER

# A question DeepSeek cannot answer from its training data alone, forcing it to
# rely on the live provider results we provide.
DEFAULT_PROMPT = common.DEFAULT_PROMPT


def _api_key() -> str:
    return common.environment_value("DEEPSEEK_API_KEY")


def _model() -> str:
    return llm_cli.resolve_model("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)


# --------------------------------------------------------------------------- #
# DeepSeek chat (requests)
# --------------------------------------------------------------------------- #
def _answer_messages(messages: list) -> str:
    """Answer pre-built grounded messages through DeepSeek chat."""
    data = llm_chat.chat_completions(
        DEEPSEEK_CHAT_URL,
        _api_key(),
        _model(),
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
        _api_key(),
        _model(),
        messages,
        tools=tools,
        tool_choice=tool_choice,
        name="DeepSeek",
        api_key_name="DEEPSEEK_API_KEY",
    )


def build_llm(approach: str = "requests") -> llm_providers.LlmProvider:
    """Bind DeepSeek transport details behind the shared LLM interface.

    DeepSeek ships no official Python SDK, so both approaches ride the same
    ``requests`` transport; the ``approach`` argument exists only to match the
    shared CLI harness's ``build_llm(approach_key)`` contract.
    """
    return llm_providers.LlmProvider(
        name="DeepSeek",
        model=_model(),
        answer_messages=_answer_messages,
        chat_turn=_post_chat,
    )


# --------------------------------------------------------------------------- #
# CLI (shared harness: tools/llm_cli.py)
# --------------------------------------------------------------------------- #
SPEC = llm_cli.LlmCliSpec(
    name="DeepSeek",
    description="Test a web-search-grounded prompt against DeepSeek "
    "via Tavily, Parallel or GLM.",
    model=_model,
    build_llm=build_llm,
    web_providers=WEB_PROVIDERS,
    default_web_provider=DEFAULT_WEB_PROVIDER,
    web_provider_help="Web-search provider feeding DeepSeek "
    "(default: %(default)s)",
    supports_queries=True,
)


def parse_arguments() -> argparse.Namespace:
    return llm_cli.parse_arguments(SPEC)


def main() -> int:
    return llm_cli.main(SPEC)


if __name__ == "__main__":
    raise SystemExit(main())
