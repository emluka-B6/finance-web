#!/usr/bin/env python3
"""Web search via Z.ai (GLM) -- the standalone Web Search API.

Extracted from ``tools/glm.py`` so the Z.ai search plumbing can be reused -- and
exercised on its own -- without dragging in the chat/grounded-answer code,
mirroring ``tools/tavily_search.py`` and ``tools/parallel_search.py``.

Z.ai has two search surfaces:

* **Web Search in Chat** -- a ``web_search`` tool on
  ``POST /paas/v4/chat/completions`` makes the model answer with cited sources
  in a single call (search engine ``search_pro_jina``); that surface lives in
  ``tools/glm.py``.
* **Web Search API** -- ``POST /paas/v4/web_search`` returns raw structured
  results (title/link/content) without an LLM answer (search engine
  ``search-prime``); that is what this module exposes.

Two search implementations are provided; ``tools/glm.py`` reuses this module's
result formatting to print the sources its chat search read, while running this
module exercises the standalone API on its own and prints the raw results:

1. ``requests`` -- raw ``POST https://api.z.ai/api/paas/v4/web_search``.
2. ``sdk``      -- the ``zai-sdk`` SDK (``client.web_search.web_search``).

Environment variables (see the project ``.env``):

    ZAI_API_KEY  Z.ai API key (required).

Usage::

    python tools/glm_search.py --approach requests --prompt "Who won Euro 2024?"
    python tools/glm_search.py --approach sdk --max-results 10
"""

import argparse
import os

import requests
from dotenv import load_dotenv

# Shared result formatting, so this tool prints sources the same way as
# ``tools/tavily_search.py``, ``tools/parallel_search.py`` and
# ``tools/deepseek.py``. Running ``python tools/glm_search.py`` puts ``tools/``
# on ``sys.path``, so the bare import resolves; importing this module as
# ``tools.glm_search`` needs the fallback below.
try:  # ``python tools/glm_search.py``
    import common
    import providers
    import search_format
except ImportError:  # ``import tools.glm_search``
    from tools import common
    from tools import providers
    from tools import search_format

# Load .env into os.environ before reading keys, mirroring server/app.py.
load_dotenv()

ZAI_API_KEY = os.environ.get("ZAI_API_KEY", "")
ZAI_BASE_URL = "https://api.z.ai/api/paas/v4"
ZAI_WEB_SEARCH_URL = f"{ZAI_BASE_URL}/web_search"

# The standalone API accepts 1-50 results and defaults to 10; 5 keeps the
# console output and credit use in line with ``tools/tavily_search.py``.
DEFAULT_MAX_RESULTS = 5
MAX_RESULTS_CAP = 50

# The same question the other tools ask, so providers can be compared directly.
DEFAULT_PROMPT = common.DEFAULT_PROMPT


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _get_zai_client():
    """Build a ``ZaiClient``, with a helpful hint if the SDK isn't installed.

    Shared with ``tools/glm.py``, whose SDK chat approach needs the same client.
    """
    return common.build_sdk_client(
        "zai", "ZaiClient", "zai-sdk",
        ZAI_API_KEY, "ZAI_API_KEY",
    )


def _field(obj, name, default=None):
    """Read ``name`` from a plain mapping or a typed (SDK) object alike."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _result_dict(result) -> dict:
    """Normalize one Z.ai result (dict or typed SDK model) to a plain dict.

    Z.ai's SDK models defer building their Pydantic serializer
    (``defer_build=True``), so ``model_dump()`` raises there; reading the known
    attributes is the reliable path.
    """
    if isinstance(result, dict):
        return result
    return {
        "title": _field(result, "title", "") or "",
        "link": _field(result, "link", "") or "",
        "content": _field(result, "content", "") or "",
        "media": _field(result, "media", "") or "",
        "publish_date": _field(result, "publish_date", "") or "",
    }


def _result_list(results) -> list:
    """Coerce a single result or a list/tuple of results into a list."""
    if results is None:
        return []
    if isinstance(results, (list, tuple)):
        return list(results)
    return [results]


def _result_source(result) -> dict:
    """Map one Z.ai search result onto the shared title/date/url/text keys.

    The standalone API returns ``link``/``publish_date``; results embedded in a
    chat response carry ``media`` but no publication date.
    """
    result = _result_dict(result)
    return {
        "title": result.get("title", ""),
        "date": result.get("publish_date"),
        "url": result.get("link", ""),
        # Z.ai often returns an empty ``media``; skip the field in that case.
        "note": result.get("media") or None,
        "text": result.get("content", ""),
    }


def _result_sources(results) -> list:
    """Map an iterable of raw Z.ai results onto the shared source shape."""
    return [_result_source(result) for result in results]


def search_results(search_payload) -> list:
    """Return the raw ``search_result`` entries from a standalone payload."""
    return _result_list(_field(search_payload, "search_result"))


def chat_search_results(chat_payload) -> list:
    """Return the search results embedded in a chat ``web_search`` response.

    A non-streaming Web Search in Chat call reports the pages it read in a
    top-level ``web_search`` list; a tool-call shaped (streaming) response
    instead nests ``search_result`` entries under the message's ``tool_calls``
    (Z.ai's ``WebSearchMessageToolCall``). Both are checked -- a single tool
    call carries either one result or a list -- and flattened here. The payload
    may be a plain dict (requests) or a typed SDK response.
    """
    results = _result_list(_field(chat_payload, "web_search"))
    choices = _field(chat_payload, "choices") or []
    if choices:
        message = _field(choices[0], "message") or {}
        for tool_call in _field(message, "tool_calls") or []:
            results.extend(_result_list(_field(tool_call, "search_result")))
    return results


def print_sources(search_payload: dict) -> None:
    """Print each standalone Z.ai result as a numbered, separated source block."""
    search_format.print_sources(_result_sources(search_results(search_payload)))


def print_chat_sources(chat_payload: dict) -> None:
    """Print the sources embedded in a chat ``web_search`` response.

    ``tools/glm.py`` calls this so its grounded answers list the pages the tool
    read with the same layout as the standalone search (and the other
    providers).
    """
    search_format.print_sources(_result_sources(chat_search_results(chat_payload)))


def to_sources(search_payload: dict) -> list:
    """Map Z.ai results onto the shared title/date/url/text source shape.

    Reuses ``_result_source`` (which already reads ``link``/``publish_date`` and
    tolerates typed SDK results); the display-only ``note`` (``media``) field is
    dropped so the canonical four keys match the other providers.
    """
    return [
        {key: value for key, value in source.items() if key != "note"}
        for source in _result_sources(search_results(search_payload))
    ]


# --------------------------------------------------------------------------- #
# Z.ai search (requests + SDK)
# --------------------------------------------------------------------------- #
def zai_web_search_api_requests(
    query: str, max_results: int = DEFAULT_MAX_RESULTS
) -> dict:
    """Search the web with Z.ai using a raw ``requests`` POST.

    Z.ai's standalone Search API is ``POST /paas/v4/web_search`` with a Bearer
    token and the ``search-prime`` engine. It returns raw structured results
    under ``search_result`` instead of an LLM-generated answer.
    """
    if not ZAI_API_KEY:
        raise RuntimeError("ZAI_API_KEY is not set. Add it to .env first.")

    response = requests.post(
        ZAI_WEB_SEARCH_URL,
        headers={
            "Authorization": f"Bearer {ZAI_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            # The standalone API uses the "search-prime" engine.
            "search_engine": "search-prime",
            "search_query": query,
            # Z.ai names the result cap "count".
            "count": max_results,
        },
        timeout=60,
    )
    if not response.ok:
        raise RuntimeError(f"Z.ai returned {response.status_code}: {response.text}")
    return response.json()


def zai_web_search_api_sdk(
    query: str, max_results: int = DEFAULT_MAX_RESULTS
) -> dict:
    """Search the web with Z.ai using the ``zai-sdk``."""
    client = _get_zai_client()
    result = client.web_search.web_search(
        search_engine="search-prime",
        search_query=query,
        count=max_results,
    )
    # Return the same shape as the requests path. The typed response cannot be
    # dumped (see ``_result_dict``), so normalize it attribute by attribute.
    return {
        "search_result": [
            _result_dict(item)
            for item in _result_list(_field(result, "search_result"))
        ]
    }


def search(
    query: str, approach: str = "requests", max_results: int = DEFAULT_MAX_RESULTS
) -> dict:
    """Dispatch to the ``"requests"`` or ``"sdk"`` Z.ai implementation."""
    if approach == "requests":
        return zai_web_search_api_requests(query, max_results=max_results)
    if approach == "sdk":
        return zai_web_search_api_sdk(query, max_results=max_results)
    raise ValueError(f"Unknown approach: {approach!r} (use 'requests' or 'sdk')")


# --------------------------------------------------------------------------- #
# Provider (the provider-agnostic interface used by tools/web_search.py)
# --------------------------------------------------------------------------- #
class GlmProvider(providers.WebSearchProvider):
    """Z.ai's standalone Web Search API behind the shared provider interface.

    Z.ai returns only raw results (no answer, no usage) and its standalone API
    has no recency control, so the recency/scope knobs are ignored here and the
    default no-op hooks cover the console/summary behaviour.
    """

    name = "glm"
    default_max_results = DEFAULT_MAX_RESULTS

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
        """Search Z.ai's standalone API; only the query and cap apply."""
        return search(
            prompt,
            approach=approach,
            max_results=(
                max_results if max_results is not None else self.default_max_results
            ),
        )

    def to_sources(self, payload: dict) -> list:
        return to_sources(payload)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run_search(
    query: str, approach: str = "requests", max_results: int = DEFAULT_MAX_RESULTS
) -> None:
    """Search Z.ai and print the raw results (no LLM step)."""
    search_format.print_banner(
        f"Approach: {approach}-search (Z.ai {approach}, raw results)"
    )

    print(f"\nSearching Z.ai Web Search API ({approach}) for:\n {query!r}")
    search_payload = search(query, approach=approach, max_results=max_results)
    print("\n--- Sources ---")
    print_sources(search_payload)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search the web with Z.ai (requests or the zai-sdk)."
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
        help="Z.ai implementation to exercise (default: %(default)s)",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=DEFAULT_MAX_RESULTS,
        help=f"Results to request, API cap {MAX_RESULTS_CAP} (default: %(default)s)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    print()
    run_search(args.prompt, approach=args.approach, max_results=args.max_results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

