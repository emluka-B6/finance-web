#!/usr/bin/env python3
"""Parse OpenAI Responses API payloads (shared by ``server`` and ``tools``).

The Responses API (``POST /v1/responses``) returns the assistant's answer and
the web-search sources in one JSON payload. Two very different callers read that
payload:

* ``server/llm.py`` -- the WIG20 constituents lookup grounds its answer in web
  search and then dedupes/filters the returned URLs (``server/wig20.py``).
* ``tools/gpt.py`` -- the comparison CLI prints the cited and searched URLs.

Both used to carry their own copy of the same three helpers
(``_extract_urls``/``_extract_sources``, ``_source_entry``,
``_extract_response_text``). This module holds the single implementation so the
two cannot drift; each caller keeps only its own post-processing (the
``server/wig20.py`` ``_dedupe_by_hostname``/``_filter_noise``, the CLI's
``_print_sources``).

The functions are pure (dict in, dict/str out) and import nothing from the rest
of ``tools``, so both packages can import this module without a cycle. Because
``server`` is launched with the project root on ``sys.path`` (see
``python -m server.app`` in the README), it imports this as
``from tools import openai_responses``. Tool CLI modules import siblings through
the same explicit package namespace.
"""

from urllib.parse import urlparse


def source_entry(src):
    """Normalize a web-search source/annotation dict into a URL entry.

    Returns ``{"url": str, "title": str, "hostname": str}``. The hostname is
    taken from the payload when present and otherwise derived from the URL, with
    a leading ``www.`` stripped so the same site groups together.
    """
    url = src.get("url") or ""
    hostname = (src.get("hostname") or "").lower().lstrip("www.")
    if not hostname:
        hostname = urlparse(url).netloc.lower().lstrip("www.")
    return {"url": url, "title": src.get("title") or "", "hostname": hostname}


def extract_sources(data):
    """Collect URLs from an OpenAI Responses API payload.

    Returns a tuple ``(cited, searched)`` of :func:`source_entry` dicts:

    * ``searched`` are every source the web-search tool retrieved
      (``web_search_call.action.sources``);
    * ``cited`` are the URLs referenced in the assistant's final answer
      (``url_citation`` annotations).
    """
    searched = []
    for item in data.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "web_search_call":
            for src in (item.get("action") or {}).get("sources", []) or []:
                if isinstance(src, dict) and src.get("url"):
                    searched.append(source_entry(src))

    cited = []
    for item in data.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for block in item.get("content", []) or []:
                if not isinstance(block, dict):
                    continue
                for ann in block.get("annotations", []) or []:
                    if isinstance(ann, dict) and ann.get("url"):
                        cited.append(source_entry(ann))

    return cited, searched


def extract_response_text(data):
    """Extract the assistant's text from an OpenAI Responses API payload.

    Prefers the computed ``output_text`` field and otherwise concatenates the
    ``output_text``/``text`` blocks of the ``message`` output items.
    """
    if data.get("output_text"):
        return data["output_text"]

    parts = []
    for item in data.get("output", []) or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for block in item.get("content", []) or []:
            if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                parts.append(block.get("text", ""))
    return "".join(parts)
