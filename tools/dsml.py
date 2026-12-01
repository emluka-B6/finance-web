#!/usr/bin/env python3
"""Recover DeepSeek DSML tool calls emitted as plain text.

DeepSeek's thinking-mode models (e.g. ``deepseek-v4-pro``) occasionally render a
tool call as plain text in ``message.content`` instead of filling in the
structured ``message.tool_calls`` the OpenAI schema defines. The text uses
DeepSeek's own DSML markup -- one ``invoke`` element per call, each carrying
``parameter`` children -- with every tag introduced by a token built from the
fullwidth vertical bar (U+FF5C). This mirrors the reference encoder shipped with
the model (``encoding/encoding_dsv32.py`` in the DeepSeek-V3.2 repo), so a call
that arrives as text is recovered here rather than let through raw as the
answer. Tag names vary slightly across model versions (``function_calls`` vs
``tool_calls``), so both wrappers are accepted and angle brackets are optional.

Extracted from ``tools/web_search.py``: this is a pure string parser that
depends only on ``json`` and ``re``, so it lives on its own and can be reused
(and tested) without pulling in the web-search provider plumbing. The shared
tool-call driver in ``tools/web_search.py`` calls ``dsml_tool_calls`` here.

This module imports nothing from the rest of ``tools``, so any module can import
it without an import cycle; running ``python tools/deepseek.py`` puts ``tools/``
on ``sys.path``, so a bare ``import dsml`` resolves.
"""

import json
import re

# DeepSeek's DSML token: ``|DSML|`` built from the fullwidth vertical bar.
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
    + r"[\s_]*(?:(?:function|tool)[\s_]+)?calls\s*>?"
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
