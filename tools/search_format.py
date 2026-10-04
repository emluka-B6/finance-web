#!/usr/bin/env python3
"""Shared console formatting for web-search results.

``tools/tavily_search.py``, ``tools/parallel_search.py``,
``tools/glm_search.py``, ``tools/web_search.py`` and the ``tools/deepseek.py``/
``tools/glm.py`` wrappers all print lists of sources. Keeping the layout here
makes the tools agree on how a single source is rendered: a numbered block with
aligned ``date``/``url``/``text`` fields, and a blank line between blocks so
consecutive sources do not run into one another. The ``=``-framed approach
banner every tool heads its output with is shared here too (``print_banner``).

The DeepSeek wrapper prints the same blocks without their ``text`` field
(``include_text=False``), because source content is sent to the model as
context, not dumped to the console.

Every field is collapsed onto a single line first: scraped titles and content
often arrive with embedded newlines and indentation (e.g. ``"\n        St. Louis
Fed"``), which would otherwise break the block layout.

This file is deliberately neither ``tavily.py`` nor ``parallel.py``: ``tools/``
lands on ``sys.path`` whenever a script in it is run, and either name would
shadow the installed provider SDK (see the notes in those two modules).
"""

DEFAULT_MAX_CHARS = 600

# Width of the ``=``-framed banner every tool prints to head its console output.
BANNER_WIDTH = 70


def print_banner(label: str, width: int = BANNER_WIDTH) -> None:
    """Print a ``=``-framed banner, the header every tool's output starts with.

    ``label`` is printed verbatim between the rules; callers pass the full
    ``"Approach: ..."`` line. Shared so ``tools/tavily_search.py``,
    ``tools/parallel_search.py``, ``tools/glm_search.py``, ``tools/web_search.py``
    and the ``tools/deepseek.py``/``tools/glm.py``/``tools/gpt.py`` wrappers all
    render the same frame instead of repeating ``print("=" * 70)``.
    """
    rule = "=" * width
    print(rule)
    print(label)
    print(rule)


def _one_line(value) -> str:
    """Collapse every whitespace run (newlines, tabs, indentation) into a space."""
    if value is None:
        return ""
    return " ".join(str(value).split())


def source_block(
    index: int,
    title: str = "",
    date=None,
    url: str = "",
    note=None,
    text: str | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    """Render one numbered source block as a string.

    ``note`` is an optional extra field (Tavily's relevance ``score``). ``text``
    is omitted entirely when ``None``, which is how the DeepSeek wrapper lists
    sources without printing their content. All fields are collapsed onto one
    line so scraped markup cannot break the layout.
    """
    lines = [
        f"[{index}] {_one_line(title)}",
        f"    date : {_one_line(date) or 'None'}",
        f"    url  : {_one_line(url)}",
    ]
    if note is not None:
        lines.append(f"    note : {_one_line(note)}")
    if text is not None:
        lines.append(f"    text : {_one_line(text)[:max_chars]}")
    return "\n".join(lines)


def print_sources(
    sources,
    max_chars: int = DEFAULT_MAX_CHARS,
    include_text: bool = True,
) -> None:
    """Print ``sources`` as numbered blocks separated by a blank line.

    ``sources`` is any iterable of mappings with ``title``/``date``/``url`` keys
    plus optional ``note`` and ``text`` keys.
    """
    sources = list(sources)
    print(f"Sources found: {len(sources)}")
    for i, source in enumerate(sources, 1):
        print()
        print(
            source_block(
                i,
                title=source.get("title", ""),
                date=source.get("date"),
                url=source.get("url", ""),
                note=source.get("note"),
                text=source.get("text", "") if include_text else None,
                max_chars=max_chars,
            )
        )
