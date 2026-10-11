"""Normalized domain models shared by LLM and web-search orchestration.

Provider SDKs and HTTP APIs keep their native payloads at the integration
boundary.  Code above that boundary works with these small immutable models,
which prevents provider-specific keys such as ``link`` versus ``url`` from
leaking into grounding and presentation code.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SearchResult:
    """One provider-independent web-search result."""

    title: str
    url: str
    text: str
    date: str | None = None


@dataclass(frozen=True)
class SearchResponse:
    """Normalized search output, retaining native data for diagnostics."""

    results: tuple[SearchResult, ...]
    answer: str | None = None
    raw_payload: dict = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True)
class LlmAnswer:
    """A normalized LLM answer with optional source lists."""

    text: str
    cited_sources: tuple[dict, ...] = ()
    searched_sources: tuple[dict, ...] = ()
    raw_response: dict | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class SearchOptions:
    """Options shared by the comparison CLIs before provider translation."""

    max_results: int | None = None
    queries: tuple[str, ...] = ()
    time_range: str | None = None
    topic: str | None = None
    mode: str | None = None
    after_date: str | None = None
    live: bool = False
    location: str | None = None