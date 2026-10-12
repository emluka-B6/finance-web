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
    """One immutable bag of search options threaded from the CLI to a provider.

    The single option value object passed to a provider's ``search``/
    ``describe``. It carries the shared knobs (``max_results``, ``queries``,
    ``time_range``) plus the per-provider knobs (``topic``, ``mode``,
    ``after_date``, ``live``, ``location``); each provider reads only the fields
    it uses, so the shared orchestration never has to name a provider-specific
    option.
    """

    max_results: int | None = None
    queries: tuple[str, ...] = ()
    time_range: str | None = None
    topic: str | None = None
    mode: str | None = None
    after_date: str | None = None
    live: bool = False
    location: str | None = None