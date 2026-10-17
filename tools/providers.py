#!/usr/bin/env python3
"""The ``WebSearchProvider`` interface implemented by every web-search provider.

``tools/web_search.py`` used to branch on the provider name (``if web_provider
== "tavily": ... elif web_provider == "parallel": ...``) in half a dozen places
-- search dispatch, result normalisation, console output, the grounded-prompt
summary. Those branches are really *provider behaviour*, so they belong on the
provider itself. This module defines the single interface that behaviour sits
behind; the concrete providers live next to the code they describe:

* ``tools/tavily_search.py``  -> ``TavilyProvider``
* ``tools/parallel_search.py`` -> ``ParallelProvider``
* ``tools/glm_search.py``     -> ``GlmProvider``

``tools/web_search.py`` keeps a registry of those instances and dispatches to
them, so there is one implementation of each provider-specific decision instead
of a scattered name switch. A provider is the only place that knows its native
result keys, its search parameters and how its payload is rendered.

Only ``search`` and ``to_sources`` are abstract: they are what every provider
must provide. The console/summary hooks have sensible no-op defaults, so a
provider that has nothing to print (Z.ai returns only raw results) simply does
not override them.

This module imports nothing from the rest of ``tools``, so providers and the
shared module can import it without an import cycle. Running
``python tools/tavily_search.py`` puts ``tools/`` on ``sys.path``, so the bare
``import providers`` resolves; importing a provider module as ``tools.x`` needs
the package fallback there.
"""

from abc import ABC, abstractmethod


class WebSearchProvider(ABC):
    """One web-search provider behind a provider-agnostic interface.

    Concrete providers are instantiated once into the registry kept by
    ``tools/web_search.py`` (``PROVIDERS``), keyed by ``name`` and selected on
    the command line with ``--web-provider``.
    """

    #: Provider key used on the command line (``--web-provider``).
    name: str = ""
    #: Human-readable label shown in UIs (the server Settings page derives its
    #: web-provider options from these, so a new provider needs no server edit).
    label: str = ""
    #: Result cap used when the caller does not pass an explicit ``max_results``.
    default_max_results: int = 5

    @abstractmethod
    def search(
        self,
        prompt: str,
        *,
        approach: str = "requests",
        options=None,
    ) -> dict:
        """Run one search and return the provider's native payload.

        ``options`` is the immutable option bag chosen on the command line
        (``tools/models.py`` ``SearchOptions``); each provider reads only the
        fields it uses and ignores the rest, so ``web_search.BoundProvider``
        forwards the single object without naming any provider-specific knob.
        ``approach`` selects the provider-local implementation (``"requests"``
        or ``"sdk"``); ``options.max_results`` falls back to
        ``default_max_results``.
        """

    @abstractmethod
    def to_sources(self, payload: dict) -> list:
        """Map a native payload onto the shared ``title``/``date``/``url``/``text`` shape.

        The canonical keys are ``title``, ``date``, ``url`` and ``text``; a
        provider may add its own display-only keys (Tavily's ``note`` score), but
        the four canonical keys are what the grounded prompts and tool messages
        read.
        """

    def summary(self, payload: dict, max_chars: int = 600) -> None:
        """Print the provider's own short answer, if it returns one.

        Only Tavily returns an LLM-generated ``answer``; Parallel and Z.ai
        return only raw results, so the default does nothing.
        """
        return None

    def usage(self, payload: dict) -> None:
        """Print provider billing/validation metadata, if it reports any.

        Only Parallel reports billed ``usage``/``warnings``; the default does
        nothing.
        """
        return None

    def describe(self, *, options=None) -> str:
        """Return the provider-specific option line for the search banner.

        ``BoundProvider.run_search`` prints this line under the ``Searching ...``
        heading (Tavily's time range/topic, Parallel's mode/after_date/live).
        ``options`` is the same ``SearchOptions`` bag passed to ``search``.
        Returning ``""`` omits the line.
        """
        return ""

    def answer_text(self, payload: dict):
        """Return the provider's own short answer, or ``None``.

        Used when serialising results for a ``tool`` message: only Tavily's
        ``answer`` is worth forwarding to the model.
        """
        return None

    def add_arguments(self, parser) -> None:
        """Add this provider's own CLI flags to a wrapper's ``argparse`` parser.

        Called by ``web_search.add_search_option_arguments`` so each provider
        contributes its native knobs (Tavily's ``--topic``, Parallel's
        ``--mode``/``--news``/``--after-date``/``--live``/``--location``)
        without the shared module knowing them. Adding a provider therefore no
        longer touches ``tools/web_search.py``. The default adds nothing.
        """
        return None

    def option_values(self, args) -> dict:
        """Return this provider's search-option kwargs from parsed CLI args.

        Called by ``web_search.search_option_values``; the returned mapping is
        merged into the shared option set (``max_results``/``time_range``)
        before it reaches ``bind_provider``. The default contributes nothing.
        """
        return {}
