"""
Web-search provider selection for the generic LLM client (see ``llm.py``).

This is the configuration half of web search: which provider may be used, how
the Settings page validates it against the selected LLM provider, and the
model-driven search budget. The query paths that actually perform the search
(the native Responses API call and the external tool-call search) live in
``llm.py`` next to the chat turns, and read the settings below.

Configuration is driven by environment variables (used as defaults) and can be
overridden at runtime from the Settings page (in-memory, per-process):

    LLM_USE_WEB_SEARCH  "1"/"true" to use web search for the WIG20 lookup.
                  Defaults to enabled; when disabled the refresh fails.
    LLM_WEB_PROVIDER  Web-search provider, also selectable on the Settings page:
                  - native: built-in web search for OpenAI and Z.ai.
                  - tavily / parallel / glm: an external provider (from
                    ``tools``) the model calls itself through the shared
                    tool-call driver, using the provider's SDK.
                  Defaults to ``native``.
    LLM_MAX_SEARCHES  Model-driven search budget: how many times the model may
                  call the search tool before it must answer (the tools'
                  ``--max-searches``). Defaults to 1; the Settings page accepts
                  1-10.
"""
import os

# The external web-search providers are owned by the ``tools`` package registry;
# their labels are read from there so adding a provider in ``tools`` makes it
# appear on the Settings page without touching this module. Only "native" (the
# OpenAI built-in tool) is defined here, because it is a property of the LLM
# endpoint rather than of a search provider.
from llm_research import web_search as _tools_web_search

LLM_USE_WEB_SEARCH = os.environ.get("LLM_USE_WEB_SEARCH", "1").lower() in ("1", "true", "yes")

# Web-search providers offered in the Settings page. "native" uses the selected
# model provider's built-in web search; the
# rest are the external providers registered in ``llm_research.web_search``, whose
# results the model fetches itself through the shared tool-call driver.
LLM_WEB_PROVIDERS = {
    "native": {"label": "(built-in web search)"},
    **{
        provider.name: {"label": provider.label or provider.name}
        for provider in _tools_web_search.PROVIDERS.values()
    },
}

# Environment default for the web-search provider, used until the Settings page
# overrides it (in-memory, like the provider/model in ``llm.py``).
_ENV_WEB_PROVIDER = os.environ.get("LLM_WEB_PROVIDER", "native")
_selected_web_provider = None

NATIVE_WEB_PROVIDER = "native"

# Model-driven search budget (the tools' ``--max-searches``): how many times the
# model may call the provider before it must answer. The limit bounds the
# Settings page input so a typo cannot request a runaway number of billed
# searches.
DEFAULT_MAX_SEARCHES = 1
MAX_SEARCHES_LIMIT = 10
_ENV_MAX_SEARCHES = os.environ.get("LLM_MAX_SEARCHES", str(DEFAULT_MAX_SEARCHES))
_selected_max_searches = None


def get_llm_web_provider():
    """Return the selected web-search provider key (runtime override or env).

    Normalized to lowercase so a stale/typo'd ``LLM_WEB_PROVIDER`` value cannot
    trip the ``LLM_WEB_PROVIDERS`` lookup.
    """
    provider = _selected_web_provider or _ENV_WEB_PROVIDER
    return (provider or "").strip().lower()


def validate_web_provider(provider, web_provider, *, model=None):
    """Raise ``ValueError`` unless ``web_provider`` can back ``provider``.

    ``native`` uses built-in web search, so it only exists
    on LLM providers whose registry entry declares ``native_web_search`` (the
    server's ``llm.LLM_PROVIDERS``); the others must search through an external
    provider instead. The external providers (``tavily``/``parallel``/``glm``,
    from the ``tools`` registry) work with any LLM provider.
    """
    if web_provider not in LLM_WEB_PROVIDERS:
        raise ValueError(f"Unknown web search provider: {web_provider!r}")
    if web_provider == NATIVE_WEB_PROVIDER and not _llm_supports_native(provider):
        raise ValueError(
            f"The {NATIVE_WEB_PROVIDER!r} web search option "
            f"cannot be used with the {provider!r} LLM "
            "provider; choose an external provider (tavily, parallel or glm)."
        )
    if web_provider == NATIVE_WEB_PROVIDER:
        from . import llm

        models = llm.LLM_PROVIDERS[provider].get("native_web_search_models")
        if model is None and provider == llm.get_llm_provider():
            model = llm.get_llm_model()
        if models and model not in models:
            raise ValueError(f"The native web search option cannot be used with the {model!r} model; "
                             f"choose {', '.join(models)} or an external web search provider.")


def _llm_supports_native(provider):
    """Whether the LLM provider's registry entry declares a native search tool."""
    # Imported on demand: ``llm.py`` imports this module for the web-search
    # settings, so a module-level import here would be circular.
    from . import llm

    entry = llm.LLM_PROVIDERS.get(provider) or {}
    return bool(entry.get("native_web_search"))


def set_llm_web_provider(provider):
    """Override the web-search provider selected in the Settings page.

    Validated against the currently selected LLM provider (see
    :func:`validate_web_provider`). Raises ``ValueError``.
    """
    global _selected_web_provider
    # Imported on demand: ``llm.py`` imports this module for the web-search
    # settings, so a module-level import here would be circular.
    from . import llm

    validate_web_provider(llm.get_llm_provider(), provider)
    _selected_web_provider = provider


def _coerce_max_searches(value):
    """Return ``value`` as an in-range search budget, or raise ``ValueError``."""
    try:
        searches = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"Max searches must be a whole number: {value!r}") from None
    if not 1 <= searches <= MAX_SEARCHES_LIMIT:
        raise ValueError(
            f"Max searches must be between 1 and {MAX_SEARCHES_LIMIT}: {searches}"
        )
    return searches


def get_llm_max_searches():
    """Return the model-driven search budget (runtime override or env default).

    An unparsable environment value falls back to ``DEFAULT_MAX_SEARCHES`` so a
    typo cannot stop the lookup from running.
    """
    if _selected_max_searches is not None:
        return _selected_max_searches
    try:
        return _coerce_max_searches(_ENV_MAX_SEARCHES)
    except ValueError:
        return DEFAULT_MAX_SEARCHES


def set_llm_max_searches(max_searches):
    """Override the search budget selected in the Settings page.

    Raises ``ValueError`` when ``max_searches`` is not a whole number between 1
    and ``MAX_SEARCHES_LIMIT``.
    """
    global _selected_max_searches
    _selected_max_searches = _coerce_max_searches(max_searches)


def set_web_settings(provider, web_provider=None, max_searches=None, *, model=None, before_apply=None):
    """Validate and store the web-search settings submitted by the Settings page.

    ``provider`` is the LLM provider the form selected, because the web-provider
    choice depends on it (see :func:`validate_web_provider`).
    ``web_provider``/``max_searches`` may be ``None``, in which case the
    currently selected value is kept (and validated against ``provider``).

    Returns ``(web_provider, max_searches)``. Raises ``ValueError`` for an
    unsupported provider/web-provider pair or an out-of-range ``max_searches``,
    leaving both settings unchanged.
    """
    global _selected_web_provider, _selected_max_searches

    web_provider = get_llm_web_provider() if web_provider is None else web_provider
    validate_web_provider(provider, web_provider, model=model)
    if max_searches is None:
        max_searches = get_llm_max_searches()
    else:
        max_searches = _coerce_max_searches(max_searches)

    if before_apply is not None:
        before_apply(web_provider, max_searches)
    _selected_web_provider = web_provider
    _selected_max_searches = max_searches
    return web_provider, max_searches
