"""
Generic LLM client (OpenAI-compatible API).

Central place for LLM provider/model configuration and request helpers so any
feature (not just the WIG20 constituents lookup) can talk to an LLM.

Provider/model/API-key configuration and every request helper live here: the
chat turns and the web-search query paths (OpenAI or Z.ai built-in search, or
an external provider the model drives itself). The HTTP requests are delegated
to the shared helpers in ``llm_research`` so the server does not keep a second copy of
that plumbing, and the web-search *settings* (which providers are offered, how
they are validated, the search budget) live in ``llm_web.py``, which this module
reads them from.

Configuration is driven by environment variables (used as defaults) and can be
overridden at runtime from the Settings page (in-memory, per-process):

    LLM_API_KEY   API key (required for LLM requests).
    LLM_PROVIDER  Provider key selecting the OpenAI-compatible base URL.
                  - openai:   https://api.openai.com/v1
                  - deepseek: https://api.deepseek.com/v1
                  - zai:      https://api.z.ai/api/paas/v4
    LLM_MODEL     Model name. Defaults to the first model of the provider.

The web-search settings (``LLM_USE_WEB_SEARCH``, ``LLM_WEB_PROVIDER`` and
``LLM_MAX_SEARCHES``) are documented in ``llm_web.py``.
"""
import os
from dataclasses import replace

from llm_research import (
    _tool_call,
    chat_adapters,
    glm,
    grounded_runner,
    llm_chat,
    llm_providers,
    llm_responses,
    openai_responses,
    web_search,
    web_sources,
)

# The web-search settings: which providers are offered, how a selection is
# validated against the current LLM provider, and the model-driven search
# budget. Only those settings live there; the query paths below are this
# module's own.
from .llm_web import get_llm_max_searches, get_llm_web_provider, set_web_settings

# LLM providers offered in the Settings page. Each is OpenAI-compatible and
# pins the base URL to the selected provider, so picking a provider in the UI
# automatically selects the right endpoint. Every provider fact lives in its
# single registry entry, so adding a provider means adding one dict here:
#
#   * label              -- display name used in the UI and console output.
#   * base_url           -- the OpenAI-compatible endpoint base.
#   * models             -- the models offered in the Settings page (the first
#                           is the provider default).
#   * api_key_env        -- the environment variable carrying the API key.
#   * native_web_search  -- whether the provider offers a built-in web-search
#                           tool (drives ``llm_web.validate_web_provider``).
LLM_PROVIDERS = {
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.2-astra"],
        "api_key_env": "OPENAI_API_KEY",
        "native_web_search": True,
    },
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com",
        # deepseek-chat is the non-reasoning model (fast, cheap) and is the
        # right default for simple "return a JSON array" lookups. The others
        # are reasoning models that spend a long time in reasoning_content
        # before emitting the final answer, so they need a generous timeout.
        "models": ["deepseek-chat", "deepseek-flash", "deepseek-v4-pro"],
        "api_key_env": "DEEPSEEK_API_KEY",
        # DeepSeek ships no official Python SDK (its API is OpenAI-compatible).
        "native_web_search": False,
    },
    "zai": {
        "label": "Z.ai",
        "base_url": "https://api.z.ai/api/paas/v4",
        "models": ["glm-5", "glm-5.1", "glm-5.2", "glm-5.3-flash", "glm-5.3"],
        "api_key_env": "ZAI_API_KEY",
        "native_web_search": True,
    },
}

# Environment defaults, used until the Settings page overrides them.
_ENV_PROVIDER = os.environ.get("LLM_PROVIDER", "zai")
_ENV_MODEL = os.environ.get("LLM_MODEL", "glm-5")
LLM_API_KEY = os.environ.get(LLM_PROVIDERS[_ENV_PROVIDER]["api_key_env"]) or os.environ.get("LLM_API_KEY")

# Runtime overrides set via the Settings page (in-memory "python variables").
# When None, the environment defaults above are used.
_selected_provider = None
_selected_model = None
_selected_api_key = None


def get_llm_provider():
    """Return the selected LLM provider key (runtime override or env default).

    Normalized to lowercase so a stray ``LLM_PROVIDER=DeepSeek`` (or a typo in
    the Settings page) cannot trigger a ``KeyError`` from the provider dicts,
    which are keyed by lowercase names.
    """
    provider = _selected_provider or _ENV_PROVIDER
    return (provider or "").strip().lower()


def get_llm_model():
    """Return the selected model (runtime override, env default, or provider default)."""
    if _selected_model:
        return _selected_model
    if _ENV_MODEL:
        return _ENV_MODEL
    return LLM_PROVIDERS[get_llm_provider()]["models"][0]


def get_llm_base_url():
    """Return the OpenAI-compatible base URL for the selected provider."""
    return LLM_PROVIDERS[get_llm_provider()]["base_url"]

def get_configured_api_key(provider):
    """Return the API key for the specified provider (from its registry env var)."""
    entry = LLM_PROVIDERS.get(provider)
    if entry is None:
        return None
    return os.environ.get(entry["api_key_env"])

def set_llm_settings(provider, model, web_provider=None, max_searches=None, *, before_apply=None):
    """Override the LLM defaults selected in the Settings page.

    The Settings form submits the provider/model together with the web-search
    provider and the search budget, so they are validated as a unit and stored
    only once every value is acceptable: a rejected combination (for example
    DeepSeek with the native OpenAI tool) leaves all of them unchanged.
    ``web_provider``/``max_searches`` may be ``None``, in which case the
    currently selected value is kept (and validated against the new provider).

    Raises ``ValueError`` for an unknown provider/model, an unsupported
    provider/web-provider pair, or an out-of-range ``max_searches``.

    The web-search settings are stored by ``llm_web.set_web_settings`` (see
    ``llm_web.py``).
    """
    global _selected_provider, _selected_model, LLM_API_KEY

    if provider not in LLM_PROVIDERS:
        raise ValueError(f"Unknown LLM provider: {provider!r}")
    if model not in LLM_PROVIDERS[provider]["models"]:
        raise ValueError(f"Unknown model {model!r} for provider {provider!r}")

    # Validates both web-search values before storing either, so a rejected
    # pair/budget leaves the web settings untouched as well.
    set_web_settings(provider, web_provider, max_searches, before_apply=before_apply)

    LLM_API_KEY = get_configured_api_key(provider) or os.environ.get("LLM_API_KEY")
    _selected_provider = provider
    _selected_model = model


def get_llm_api_key() -> str | None:
    """Return the API key (runtime override, or the environment default)."""
    return _selected_api_key or LLM_API_KEY


def get_llm_api_key_override():
    return _selected_api_key


def set_llm_api_key(api_key):
    """Override the LLM API key selected in the Settings page.

    An empty/blank value clears the override, falling back to ``LLM_API_KEY``.
    """
    global _selected_api_key
    _selected_api_key = (api_key or "").strip() or None


# --------------------------------------------------------------------------- #
# Chat turns (provider SDK where one exists, requests otherwise)
# --------------------------------------------------------------------------- #
def _require_api_key() -> str:
    """Return the configured LLM API key, raising the shared wording if unset."""
    api_key = get_llm_api_key()
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not set. Add it to .env first.")
    return api_key


def _chat_turn(messages, tools=None, tool_choice=None):
    """One OpenAI-compatible chat turn, returning the assistant ``message``.

    The ``chat`` callable the shared tool-call driver expects (see
    ``llm_research.tool_call``). Each provider's official SDK is used where one
    exists (OpenAI, Z.ai); DeepSeek ships no Python SDK, so its turn stays on
    ``requests``.
    """
    provider = get_llm_provider()
    backend = os.getenv("LLM_CHAT_BACKEND", "default")
    if backend == "langchain":
        from llm_research.langchain_adapters import build_langchain_chat, langchain_chat_turn

        model = build_langchain_chat(provider, get_llm_model(), _require_api_key(), get_llm_base_url())
        return langchain_chat_turn(model, messages, tools=tools, tool_choice=tool_choice)
    if backend != "default":
        raise ValueError("LLM_CHAT_BACKEND must be default or langchain")
    if provider == "deepseek":
        # Use the same provider-bound Requests path as external web search.
        return _llm_provider().chat_turn(messages, tools=tools, tool_choice=tool_choice)
    chat = chat_adapters.build_chat(
        provider, get_llm_model(), _require_api_key(), get_llm_base_url()
    )
    return chat(messages, tools=tools, tool_choice=tool_choice)


def _llm_provider():
    """Bind the selected provider for the shared tool-call runner."""
    backend = os.getenv("LLM_CHAT_BACKEND", "default")
    if backend not in {"default", "langchain"}:
        raise ValueError("LLM_CHAT_BACKEND must be default or langchain")

    provider = llm_chat.ChatProvider[get_llm_provider().upper()]
    adapter = (
        llm_providers.LlmAdapter.REQUESTS
        if provider is llm_chat.ChatProvider.DEEPSEEK
        else llm_providers.LlmAdapter.SDK
    )
    bound = llm_providers.create_llm_provider(
        provider, adapter, model=get_llm_model(), api_key=_require_api_key()
    )
    if backend == "langchain":
        # The shared factory binds SDK/requests only; retain the app's optional
        # LangChain chat turn for the tool-call runner.
        return replace(bound, chat_turn=_chat_turn)
    return bound


def _query_chat(prompt):
    """Plain chat-completions call (no web search).

    Uses the selected provider's SDK where one exists (see ``_chat_turn``); only
    the URL, key and model are the server's own.
    """
    print(f"Querying OpenAI-compatible chat API: {get_llm_base_url()}")
    if os.getenv("LLM_CHAT_BACKEND", "default") == "langchain":
        from llm_research.langchain_adapters import build_langchain_research

        client = build_langchain_research(
            get_llm_provider(), get_llm_model(), _require_api_key(), get_llm_base_url()
        )
        return client.research(prompt).answer.text or ""
    message = _chat_turn([{"role": "user", "content": prompt}])
    return message.get("content") or ""


# --------------------------------------------------------------------------- #
# Web-search query paths (native Responses API, or model-driven external tool)
# --------------------------------------------------------------------------- #
# The web-search settings (which provider, which budget) come from ``llm_web``;
# these are the requests that use them.
#
def _query_with_external_web_search(prompt, *, web_provider=None, max_searches=None,
                                    include_source_text=False, **search_options):
    """Let the model search an external provider itself, then return the answer.

    The provider is called through its SDK, and the exchange is orchestrated by
    the shared grounded runner (``llm_research.grounded_runner``): its
    ``tool_call`` flow delegates to the shared tool-call driver, which hands the
    model a ``web_search`` function backed by the bound provider. The runner's
    CLI ``print_tool_call`` variant is deliberately not used, so the server does
    not print its banner/answer blocks. The results are not fetched first and
    passed in as context ("grounded" mode is not used here). The model may run
    up to ``get_llm_max_searches()`` searches (configured on the Settings page)
    before it must answer.

    Returns ``(content, cited, searched)``; an external provider exposes the
    pages it read but no citations, so ``cited`` is always empty.
    """
    bound_web_provider = web_search.bind_provider(web_provider or get_llm_web_provider(), 
                                                  approach="sdk", **search_options)
    if max_searches is None:
        max_searches = get_llm_max_searches()
    print(
        f"Querying {get_llm_model()} with the {bound_web_provider.name} web_search tool "
        f"(approach: {bound_web_provider.approach}, max searches: {max_searches})..."
    )
    if include_source_text:
        provider = _llm_provider()
        searched = []

        def record(response):
            searched.extend(dict(url=result.url, title=result.title, text=result.text)
                            for result in response.results if result.url)

        content = _tool_call.answer_with_tool_call(
            prompt, provider.chat_turn, bound_web_provider,
            max_searches=max_searches, on_search=record,
        )
        return content, [], searched

    answer = grounded_runner.LlmSearchRunner(
        _llm_provider(), bound_web_provider
    ).tool_call(prompt, max_searches=max_searches)
    
    cited, searched = web_sources.extract_sources(answer, provider="external")
    return answer.text, cited, searched


def _query_with_web_search(prompt, *, web_provider=None, max_searches=None, **search_options):
    """Web-search the prompt and return ``(content, cited, searched)``.

    Dispatches on the web provider chosen in the Settings page: ``native`` uses
    the selected LLM provider's built-in search, while the
    external providers (``tavily``/``parallel``/``glm``) are searched by the
    model itself through the shared tool-call driver.
    """
    web_provider = web_provider or get_llm_web_provider()
    if web_provider == "native":
        return _query_with_native_web_search(prompt)
    return _query_with_external_web_search(
        prompt, web_provider=web_provider, max_searches=max_searches, **search_options
    )


def _query_with_native_web_search(prompt):
    provider = get_llm_provider()
    if provider == "zai":
        return _query_with_zai_native_web_search(prompt)
    if provider != "openai":
        raise RuntimeError(f"Native web search is not supported by {provider!r}.")
    return _query_with_openai_native_web_search(prompt)


def _query_with_zai_native_web_search(prompt):
    """Use the GLM CLI's native tool with the server's selected model and key."""
    data = llm_chat.chat_completions(
        llm_chat.ChatProvider.ZAI,
        _require_api_key(),
        get_llm_model(),
        [{"role": "user", "content": prompt}],
        tools=[glm._build_web_search_tool(prompt)],
    )
    cited, searched = web_sources.extract_sources(data, provider="zai")
    return llm_chat.chat_content(data), cited, searched


def _query_with_openai_native_web_search(prompt):
    """OpenAI Responses API with the web search tool. Returns (content, cited, searched)."""
    if "openai.com" not in get_llm_base_url():
        raise RuntimeError("Web search is only supported with the OpenAI endpoint.")

    url = f"{get_llm_base_url().rstrip('/')}/responses"
    print(f"Querying OpenAI Responses API with web search: {url}")

    data = llm_responses.responses_completions(
        _require_api_key(),
        get_llm_model(),
        prompt,
        tools=[{"type": "web_search"}],
        # Force a search instead of leaving it to the model's judgement.
        tool_choice={"type": "web_search"},
        # Return every source read by the tool, for citation diagnostics.
        include=["web_search_call.action.sources"],
        base_url=get_llm_base_url(),
    )
    cited, searched = web_sources.extract_sources(data, provider="openai")
    content = openai_responses.extract_response_text(data)
    return content, cited, searched

