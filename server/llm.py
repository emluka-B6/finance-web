"""
Generic LLM client (OpenAI-compatible API).

Central place for LLM provider/model configuration and request helpers so any
feature (not just the WIG20 constituents lookup) can talk to an LLM.

Provider/model/API-key configuration and every request helper live here: the
chat turns and the web-search query paths (OpenAI or Z.ai built-in search, or
an external provider the model drives itself). The HTTP requests are delegated
to the shared helpers in ``tools`` so the server does not keep a second copy of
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

# The request helpers are shared with the comparison CLIs in ``tools`` so the
# server does not keep a second copy of the plumbing; project root is on
# sys.path at runtime (the app is launched with ``python -m server.app``), so the
# ``tools`` package import resolves.
#   * tools/common.py           -- SDK class import with a pip-install hint.
#   * tools/llm_chat.py         -- OpenAI-compatible chat-completions requests.
#   * tools/llm_responses.py    -- OpenAI Responses API requests (web search).
#   * tools/openai_responses.py -- Responses API payload parsing (text, URLs).
#   * tools/web_search.py       -- external web-search provider registry/binding.
#   * tools/tool_call.py        -- the model-driven (tool-call) search driver
#                                  (kept importable here for the tests that
#                                  patch the shared driver).
#   * tools/grounded_runner.py  -- the provider-neutral search/tool-call runner.
#   * tools/llm_providers.py    -- the LLM adapter the runner drives.
from tools import (
    common,
    glm,
    glm_search,
    grounded_runner,
    llm_chat,
    llm_providers,
    llm_responses,
    openai_responses,
    tool_call,
    web_search,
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
#   * sdk                -- ``(module, class, pip-package)`` for the official
#                           SDK, or ``None`` when the provider ships none and
#                           chat turns fall back to the shared ``requests``
#                           helper (DeepSeek).
#   * sdk_base_url       -- whether the SDK client accepts ``base_url=``
#                           (OpenAI does; Z.ai's client does not need it).
#   * native_web_search  -- whether the provider offers a built-in web-search
#                           tool (drives ``llm_web.validate_web_provider``).
LLM_PROVIDERS = {
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "models": [ "gpt-4o", "gpt-5-mini", "gpt-5", "gpt-5.4-nano", "gpt-5.4-mini", "gpt-5.4"],
        "api_key_env": "OPENAI_API_KEY",
        "sdk": ("openai", "OpenAI", "openai"),
        "sdk_base_url": True,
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
        "sdk": None,
        "sdk_base_url": False,
        "native_web_search": False,
    },
    "zai": {
        "label": "Z.ai",
        "base_url": "https://api.z.ai/api/paas/v4",
        "models": ["glm-4.7-plus", "glm-5", "glm-5.1", "glm-5.2", "glm-5.3-flash", "glm-5.3"],
        "api_key_env": "ZAI_API_KEY",
        "sdk": ("zai", "ZaiClient", "zai-sdk"),
        "sdk_base_url": False,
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


def get_llm_api_key():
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
def _require_api_key():
    """Return the configured LLM API key, raising the shared wording if unset."""
    api_key = get_llm_api_key()
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not set. Add it to .env first.")
    return api_key


def _sdk_chat_turn(entry, messages, tools=None, tool_choice=None):
    """One chat turn via the provider's official SDK (single shared body).

    Both SDK-backed providers (OpenAI, Z.ai) differ only in the client class and
    whether it takes ``base_url`` -- both facts live in the provider registry
    entry. The assistant message is flattened by the shared
    ``llm_chat.chat_message_dict`` (Z.ai's models cannot be dumped; see
    ``tools/llm_chat.py``).
    """
    module_name, attr_name, package = entry["sdk"]
    # A RuntimeError (not SystemExit) so a missing SDK degrades the lookup
    # instead of terminating the scheduler thread or the request.
    client_class = common.import_sdk_class(module_name, attr_name, package,
                                           error=RuntimeError)
    client_kwargs = {"base_url": get_llm_base_url()} if entry["sdk_base_url"] else {}
    client = client_class(api_key=_require_api_key(), **client_kwargs)
    return llm_chat.sdk_chat_turn(
        client, get_llm_model(), messages, tools=tools, tool_choice=tool_choice
    )


def _chat_turn_sdk_openai(messages, tools=None, tool_choice=None):
    """One OpenAI chat turn via the official ``openai`` SDK."""
    return _sdk_chat_turn(
        LLM_PROVIDERS["openai"], messages, tools=tools, tool_choice=tool_choice
    )


def _chat_turn_sdk_zai(messages, tools=None, tool_choice=None):
    """One Z.ai chat turn via the official ``zai-sdk``."""
    return _sdk_chat_turn(
        LLM_PROVIDERS["zai"], messages, tools=tools, tool_choice=tool_choice
    )


def _chat_turn_requests(messages, tools=None, tool_choice=None):
    """One chat turn via the shared ``requests`` helper.

    DeepSeek ships no official Python SDK, so its turn goes through
    ``tools/llm_chat.py`` exactly as ``tools/deepseek.py`` does.
    """
    return llm_chat.chat_turn(
        f"{get_llm_base_url().rstrip('/')}/chat/completions",
        _require_api_key(),
        get_llm_model(),
        messages,
        tools=tools,
        tool_choice=tool_choice,
        name="LLM",
        api_key_name="LLM_API_KEY",
    )


def _chat_turn(messages, tools=None, tool_choice=None):
    """One OpenAI-compatible chat turn, returning the assistant ``message``.

    The ``chat`` callable the shared tool-call driver expects (see
    ``tools/tool_call.py``). Each provider's official SDK is used where one
    exists (OpenAI, Z.ai); DeepSeek ships no Python SDK, so its turn stays on
    ``requests``.
    """
    provider = get_llm_provider()
    backend = os.getenv("LLM_CHAT_BACKEND", "default")
    if backend == "langchain":
        if provider != "openai":
            raise ValueError("LLM_CHAT_BACKEND=langchain currently requires OpenAI")
        from llm_research.langchain_adapters import build_langchain_openai, langchain_chat_turn

        model = build_langchain_openai(get_llm_model(), _require_api_key(), get_llm_base_url())
        return langchain_chat_turn(model, messages, tools=tools, tool_choice=tool_choice)
    if backend != "default":
        raise ValueError("LLM_CHAT_BACKEND must be default or langchain")
    if provider == "openai":
        return _chat_turn_sdk_openai(messages, tools=tools, tool_choice=tool_choice)
    if provider == "zai":
        return _chat_turn_sdk_zai(messages, tools=tools, tool_choice=tool_choice)
    return _chat_turn_requests(messages, tools=tools, tool_choice=tool_choice)


def _answer_messages(messages):
    """Answer pre-built messages through the selected provider's chat turn.

    ``LlmProvider`` requires the callable even though the server only uses the
    tool-call flow (``LlmSearchRunner.tool_call`` calls ``LlmProvider.chat``);
    this is its plain, non-tool counterpart.
    """
    return _chat_turn(messages).get("content") or ""


def _llm_provider():
    """Bind the selected provider/model behind the shared ``LlmProvider``.

    ``LlmSearchRunner`` drives this adapter, exactly as the ``tools`` wrapper
    CLIs do. ``name`` is the human-readable provider label; the server never
    prints the CLI banners that use it (it calls ``tool_call``, not
    ``print_tool_call``).
    """
    provider = get_llm_provider()
    return llm_providers.LlmProvider(
        name=LLM_PROVIDERS[provider]["label"],
        model=get_llm_model(),
        answer_messages=_answer_messages,
        chat_turn=_chat_turn,
        supports_native_search=LLM_PROVIDERS[provider]["native_web_search"],
    )


def _query_chat(prompt):
    """Plain chat-completions call (no web search).

    Uses the selected provider's SDK where one exists (see ``_chat_turn``); only
    the URL, key and model are the server's own.
    """
    print(f"Querying OpenAI-compatible chat API: {get_llm_base_url()}")
    message = _chat_turn([{"role": "user", "content": prompt}])
    return message.get("content") or ""


# --------------------------------------------------------------------------- #
# Web-search query paths (native Responses API, or model-driven external tool)
# --------------------------------------------------------------------------- #
# The web-search settings (which provider, which budget) come from ``llm_web``;
# these are the requests that use them.
#
# The Responses API payload parsing is shared with tools/gpt.py via
# ``tools/openai_responses.py``; these aliases keep the module's existing
# ``_extract_urls``/``_source_entry``/``_extract_response_text`` names (used by
# server/tests/test_wig20.py) working unchanged.
_extract_urls = openai_responses.extract_sources
_source_entry = openai_responses.source_entry
_extract_response_text = openai_responses.extract_response_text


class _RecordingBoundProvider(web_search.BoundProvider):
    """A bound provider that records the sources each search returns.

    ``LlmSearchRunner.tool_call`` returns only the final answer text, but the
    WIG20 diagnostics also want the pages that were read. Recording them as the
    provider normalises each search keeps that data without changing the shared
    runner or driver.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sources = []

    def to_response(self, search_payload):
        response = super().to_response(search_payload)
        self.sources.extend(
            openai_responses.source_entry({"url": result.url, "title": result.title})
            for result in response.results
        )
        if not any(source.get("url") for source in self.sources):
            raise RuntimeError("web search returned no sources")
        return response


def _bind_recording_provider(web_provider):
    """Bind ``web_provider`` to the SDK approach, recording the searched sources."""
    bound = web_search.bind_provider(web_provider, approach="sdk")
    return _RecordingBoundProvider(
        bound.provider, approach=bound.approach, options=bound.options
    )


def _query_with_external_web_search(prompt, *, web_provider=None, max_searches=None):
    """Let the model search an external provider itself, then return the answer.

    The provider is called through its SDK, and the exchange is orchestrated by
    the shared grounded runner (``tools/grounded_runner.py``): its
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
    provider = _bind_recording_provider(web_provider or get_llm_web_provider())
    if max_searches is None:
        max_searches = get_llm_max_searches()
    print(
        f"Querying {get_llm_model()} with the {provider.name} web_search tool "
        f"(approach: {provider.approach}, max searches: {max_searches})..."
    )
    answer = grounded_runner.LlmSearchRunner(
        _llm_provider(), provider
    ).tool_call(prompt, max_searches=max_searches)
    return answer.text, [], list(provider.sources)


def _query_with_web_search(prompt, *, web_provider=None, max_searches=None):
    """Web-search the prompt and return ``(content, cited, searched)``.

    Dispatches on the web provider chosen in the Settings page: ``native`` uses
    the selected LLM provider's built-in search, while the
    external providers (``tavily``/``parallel``/``glm``) are searched by the
    model itself through the shared tool-call driver.
    """
    web_provider = web_provider or get_llm_web_provider()
    if web_provider == "native":
        return _query_with_native_web_search(prompt)
    return _query_with_external_web_search(prompt, web_provider=web_provider, max_searches=max_searches)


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
        f"{get_llm_base_url().rstrip('/')}/chat/completions",
        get_llm_api_key(),
        get_llm_model(),
        [{"role": "user", "content": prompt}],
        tools=[glm._build_web_search_tool(prompt)],
        name="Z.ai",
        api_key_name="LLM_API_KEY",
    )
    searched = [
        openai_responses.source_entry(source)
        for source in glm_search._result_sources(glm_search.chat_search_results(data))
        if source.get("url")
    ]
    return llm_chat.chat_content(data), [], searched


def _query_with_openai_native_web_search(prompt):
    """OpenAI Responses API with the web search tool. Returns (content, cited, searched)."""
    if "openai.com" not in get_llm_base_url():
        raise RuntimeError("Web search is only supported with the OpenAI endpoint.")

    url = f"{get_llm_base_url().rstrip('/')}/responses"
    print(f"Querying OpenAI Responses API with web search: {url}")

    # The request shape (Bearer auth, the web_search tool, the forcing
    # tool_choice and the sources include) is shared with tools/gpt.py via
    # tools/llm_responses.py; only the URL, key and model are the server's own.
    data = llm_responses.responses_completions(
        url,
        get_llm_api_key(),
        get_llm_model(),
        prompt,
        tools=[{"type": "web_search"}],
        # Force a search instead of leaving it to the model's judgement.
        tool_choice={"type": "web_search"},
        # Return every source read by the tool, for citation diagnostics.
        include=["web_search_call.action.sources"],
        name="OpenAI",
        api_key_name="LLM_API_KEY",
    )
    cited, searched = openai_responses.extract_sources(data)
    content = openai_responses.extract_response_text(data)
    return content, cited, searched

