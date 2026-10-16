"""
Generic LLM client (OpenAI-compatible API).

Central place for LLM provider/model configuration and request helpers so any
feature (not just the WIG20 constituents lookup) can talk to an LLM.

Only the configuration and provider selection live here; the actual HTTP
requests and Responses API payload parsing are delegated to the shared helpers
in ``tools`` (``llm_chat``/``llm_responses``/``openai_responses``) so the server
does not keep a second copy of that plumbing, and the external web-search
providers are reached through the shared ``web_search``/``tool_call`` modules.

Configuration is driven by environment variables (used as defaults) and can be
overridden at runtime from the Settings page (in-memory, per-process):

    LLM_API_KEY   API key (required for LLM requests).
    LLM_PROVIDER  Provider key selecting the OpenAI-compatible base URL.
                  - openai:   https://api.openai.com/v1
                  - deepseek: https://api.deepseek.com/v1
                  - zai:      https://api.z.ai/api/paas/v4
    LLM_MODEL     Model name. Defaults to the first model of the provider.
    LLM_USE_WEB_SEARCH  "1"/"true" to use web search for the WIG20 lookup.
                  Defaults to enabled; when disabled the lookup goes straight
                  to the plain chat call.
    LLM_WEB_PROVIDER  Web-search provider, also selectable on the Settings page:
                  - native: OpenAI's own Responses API web-search tool; only
                    valid with the ``openai`` provider (DeepSeek and Z.ai have
                    no native tool), and rejected for the others.
                  - tavily / parallel / glm: an external provider (from
                    ``tools``) the model calls itself through the shared
                    tool-call driver, using the provider's SDK.
                  Defaults to ``native``.
    LLM_MAX_SEARCHES  Model-driven search budget: how many times the model may
                  call the search tool before it must answer (the tools'
                  ``--max-searches``). Defaults to 1; the Settings page accepts
                  1-10.
"""
import importlib
import os

# The HTTP request and payload-parsing helpers are shared with the comparison
# CLIs in ``tools`` so the server does not keep a second copy of the plumbing;
# project root is on sys.path at runtime (the app is launched with
# ``python -m server.app``), so the ``tools`` package import resolves.
#   * tools/llm_chat.py         -- OpenAI-compatible chat-completions requests.
#   * tools/llm_responses.py    -- OpenAI Responses API requests (web search).
#   * tools/openai_responses.py -- Responses API payload parsing (text, URLs).
#   * tools/web_search.py       -- external web-search provider registry/binding.
#   * tools/tool_call.py        -- the model-driven (tool-call) search driver.
from tools import llm_chat, llm_responses, openai_responses, tool_call, web_search

LLM_API_KEY_DICT = {
    "openai": os.environ.get("OPENAI_API_KEY"),
    "deepseek": os.environ.get("DEEPSEEK_API_KEY"),
    "zai": os.environ.get("ZAI_API_KEY")
}
# LLM providers offered in the Settings page. Each is OpenAI-compatible and
# pins the base URL to the selected provider, so picking a provider in the UI
# automatically selects the right endpoint.
LLM_PROVIDERS = {
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "models": [ "gpt-4o", "gpt-5-mini", "gpt-5", "gpt-5.4-nano", "gpt-5.4-mini", "gpt-5.4"],
    },
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com",
        # deepseek-chat is the non-reasoning model (fast, cheap) and is the
        # right default for simple "return a JSON array" lookups. The others
        # are reasoning models that spend a long time in reasoning_content
        # before emitting the final answer, so they need a generous timeout.
        "models": ["deepseek-chat", "deepseek-flash", "deepseek-v4-pro"],
    },
    "zai": {
        "label": "Z.ai",
        "base_url": "https://api.z.ai/api/paas/v4",
        "models": ["glm-4.7-plus", "glm-5", "glm-5.1", "glm-5.2", "glm-5.3-flash", "glm-5.3"],
    },
}

# Environment defaults, used until the Settings page overrides them.
# _ENV_PROVIDER = os.environ.get("LLM_PROVIDER", "deepseek")
# _ENV_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")
_ENV_PROVIDER = os.environ.get("LLM_PROVIDER", "zai")
_ENV_MODEL = os.environ.get("LLM_MODEL", "glm-5")
LLM_API_KEY = LLM_API_KEY_DICT.get(_ENV_PROVIDER) or os.environ.get("LLM_API_KEY")

# Runtime overrides set via the Settings page (in-memory "python variables").
# When None, the environment defaults above are used.
_selected_provider = None
_selected_model = None
_selected_api_key = None

LLM_USE_WEB_SEARCH = os.environ.get("LLM_USE_WEB_SEARCH", "1").lower() in ("1", "true", "yes")

# Web-search providers offered in the Settings page. "native" is OpenAI's own
# Responses API web-search tool (see ``_query_with_native_web_search``); the
# rest are the external providers registered in ``tools/web_search.py``, whose
# results the model fetches itself through the shared tool-call driver.
LLM_WEB_PROVIDERS = {
    "native": {"label": "OpenAI (built-in web search)"},
    "tavily": {"label": "Tavily"},
    "parallel": {"label": "Parallel"},
    "glm": {"label": "Z.ai (GLM web search)"},
}

# Environment default for the web-search provider, used until the Settings page
# overrides it (in-memory, like the provider/model above).
_ENV_WEB_PROVIDER = os.environ.get("LLM_WEB_PROVIDER", "native")
_selected_web_provider = None

# The only LLM provider offering a native (built-in) web-search tool; the
# external providers work with any of them.
NATIVE_WEB_PROVIDER = "native"
NATIVE_WEB_PROVIDER_LLM = "openai"

# Model-driven search budget (the tools' ``--max-searches``): how many times the
# model may call the provider before it must answer. The limit bounds the
# Settings page input so a typo cannot request a runaway number of billed
# searches.
DEFAULT_MAX_SEARCHES = 1
MAX_SEARCHES_LIMIT = 10
_ENV_MAX_SEARCHES = os.environ.get("LLM_MAX_SEARCHES", str(DEFAULT_MAX_SEARCHES))
_selected_max_searches = None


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
    """Return the API key for the specified provider."""
    return LLM_API_KEY_DICT.get(provider, None)

def set_llm_settings(provider, model, web_provider=None, max_searches=None):
    """Override the LLM defaults selected in the Settings page.

    The Settings form submits the provider/model together with the web-search
    provider and the search budget, so they are validated as a unit and stored
    only once every value is acceptable: a rejected combination (for example
    DeepSeek with the native OpenAI tool) leaves all of them unchanged.
    ``web_provider``/``max_searches`` may be ``None``, in which case the
    currently selected value is kept (and validated against the new provider).

    Raises ``ValueError`` for an unknown provider/model, an unsupported
    provider/web-provider pair, or an out-of-range ``max_searches``.
    """
    global _selected_provider, _selected_model, _selected_web_provider
    global _selected_max_searches, LLM_API_KEY

    if provider not in LLM_PROVIDERS:
        raise ValueError(f"Unknown LLM provider: {provider!r}")
    if model not in LLM_PROVIDERS[provider]["models"]:
        raise ValueError(f"Unknown model {model!r} for provider {provider!r}")

    web_provider = get_llm_web_provider() if web_provider is None else web_provider
    validate_web_provider(provider, web_provider)
    max_searches = (
        get_llm_max_searches()
        if max_searches is None
        else _coerce_max_searches(max_searches)
    )

    LLM_API_KEY = get_configured_api_key(provider)
    print(f"LLM_API_KEY set to: {LLM_API_KEY}")
    _selected_provider = provider
    _selected_model = model
    _selected_web_provider = web_provider
    _selected_max_searches = max_searches


def get_llm_api_key():
    """Return the API key (runtime override, or the environment default)."""
    print(f"Returning LLM_API_KEY: {LLM_API_KEY}")
    return _selected_api_key or LLM_API_KEY


def set_llm_api_key(api_key):
    """Override the LLM API key selected in the Settings page.

    An empty/blank value clears the override, falling back to ``LLM_API_KEY``.
    """
    global _selected_api_key
    _selected_api_key = (api_key or "").strip() or None


def get_llm_web_provider():
    """Return the selected web-search provider key (runtime override or env).

    Normalized to lowercase so a stale/typo'd ``LLM_WEB_PROVIDER`` value cannot
    trip the ``LLM_WEB_PROVIDERS`` lookup.
    """
    provider = _selected_web_provider or _ENV_WEB_PROVIDER
    return (provider or "").strip().lower()


def validate_web_provider(provider, web_provider):
    """Raise ``ValueError`` unless ``web_provider`` can back ``provider``.

    ``native`` is OpenAI's own Responses API web-search tool, so it only exists
    on the OpenAI endpoint: DeepSeek and Z.ai ship no equivalent tool and must
    search through an external provider instead. The external providers
    (``tavily``/``parallel``/``glm``) work with any LLM provider.
    """
    if web_provider not in LLM_WEB_PROVIDERS:
        raise ValueError(f"Unknown web search provider: {web_provider!r}")
    if web_provider == NATIVE_WEB_PROVIDER and provider != NATIVE_WEB_PROVIDER_LLM:
        raise ValueError(
            f"The {NATIVE_WEB_PROVIDER!r} web search provider is OpenAI's "
            f"built-in tool and cannot be used with the {provider!r} LLM "
            "provider; choose an external provider (tavily, parallel or glm)."
        )


def set_llm_web_provider(provider):
    """Override the web-search provider selected in the Settings page.

    Validated against the currently selected LLM provider (see
    :func:`validate_web_provider`). Raises ``ValueError``.
    """
    global _selected_web_provider
    validate_web_provider(get_llm_provider(), provider)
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


# --------------------------------------------------------------------------- #
# Chat turns (provider SDK where one exists, requests otherwise)
# --------------------------------------------------------------------------- #
def _require_api_key():
    """Return the configured LLM API key, raising the shared wording if unset."""
    api_key = get_llm_api_key()
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not set. Add it to .env first.")
    return api_key


def _import_sdk_client(module_name, attr_name, package):
    """Import an SDK client class, hinting at the pip install if it is missing.

    Mirrors ``tools/common.build_sdk_client``, but raises ``RuntimeError`` (an
    ``Exception``) rather than ``SystemExit``: a missing SDK should degrade the
    WIG20 lookup to its plain-chat fallback instead of terminating the scheduler
    thread or the request.
    """
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"The '{package}' package is not installed. "
            f"Install it with: pip install {package}"
        ) from exc
    return getattr(module, attr_name)


def _chat_turn_sdk_openai(messages, tools=None, tool_choice=None):
    """One OpenAI chat turn via the official ``openai`` SDK."""
    client = _import_sdk_client("openai", "OpenAI", "openai")(
        api_key=_require_api_key(), base_url=get_llm_base_url()
    )
    kwargs = {"tools": tools, "tool_choice": tool_choice or "auto"} if tools else {}
    response = client.chat.completions.create(
        model=get_llm_model(), messages=messages, **kwargs
    )
    return response.choices[0].message.model_dump()


def _chat_turn_sdk_zai(messages, tools=None, tool_choice=None):
    """One Z.ai chat turn via the official ``zai-sdk``.

    The typed SDK message is flattened by the shared
    ``llm_chat.chat_message_dict`` (Z.ai's models cannot be dumped), which
    ``tools/glm.py`` uses for its own SDK chat turn.
    """
    client = _import_sdk_client("zai", "ZaiClient", "zai-sdk")(
        api_key=_require_api_key()
    )
    kwargs = {"tools": tools, "tool_choice": tool_choice or "auto"} if tools else {}
    response = client.chat.completions.create(
        model=get_llm_model(), messages=messages, stream=False, **kwargs
    )
    return llm_chat.chat_message_dict(response.choices[0].message)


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
    if provider == "openai":
        return _chat_turn_sdk_openai(messages, tools=tools, tool_choice=tool_choice)
    if provider == "zai":
        return _chat_turn_sdk_zai(messages, tools=tools, tool_choice=tool_choice)
    return _chat_turn_requests(messages, tools=tools, tool_choice=tool_choice)


def _query_chat(prompt):
    """Plain chat-completions call (no web search).

    Uses the selected provider's SDK where one exists (see ``_chat_turn``); only
    the URL, key and model are the server's own.
    """
    print(f"Querying OpenAI-compatible chat API: {get_llm_base_url()}")
    message = _chat_turn([{"role": "user", "content": prompt}])
    return message.get("content") or ""


# The Responses API payload parsing is shared with tools/gpt.py via
# ``tools/openai_responses.py``; these aliases keep the module's existing
# ``_extract_urls``/``_source_entry``/``_extract_response_text`` names (used by
# server/tests/test_wig20.py) working unchanged.
_extract_urls = openai_responses.extract_sources
_source_entry = openai_responses.source_entry
_extract_response_text = openai_responses.extract_response_text


class _RecordingBoundProvider(web_search.BoundProvider):
    """A bound provider that records the sources each search returns.

    ``tool_call.answer_with_tool_call`` returns only the final answer text, but
    the WIG20 diagnostics also want the pages that were read. Recording them as
    the provider normalises each search keeps that data without changing the
    shared driver.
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
        return response


def _bind_recording_provider(web_provider):
    """Bind ``web_provider`` to the SDK approach, recording the searched sources."""
    bound = web_search.bind_provider(web_provider, approach="sdk")
    return _RecordingBoundProvider(
        bound.provider, approach=bound.approach, options=bound.options
    )


def _query_with_external_web_search(prompt):
    """Let the model search an external provider itself, then return the answer.

    The provider is called through its SDK, and the model drives the search via
    the shared tool-call driver (``tools/tool_call.py``): the results are not
    fetched first and passed in as context ("grounded" mode is deliberately not
    used here). The model may run up to ``get_llm_max_searches()`` searches
    (configured on the Settings page) before it must answer.

    Returns ``(content, cited, searched)``; an external provider exposes the
    pages it read but no citations, so ``cited`` is always empty.
    """
    provider = _bind_recording_provider(get_llm_web_provider())
    max_searches = get_llm_max_searches()
    print(
        f"Querying {get_llm_model()} with the {provider.name} web_search tool "
        f"(approach: {provider.approach}, max searches: {max_searches})..."
    )
    content = tool_call.answer_with_tool_call(
        prompt, _chat_turn, provider, max_searches=max_searches
    )
    return content, [], list(provider.sources)


def _query_with_web_search(prompt):
    """Web-search the prompt and return ``(content, cited, searched)``.

    Dispatches on the web provider chosen in the Settings page: ``native`` uses
    OpenAI's own Responses API web-search tool (OpenAI endpoint only), while the
    external providers (``tavily``/``parallel``/``glm``) are searched by the
    model itself through the shared tool-call driver.
    """
    if get_llm_web_provider() == "native":
        return _query_with_native_web_search(prompt)
    return _query_with_external_web_search(prompt)


def _query_with_native_web_search(prompt):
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
