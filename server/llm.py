"""
Generic LLM client (OpenAI-compatible API).

Central place for LLM provider/model configuration and request helpers so any
feature (not just the WIG20 constituents lookup) can talk to an LLM.

Only the configuration and provider selection live here; the actual HTTP
requests and Responses API payload parsing are delegated to the shared helpers
in ``tools`` (``llm_chat``/``llm_responses``/``openai_responses``) so the server
does not keep a second copy of that plumbing.

Configuration is driven by environment variables (used as defaults) and can be
overridden at runtime from the Settings page (in-memory, per-process):

    LLM_API_KEY   API key (required for LLM requests).
    LLM_PROVIDER  Provider key selecting the OpenAI-compatible base URL.
                  - openai:   https://api.openai.com/v1
                  - deepseek: https://api.deepseek.com/v1
                  - zai:      https://api.z.ai/api/paas/v4
    LLM_MODEL     Model name. Defaults to the first model of the provider.
    LLM_USE_WEB_SEARCH  "1"/"true" to ground requests in live web results via
                  the OpenAI Responses API web search tool. Defaults to enabled;
                  it only applies to the OpenAI endpoint and falls back to a
                  plain chat call otherwise.
"""
import os

# The HTTP request and payload-parsing helpers are shared with the comparison
# CLIs in ``tools`` so the server does not keep a second copy of the plumbing;
# project root is on sys.path at runtime (the app is launched with
# ``python -m server.app``), so the ``tools`` package import resolves.
#   * tools/llm_chat.py         -- OpenAI-compatible chat-completions requests.
#   * tools/llm_responses.py    -- OpenAI Responses API requests (web search).
#   * tools/openai_responses.py -- Responses API payload parsing (text, URLs).
from tools import llm_chat, llm_responses, openai_responses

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

def set_llm_settings(provider, model):
    """Override the LLM provider/model selected in the Settings page.

    Raises ``ValueError`` for an unknown provider or a model not offered by it.
    """
    global _selected_provider, _selected_model, LLM_API_KEY
    if provider not in LLM_PROVIDERS:
        raise ValueError(f"Unknown LLM provider: {provider!r}")
    if model not in LLM_PROVIDERS[provider]["models"]:
        raise ValueError(f"Unknown model {model!r} for provider {provider!r}")

    LLM_API_KEY = get_configured_api_key(provider)
    print(f"LLM_API_KEY set to: {LLM_API_KEY}")
    _selected_provider = provider
    _selected_model = model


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


def _query_chat(prompt):
    """Plain chat-completions call (no web search), via the shared chat helper."""
    url = f"{get_llm_base_url().rstrip('/')}/chat/completions"
    print(f"Querying OpenAI-compatible chat API: {url}")

    # The request shape (Bearer auth, the messages body, the error wording) is
    # shared with the tools wrappers (see tools/llm_chat.py); only the URL, key
    # and model are the server's own. ``chat_completions`` uses the generous
    # timeout reasoning models (e.g. deepseek-flash) need.
    data = llm_chat.chat_completions(
        url,
        get_llm_api_key(),
        get_llm_model(),
        [{"role": "user", "content": prompt}],
        name="LLM",
        api_key_name="LLM_API_KEY",
    )
    return llm_chat.chat_content(data)


# The Responses API payload parsing is shared with tools/gpt.py via
# ``tools/openai_responses.py``; these aliases keep the module's existing
# ``_extract_urls``/``_source_entry``/``_extract_response_text`` names (used by
# server/tests/test_wig20.py) working unchanged.
_extract_urls = openai_responses.extract_sources
_source_entry = openai_responses.source_entry
_extract_response_text = openai_responses.extract_response_text


def _query_with_web_search(prompt):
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
