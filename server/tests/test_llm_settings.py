import pytest

import server.llm as llm
import server.llm_web as llm_web


def test_default_provider_is_lowercase(monkeypatch):
    # The default provider must resolve to a valid (lowercase) key so lookups
    # like get_llm_base_url() do not raise KeyError('DeepSeek').
    monkeypatch.setattr(llm, "_selected_provider", None)
    assert llm.get_llm_provider() == "zai"
    assert llm.get_llm_base_url() == "https://api.z.ai/api/paas/v4"


def test_provider_normalized_to_lowercase(monkeypatch):
    # A capitalized env value must not break the provider dict lookups.
    monkeypatch.setattr(llm, "_selected_provider", "DeepSeek")
    assert llm.get_llm_provider() == "deepseek"
    assert llm.get_llm_base_url() == "https://api.deepseek.com"


def _register_and_login(client):
    client.post("/register", data={"name": "alice", "email": "alice@gmail.com", "password": "pass123"})
    client.post("/login", data={"email": "alice@gmail.com", "password": "pass123"})


def test_settings_save_llm_provider_and_model(client, monkeypatch):
    monkeypatch.setattr(llm, "_selected_provider", None)
    monkeypatch.setattr(llm, "_selected_model", None)
    monkeypatch.setattr(llm_web, "_selected_web_provider", None)
    _register_and_login(client)

    response = client.post("/settings", data={
        "chart_provider": "chartjs",
        "llm_provider": "deepseek",
        "llm_model": "deepseek-v4-pro",
        # DeepSeek has no native web-search tool, so an external provider is
        # submitted alongside (as the Settings page always does).
        "llm_web_provider": "tavily",
    })
    assert response.status_code == 302

    assert llm.get_llm_provider() == "deepseek"
    assert llm.get_llm_model() == "deepseek-v4-pro"
    # The base URL is derived from the selected provider.
    assert llm.get_llm_base_url() == "https://api.deepseek.com"
    assert llm_web.get_llm_web_provider() == "tavily"


def test_settings_reject_invalid_llm_model(client, monkeypatch):
    monkeypatch.setattr(llm, "_selected_provider", None)
    monkeypatch.setattr(llm, "_selected_model", None)
    monkeypatch.setattr(llm_web, "_selected_web_provider", None)
    _register_and_login(client)

    response = client.post("/settings", data={
        "chart_provider": "chartjs",
        "llm_provider": "openai",
        "llm_model": "not-a-real-model",
    }, follow_redirects=True)

    assert response.status_code == 200
    assert b"Unknown model" in response.data
    # The invalid selection must not be stored; the env default (zai) remains.
    assert llm.get_llm_provider() != "openai"
    assert llm.get_llm_model() != "not-a-real-model"


def test_settings_save_llm_api_key(client, monkeypatch):
    monkeypatch.setattr(llm, "_selected_api_key", None)
    _register_and_login(client)

    response = client.post("/settings", data={
        "chart_provider": "chartjs",
        "llm_provider": "openai",
        "llm_model": llm.LLM_PROVIDERS["openai"]["models"][0],
        "llm_api_key": "sk-test-123",
    })
    assert response.status_code == 302

    assert llm.get_llm_api_key() == "sk-test-123"


def test_settings_restored_at_app_startup(client, monkeypatch, tmp_path):
    from server.app import create_app

    for module, names in (
        (llm, ('_selected_provider', '_selected_model', '_selected_api_key', 'LLM_API_KEY')),
        (llm_web, ('_selected_web_provider', '_selected_max_searches')),
    ):
        for name in names:
            monkeypatch.setattr(module, name, None)

    path = tmp_path / 'preferences.json'
    client.application.config['LLM_PREFERENCES_PATH'] = path
    _register_and_login(client)
    response = client.post('/settings', data={
        'chart_provider': 'chartjs', 'llm_provider': 'deepseek',
        'llm_model': 'deepseek-v4-pro', 'llm_web_provider': 'tavily',
        'llm_max_searches': '3', 'llm_api_key': 'test-key',
    })
    assert response.status_code == 302
    assert path.stat().st_mode & 0o777 == 0o600

    llm._selected_provider = llm._selected_model = llm._selected_api_key = None
    llm_web._selected_web_provider = llm_web._selected_max_searches = None
    create_app(client.application.config)

    assert llm.get_llm_provider() == 'deepseek'
    assert llm.get_llm_model() == 'deepseek-v4-pro'
    assert llm.get_llm_api_key() == 'test-key'
    assert llm_web.get_llm_web_provider() == 'tavily'
    assert llm_web.get_llm_max_searches() == 3


def test_settings_blank_api_key_keeps_env_default(client, monkeypatch):
    monkeypatch.setattr(llm, "_selected_api_key", None)
    _register_and_login(client)

    client.post("/settings", data={
        "chart_provider": "chartjs",
        "llm_provider": "openai",
        "llm_model": "gpt-4o",
        "llm_api_key": "",
    })

    # A blank key must not override the environment default.
    assert llm.get_llm_api_key() == llm.LLM_API_KEY


def test_default_web_provider_is_native(monkeypatch):
    monkeypatch.setattr(llm_web, "_selected_web_provider", None)
    assert llm_web.get_llm_web_provider() == "native"


def test_set_llm_web_provider_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown web search provider"):
        llm_web.set_llm_web_provider("bogus")


def test_settings_save_web_provider(client, monkeypatch):
    monkeypatch.setattr(llm_web, "_selected_web_provider", None)
    _register_and_login(client)

    response = client.post("/settings", data={
        "chart_provider": "chartjs",
        "llm_provider": "zai",
        "llm_model": "glm-5",
        "llm_web_provider": "parallel",
    })
    assert response.status_code == 302

    assert llm_web.get_llm_web_provider() == "parallel"


def test_settings_reject_invalid_web_provider(client, monkeypatch):
    monkeypatch.setattr(llm_web, "_selected_web_provider", None)
    _register_and_login(client)

    response = client.post("/settings", data={
        "chart_provider": "chartjs",
        "llm_provider": "zai",
        "llm_model": "glm-5",
        "llm_web_provider": "bogus",
    }, follow_redirects=True)

    assert response.status_code == 200
    assert b"Unknown web search provider" in response.data
    # The invalid selection must not be stored.
    assert llm_web.get_llm_web_provider() == "native"


def test_settings_page_lists_web_providers(client, monkeypatch):
    monkeypatch.setattr(llm, "_selected_provider", None)
    monkeypatch.setattr(llm, "_selected_model", None)
    _register_and_login(client)

    response = client.get("/settings")
    assert response.status_code == 200
    assert b'id="llm_web_provider"' in response.data
    for value in (b"native", b"tavily", b"parallel", b"glm"):
        assert b'value="' + value + b'"' in response.data


def test_settings_page_shows_max_searches_input(client, monkeypatch):
    monkeypatch.setattr(llm_web, "_selected_max_searches", None)
    _register_and_login(client)

    response = client.get("/settings")
    assert response.status_code == 200
    assert b'id="llm_max_searches"' in response.data
    assert b'name="llm_max_searches"' in response.data
    # The current value and the accepted upper bound are both rendered.
    assert b'value="1"' in response.data
    assert f'max="{llm_web.MAX_SEARCHES_LIMIT}"'.encode() in response.data


def test_default_max_searches_is_one(monkeypatch):
    monkeypatch.setattr(llm_web, "_selected_max_searches", None)
    assert llm_web.get_llm_max_searches() == 1


def test_settings_save_max_searches(client, monkeypatch):
    monkeypatch.setattr(llm, "_selected_provider", None)
    monkeypatch.setattr(llm, "_selected_model", None)
    monkeypatch.setattr(llm_web, "_selected_web_provider", None)
    monkeypatch.setattr(llm_web, "_selected_max_searches", None)
    _register_and_login(client)

    response = client.post("/settings", data={
        "chart_provider": "chartjs",
        "llm_provider": "zai",
        "llm_model": "glm-5",
        "llm_web_provider": "tavily",
        "llm_max_searches": "3",
    })
    assert response.status_code == 302

    assert llm_web.get_llm_max_searches() == 3


def test_settings_reject_out_of_range_max_searches(client, monkeypatch):
    monkeypatch.setattr(llm_web, "_selected_max_searches", None)
    _register_and_login(client)

    for value in ("0", "-1", str(llm_web.MAX_SEARCHES_LIMIT + 1), "lots"):
        response = client.post("/settings", data={
            "chart_provider": "chartjs",
            "llm_provider": "zai",
            "llm_model": "glm-5",
            "llm_web_provider": "tavily",
            "llm_max_searches": value,
        }, follow_redirects=True)

        assert response.status_code == 200
        assert b"Max searches" in response.data
        # The invalid selection must not be stored.
        assert llm_web.get_llm_max_searches() == 1


def test_set_llm_max_searches_rejects_out_of_range():
    with pytest.raises(ValueError, match="Max searches"):
        llm_web.set_llm_max_searches(0)
    with pytest.raises(ValueError, match="Max searches"):
        llm_web.set_llm_max_searches("not-a-number")


def test_settings_reject_native_web_provider_for_deepseek_pro(client, monkeypatch):
    monkeypatch.setattr(llm, "_selected_provider", None)
    monkeypatch.setattr(llm, "_selected_model", None)
    monkeypatch.setattr(llm_web, "_selected_web_provider", None)
    _register_and_login(client)

    response = client.post("/settings", data={
        "chart_provider": "chartjs",
        "llm_provider": "deepseek",
        "llm_model": "deepseek-v4-pro",
        "llm_web_provider": "native",
    }, follow_redirects=True)

    assert response.status_code == 200
    assert b"web search option cannot be used with the" in response.data
    # Pro does not support the native adapter; the rejected submission changed nothing.
    assert llm.get_llm_provider() != "deepseek"
    assert llm_web.get_llm_web_provider() == "native"


def test_settings_accept_deepseek_flash_native_web_search(client, monkeypatch):
    monkeypatch.setattr(llm, "_selected_provider", "openai")
    monkeypatch.setattr(llm, "_selected_model", None)
    monkeypatch.setattr(llm_web, "_selected_web_provider", "parallel")
    _register_and_login(client)

    response = client.post("/settings", data={
        "chart_provider": "chartjs",
        "llm_provider": "deepseek",
        "llm_model": "deepseek-flash",
        "llm_web_provider": "native",
    }, follow_redirects=True)

    assert response.status_code == 200
    assert llm.get_llm_provider() == "deepseek"
    assert llm.get_llm_model() == "deepseek-flash"
    assert llm_web.get_llm_web_provider() == "native"


def test_settings_accept_zai_native_web_search(client, monkeypatch):
    monkeypatch.setattr(llm, "_selected_provider", "openai")
    monkeypatch.setattr(llm, "_selected_model", None)
    monkeypatch.setattr(llm_web, "_selected_web_provider", "tavily")
    _register_and_login(client)

    response = client.post("/settings", data={
        "chart_provider": "chartjs",
        "llm_provider": "zai",
        "llm_model": "glm-5",
        "llm_web_provider": "native",
    }, follow_redirects=True)

    assert response.status_code == 200
    assert b"(built-in web search)" in response.data
    assert llm.get_llm_provider() == "zai"
    assert llm.get_llm_model() == "glm-5"
    assert llm_web.get_llm_web_provider() == "native"

