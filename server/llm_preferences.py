"""Disk storage for server-wide AI preferences."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from flask import current_app

from .llm import set_llm_api_key, set_llm_settings


def preferences_path(app):
    configured = app.config.get('LLM_PREFERENCES_PATH')
    if configured is not None:
        return Path(configured)
    if not app.testing:
        return Path(app.instance_path) / 'llm_preferences.json'
    return None


def load_preferences(app):
    path = preferences_path(app)
    if path is None:
        return
    try:
        values = json.loads(path.read_text(encoding='utf-8'))
        set_llm_settings(
            values['provider'], values['model'],
            web_provider=values['web_provider'], max_searches=values['max_searches'],
        )
        set_llm_api_key(values.get('api_key'))
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        app.logger.warning('Could not load saved AI preferences.')


def save_preferences(provider, model, web_provider, max_searches, api_key):
    path = preferences_path(current_app)
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # NamedTemporaryFile is owner-only; replacement preserves those permissions.
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temp_path = Path(stream.name)
        try:
            json.dump(dict(provider=provider, model=model, web_provider=web_provider,
                           max_searches=max_searches, api_key=api_key), stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)