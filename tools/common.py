"""Shared tool helpers with the web app's CLI environment location."""

from pathlib import Path

from llm_research.common import (
    DEFAULT_PROMPT,
    build_sdk_client,
    environment_value,
    import_sdk_class,
    load_environment as _load_environment,
    post_json,
    requests,
    unknown_approach,
)


def load_environment() -> None:
    _load_environment(Path(__file__).resolve().parent.parent / ".env")
