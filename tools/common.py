#!/usr/bin/env python3
"""Small shared helpers for the web-search tools.

``DEFAULT_PROMPT`` is the question every provider module and model wrapper
defaults to, so the same question can be compared across providers. It lives
here -- importable by the provider modules without an import cycle -- instead of
being copied verbatim into each file.

``build_sdk_client`` collapses the identical "import the SDK, hint at the pip
install if it is missing, check the key, build the client" boilerplate that
Tavily, Parallel, Z.ai and OpenAI each repeated, keeping the exact error wording.

This module imports nothing from the rest of ``tools``, so any provider or
wrapper can import it without an import cycle.
"""

import importlib

# The question every tool defaults to, so providers can be compared directly.
DEFAULT_PROMPT = (
    "What is the current Fed interest rate, and when was it last changed? "
    "Provide only the date of the last change and the rate value."
)


def build_sdk_client(
    module_name: str,
    attr_name: str,
    package: str,
    api_key: str,
    api_key_name: str,
):
    """Build an SDK client, hinting at the pip install if the SDK is missing.

    ``module_name``/``attr_name`` name the client class (``"tavily"``,
    ``"TavilyClient"``); ``package`` is the pip name used in the hint, and
    ``api_key_name`` is the environment-variable name used in the key error.
    """
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise SystemExit(
            f"The '{package}' package is not installed. "
            f"Install it with: pip install {package}"
        ) from exc

    if not api_key:
        raise RuntimeError(f"{api_key_name} is not set. Add it to .env first.")
    return getattr(module, attr_name)(api_key=api_key)
