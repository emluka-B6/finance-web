"""Compatibility entry point for the shared research package."""

import sys

from llm_research import providers as _shared


sys.modules[__name__] = _shared
