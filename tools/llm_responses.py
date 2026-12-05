"""Compatibility entry point for the shared research package."""

import sys

from llm_research import llm_responses as _shared


sys.modules[__name__] = _shared
