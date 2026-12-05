"""Compatibility import for the shared research package."""

import sys

from llm_research import search_format as _shared

sys.modules[__name__] = _shared
