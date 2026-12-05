"""Compatibility import for the shared research package."""

import sys

from llm_research import models as _shared

sys.modules[__name__] = _shared
