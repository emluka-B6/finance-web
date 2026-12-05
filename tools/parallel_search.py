"""Compatibility entry point for the shared research package."""

import sys

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_research import parallel_search as _shared


if __name__ == "__main__":
    raise SystemExit(_shared.main(Path(__file__).resolve().parent.parent / ".env"))

sys.modules[__name__] = _shared
