"""Standalone web-search / LLM comparison tools.

The scripts here are run directly (``python tools/deepseek.py``), which puts
``tools/`` on ``sys.path`` so their bare imports resolve. They are also imported
as a package from the project root (``from tools import web_search``), which is
why each module carries a small bare/package import fallback.

This ``__init__.py`` makes ``tools`` an explicit regular package (like
``server`` and ``misc``). It is intentionally empty: importing the package must
not import the scripts, whose modules read environment variables and load
``.env`` at import time.
"""
