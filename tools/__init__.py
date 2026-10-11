"""Standalone web-search and LLM comparison tools.

``tools`` is a regular package. The preferred entry-point form is
``python -m tools.deepseek`` (and the corresponding module for each CLI).
The maintained direct-script form, ``python tools/deepseek.py``, performs a
small bootstrap in that executable module before importing through this package.

The package intentionally imports no provider modules: importing it is safe for
tests and application code because credentials and ``.env`` loading happen only
when an executable ``main`` function runs.
"""
