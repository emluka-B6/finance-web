"""Test configuration for the ``tools`` package.

``tools`` is deliberately not a package on the import path: the scripts are run
as ``python tools/<script>.py`` (which puts ``tools/`` on ``sys.path``) and, as
a library, imported as ``tools.<name>`` from the project root. These tests cover
the library form, so they need the project root on ``sys.path`` before ``tools``
can be imported as a namespace package.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
