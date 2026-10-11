"""Execution-mode regression tests for the tools package imports."""

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run(*command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *command, "--help"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def test_module_and_direct_script_entry_points_are_both_supported():
    """Both documented CLI forms import the same package graph successfully."""
    for module, script in (
        ("tools.gpt", "tools/gpt.py"),
        ("tools.glm", "tools/glm.py"),
        ("tools.deepseek", "tools/deepseek.py"),
        ("tools.tavily_search", "tools/tavily_search.py"),
        ("tools.parallel_search", "tools/parallel_search.py"),
        ("tools.glm_search", "tools/glm_search.py"),
    ):
        module_result = _run("-m", module)
        script_result = _run(script)
        assert module_result.returncode == 0, module_result.stderr
        assert script_result.returncode == 0, script_result.stderr
        assert "usage:" in module_result.stdout.lower()
        assert "usage:" in script_result.stdout.lower()