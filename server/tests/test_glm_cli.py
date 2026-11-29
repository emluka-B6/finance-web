import sys
from unittest.mock import Mock, patch

import pytest

from tools import glm, llm_cli


@pytest.mark.parametrize("flags", [[], ["--web-provider", "native"]])
def test_glm_native_search_without_tool_call(monkeypatch, flags):
    native = Mock()
    monkeypatch.setattr(sys, "argv", ["glm", *flags])
    monkeypatch.setattr(glm, "approach_native_requests", native)

    llm_cli.run_cli(glm.SPEC, glm.parse_arguments())

    native.assert_called_once_with(glm.DEFAULT_PROMPT)


@pytest.mark.parametrize("flags", [[], ["--tool-call"]])
def test_glm_external_search_uses_tool_call_only_when_requested(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["glm", "--web-provider", "tavily", *flags])
    with patch.object(llm_cli.web_search, "bind_provider"), patch.object(
        llm_cli.grounded_runner, "LlmSearchRunner"
    ) as runner_class:
        llm_cli.run_cli(glm.SPEC, glm.parse_arguments())

    runner = runner_class.return_value
    if flags:
        runner.print_tool_call.assert_called_once_with(glm.DEFAULT_PROMPT, max_searches=1)
        runner.search_first.assert_not_called()
    else:
        runner.search_first.assert_called_once_with(glm.DEFAULT_PROMPT)
        runner.print_tool_call.assert_not_called()


def test_glm_rejects_explicit_tool_call_with_native(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["glm", "--web-provider", "native", "--tool-call"])

    with pytest.raises(SystemExit, match="needs an external --web-provider"):
        llm_cli.run_cli(glm.SPEC, glm.parse_arguments())