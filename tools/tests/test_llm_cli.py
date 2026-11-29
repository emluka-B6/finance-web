import pytest

from tools import deepseek, glm, gpt, llm_cli


@pytest.mark.parametrize("wrapper", [deepseek, glm, gpt])
def test_model_override_and_relative_prompt_file(wrapper, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prompt = "First line\r\nSecond line: café\n"
    (tmp_path / "prompt.txt").write_bytes(prompt.encode("utf-8"))
    monkeypatch.setattr(
        "sys.argv", ["cli", "--prompt-file", "prompt.txt", "--model", "test-model"]
    )
    args = llm_cli.parse_arguments(wrapper.SPEC)
    original_model = wrapper.SPEC.model()

    def check_dispatch(spec, parsed):
        assert parsed.prompt == prompt
        assert spec.model() == "test-model"
        assert spec.build_llm("requests").model == "test-model"

    monkeypatch.setattr(llm_cli, "_dispatch", check_dispatch)
    llm_cli.run_cli(wrapper.SPEC, args)
    assert wrapper.SPEC.model() == original_model


@pytest.mark.parametrize(
    "options, message",
    [
        (["--prompt-file", "missing.txt"], "cannot read --prompt-file"),
        (["--prompt-file", "missing.txt", "--prompt", "inline"], "not allowed"),
    ],
)
def test_invalid_prompt_file_options(options, message, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["cli", *options])
    with pytest.raises(SystemExit) as exc:
        llm_cli.parse_arguments(gpt.SPEC)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err