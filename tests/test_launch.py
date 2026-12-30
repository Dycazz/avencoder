import json

import pytest

from vm import cli, launch
from vm.config import ConfigError


def test_start_command_uses_config(make_config, tmp_path, capsys):
    (tmp_path / "m.gguf").write_text("x")
    (tmp_path / "mmproj.gguf").write_text("x")
    cfg = make_config(
        "http://127.0.0.1:8080/v1",
        llama_server="/opt/llama/llama-server",
        model_file="m.gguf",
        mmproj_file="mmproj.gguf",
        context=16384,
        gpu_layers=99,
        extra_args=["--jinja"],
    )
    code = cli.main(["--config", str(cfg.path), "reader", "start", "--dry-run", "--json"])
    assert code == 0
    cmd = json.loads(capsys.readouterr().out)["result"]["command"]
    assert cmd == [
        "/opt/llama/llama-server",
        "-m", str(tmp_path / "m.gguf"),
        "--mmproj", str(tmp_path / "mmproj.gguf"),
        "-c", "16384",
        "-ngl", "99",
        "--host", "127.0.0.1",
        "--port", "8080",
        "--jinja",
    ]


def test_start_needs_model_files(make_config):
    cfg = make_config("http://127.0.0.1:8080/v1", model_file="", mmproj_file="")
    with pytest.raises(ConfigError, match="set model_file"):
        launch.start_command(cfg, None)


def test_start_refuses_a_public_address(make_config, capsys):
    cfg = make_config("http://8.8.8.8:8080/v1", model_file="m", mmproj_file="p")
    assert cli.main(["--config", str(cfg.path), "reader", "start", "--dry-run"]) == 2
    assert "not this PC" in capsys.readouterr().err
