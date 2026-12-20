from pathlib import Path

import pytest

from vm import config

REPO = Path(__file__).resolve().parent.parent


def test_project_config_loads_and_names_a_reader():
    cfg = config.load(str(REPO / "config.toml"))
    name, block = cfg.reader()
    assert name == "qwen3vl"
    assert block["url"].startswith("http://127.0.0.1:")
    assert block["context"] == 16384
    assert cfg.reader("qwen4")[1]["url"] != block["url"]


def test_unknown_reader_is_a_clear_error(make_config):
    cfg = make_config("http://127.0.0.1:8080/v1")
    with pytest.raises(config.ConfigError, match=r"no \[readers.nope\]"):
        cfg.reader("nope")


def test_relative_paths_resolve_against_the_config_file(make_config, tmp_path):
    cfg = make_config("http://127.0.0.1:8080/v1")
    assert cfg.resolve("data") == tmp_path / "data"
    assert cfg.resolve("/abs/x") == Path("/abs/x")
