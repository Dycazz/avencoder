from __future__ import annotations

from pathlib import Path

import pytest

from vm import config


@pytest.fixture
def make_config(tmp_path: Path):
    """Write a config.toml with one reader at the given url; return the loaded Config."""

    def make(url: str, **reader) -> config.Config:
        lines = ['[reader]', 'use = "test"', '', '[readers.test]', f'url = "{url}"', 'timeout_seconds = 10']
        for key, value in reader.items():
            lines.append(f"{key} = {value!r}".replace("'", '"'))
        path = tmp_path / "config.toml"
        path.write_text("\n".join(lines) + "\n")
        return config.load(str(path))

    return make
