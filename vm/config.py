"""Load config.toml."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(Exception):
    pass


@dataclass
class Config:
    path: Path
    data: dict

    @property
    def root(self) -> Path:
        return self.path.parent

    def section(self, name: str) -> dict:
        return self.data.get(name, {})

    def resolve(self, value: str | os.PathLike) -> Path:
        """A path from the config, relative to the config file."""
        p = Path(os.path.expanduser(str(value)))
        return p if p.is_absolute() else self.root / p

    def reader(self, name: str | None = None) -> tuple[str, dict]:
        """The chosen [readers.*] block, by name or by [reader] use."""
        name = name or self.section("reader").get("use")
        readers = self.data.get("readers", {})
        if not name:
            raise ConfigError(f"no reader chosen: set [reader] use in {self.path}")
        if name not in readers:
            have = ", ".join(sorted(readers)) or "none"
            raise ConfigError(f"no [readers.{name}] block in {self.path} (have: {have})")
        block = readers[name]
        if not block.get("url"):
            raise ConfigError(f"[readers.{name}] in {self.path} has no url")
        return name, block


def find_config(explicit: str | None = None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise ConfigError(f"config file not found: {path}")
        return path
    if os.environ.get("VM_CONFIG"):
        return find_config(os.environ["VM_CONFIG"])
    here = Path.cwd().resolve()
    for folder in (here, *here.parents):
        if (folder / "config.toml").is_file() and (folder / "vm").is_dir():
            return folder / "config.toml"
    if (REPO_ROOT / "config.toml").is_file():
        return REPO_ROOT / "config.toml"
    raise ConfigError("config.toml not found: run vm from the project folder or pass --config")


def load(explicit: str | None = None) -> Config:
    path = find_config(explicit).resolve()
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e
    return Config(path, data)
