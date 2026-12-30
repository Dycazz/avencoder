"""`vm reader start`: launch llama-server for a [readers.*] block."""

from __future__ import annotations

import json
import os
import shutil
import sys
import urllib.parse
from pathlib import Path

from vm.check import running_llama_servers
from vm.config import Config, ConfigError
from vm.reader import ReaderError, check_local


def start_command(cfg: Config, name: str | None) -> list[str]:
    name, block = cfg.reader(name)
    url = urllib.parse.urlsplit(block["url"])
    binary = os.path.expanduser(block.get("llama_server") or "llama-server")
    if not Path(binary).is_file():
        binary = shutil.which(binary) or binary
    files = {}
    for key in ("model_file", "mmproj_file"):
        if not block.get(key):
            raise ConfigError(f"set {key} in [readers.{name}] in {cfg.path}")
        path = cfg.resolve(block[key])
        if not path.is_file():
            raise ConfigError(f"[readers.{name}] {key} not found: {path}")
        files[key] = str(path)
    return [
        binary,
        "-m", files["model_file"],
        "--mmproj", files["mmproj_file"],
        "-c", str(block.get("context", 16384)),
        "-ngl", str(block.get("gpu_layers", 99)),
        "--host", url.hostname,
        "--port", str(url.port or 8080),
        *[str(a) for a in block.get("extra_args", [])],
    ]


def main(cfg: Config, args) -> int:
    _, block = cfg.reader(args.reader)
    try:
        check_local(block["url"])
    except ReaderError as e:
        raise ConfigError(str(e)) from e
    cmd = start_command(cfg, args.reader)
    if args.json and args.dry_run:
        print(json.dumps({"ok": True, "result": {"command": cmd}}))
        return 0
    print(" ".join(cmd), file=sys.stderr)
    others = running_llama_servers()
    if others:
        pids = ", ".join(str(s["pid"]) for s in others)
        print(
            f"note: llama-server already running (pid {pids}). GPU work goes in turns; "
            "stop it first if both won't fit in 16 GB.",
            file=sys.stderr,
        )
    if args.dry_run:
        return 0
    if not shutil.which(cmd[0]) and not Path(cmd[0]).is_file():
        raise ConfigError(f"llama-server not found: {cmd[0]}. Set llama_server in {cfg.path}")
    os.execvp(cmd[0], cmd)
    return 0  # not reached
