"""The tools an agent can call.

Each tool is also a vm command with --json, and both print the same envelope:
{"ok": true, "result": {...}} or {"ok": false, "error": "..."}.

v0.1 never acts on anything, so every tool here only reads. Starting the
reader is deliberately not a tool: GPU work goes in turns, and that's a call
for a person to make.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from vm import check
from vm.config import Config, ConfigError
from vm.reader import Reader, ReaderError


class ToolError(Exception):
    pass


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    description: str
    params: dict  # JSON Schema properties; every parameter is optional
    run: Callable[[Config, dict], dict]

    def input_schema(self) -> dict:
        return {"type": "object", "properties": self.params, "additionalProperties": False}


READER_PARAM = {
    "type": "string",
    "description": "Which reader in config.toml, such as qwen3vl or qwen4. Leave out for the default.",
}


def reader_status(cfg: Config, args: dict) -> dict:
    name, block = cfg.reader(args.get("reader"))
    out: dict = {"reader": name, "url": block["url"]}
    try:
        info = Reader.from_config(cfg, name).info()
    except ReaderError as e:
        out.update(running=False, problem=str(e))
        return out
    model = info.get("model_path")
    out.update(
        running=True,
        model=Path(model).name if model else None,
        build=info.get("build"),
        context=info.get("context"),
        vision=info.get("vision"),
        router=info.get("router"),
    )
    return out


def machine_check(cfg: Config, args: dict) -> dict:
    report = check.run_check(
        cfg,
        args.get("reader"),
        args.get("photo"),
        bool(args.get("skip_reader")),
        quiet=True,
    )
    report.pop("_stages", None)
    return report


TOOLS: dict[str, Tool] = {
    tool.name: tool
    for tool in [
        Tool(
            name="reader_status",
            title="Reader status",
            description=(
                "Say whether the local reader (the vision model that reads saved frames) is "
                "running, which model it serves, its context size, and whether it can see images. "
                "Fast, and changes nothing."
            ),
            params={"reader": READER_PARAM},
            run=reader_status,
        ),
        Tool(
            name="machine_check",
            title="Machine check",
            description=(
                "Step 1 of the build: report the installed ROCm, PyTorch and llama.cpp; check that "
                "PyTorch sees the GPU; and check that the reader reads a test card correctly. "
                "With photo, the reader also describes that photo for a person to judge. "
                "Takes up to a few minutes and changes nothing."
            ),
            params={
                "photo": {"type": "string", "description": "Path to a JPEG or PNG on this PC for the reader to describe."},
                "reader": READER_PARAM,
                "skip_reader": {"type": "boolean", "description": "Don't contact the reader."},
            },
            run=machine_check,
        ),
    ]
}


def validate(tool: Tool, args: dict) -> None:
    if not isinstance(args, dict):
        raise ToolError("arguments must be an object")
    unknown = set(args) - set(tool.params)
    if unknown:
        raise ToolError(f"{tool.name} has no parameter {', '.join(sorted(unknown))}")
    kinds = {"string": str, "boolean": bool}
    for key, value in args.items():
        kind = tool.params[key]["type"]
        if value is not None and not isinstance(value, kinds[kind]):
            raise ToolError(f"{key} must be a {kind}")


def call(cfg: Config, name: str, args: dict | None = None) -> dict:
    """Run a tool and return the envelope. Never raises for a bad call or a failed tool."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"ok": False, "error": f"no tool named {name!r}"}
    if args is None:
        args = {}
    if isinstance(args, dict):
        args = {k: v for k, v in args.items() if v is not None}
    try:
        validate(tool, args)
        return {"ok": True, "result": tool.run(cfg, args)}
    except (ToolError, ConfigError, ReaderError, OSError) as e:
        return {"ok": False, "error": str(e)}
