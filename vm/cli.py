"""The vm command."""

from __future__ import annotations

import argparse
import json
import sys

from vm import config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vm", description="Video memory v0.1")
    parser.add_argument("--config", help="path to config.toml (default: the project's)")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="step 1: report ROCm, PyTorch and llama.cpp; test the GPU and the reader")
    check.add_argument("--photo", help="a photo for the reader to describe (you judge the answer)")
    check.add_argument("--reader", help="which [readers.*] block to test (default: [reader] use)")
    check.add_argument("--skip-reader", action="store_true", help="don't contact the reader")
    check.add_argument("--json", action="store_true", help="print the report as JSON")

    status = sub.add_parser("status", help="say whether the reader is running, and which model it serves")
    status.add_argument("--reader", help="which [readers.*] block to ask about (default: [reader] use)")
    status.add_argument("--json", action="store_true", help="print the answer as JSON")

    reader = sub.add_parser("reader", help="manage the reader")
    reader_sub = reader.add_subparsers(dest="reader_command", required=True)
    start = reader_sub.add_parser("start", help="launch llama-server for the chosen reader")
    start.add_argument("--reader", help="which [readers.*] block to start (default: [reader] use)")
    start.add_argument("--dry-run", action="store_true", help="print the command without running it")
    start.add_argument("--json", action="store_true", help="with --dry-run, print the command as JSON")

    sub.add_parser("mcp", help="serve vm's tools to an agent over MCP on stdin and stdout")
    return parser


def print_json(envelope: dict) -> None:
    print(json.dumps(envelope, indent=2, ensure_ascii=False))


def status(cfg: config.Config, args) -> int:
    from vm import tools

    envelope = tools.call(cfg, "reader_status", {"reader": args.reader})
    if args.json:
        print_json(envelope)
    elif not envelope["ok"]:
        raise config.ConfigError(envelope["error"])
    else:
        r = envelope["result"]
        print(f"Reader {r['reader']} at {r['url']}")
        if r["running"]:
            vision = {True: "yes", False: "NO (no mmproj loaded)", None: "not reported"}[r["vision"]]
            router = " · router mode" if r["router"] else ""
            print(f"  running · {r['model']} · context {r['context']} · vision {vision} · {r['build']}{router}")
        else:
            print(f"  not running: {r['problem']}")
    if not envelope["ok"]:
        return 2
    return 0 if envelope["result"]["running"] else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = config.load(args.config)
        if args.command == "check":
            from vm import check

            return check.main(cfg, args)
        if args.command == "status":
            return status(cfg, args)
        if args.command == "reader" and args.reader_command == "start":
            from vm import launch

            return launch.main(cfg, args)
        if args.command == "mcp":
            from vm import mcp_server

            return mcp_server.main(cfg, args)
    except config.ConfigError as e:
        if getattr(args, "json", False):
            print_json({"ok": False, "error": str(e)})
        else:
            print(f"vm: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
