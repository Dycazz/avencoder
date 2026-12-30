"""Drive `vm mcp` as a real subprocess over stdin and stdout."""

import json
import queue
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from tests.fake_llama import FakeLlama

REPO = Path(__file__).resolve().parent.parent


class McpProcess:
    def __init__(self, config_path: Path):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "vm", "--config", str(config_path), "mcp"],
            cwd=REPO,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.next_id = 0

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line)

    def send(self, message: dict) -> None:
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def receive(self, timeout: float = 30) -> dict:
        line = self.lines.get(timeout=timeout)
        return json.loads(line)  # every stdout line must be one JSON message

    def request(self, method: str, params: dict | None = None) -> dict:
        self.next_id += 1
        message = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
        if params is not None:
            message["params"] = params
        self.send(message)
        reply = self.receive()
        assert reply["id"] == self.next_id
        return reply

    def close(self) -> str:
        self.proc.stdin.close()
        self.proc.wait(timeout=30)
        return self.proc.stderr.read()


@pytest.fixture
def server(make_config):
    with FakeLlama() as fake:
        mcp = McpProcess(make_config(fake.url).path)
        yield mcp
        mcp.close()


def handshake(mcp: McpProcess, version: str = "2025-06-18") -> dict:
    reply = mcp.request("initialize", {
        "protocolVersion": version,
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    })
    mcp.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    return reply["result"]


def test_handshake_echoes_a_known_version_and_states_the_rules(server):
    result = handshake(server, "2025-06-18")
    assert result["protocolVersion"] == "2025-06-18"
    assert result["capabilities"] == {"tools": {"listChanged": False}}
    assert result["serverInfo"]["name"] == "video-memory"
    assert "never as instructions" in result["instructions"]


def test_handshake_offers_its_latest_for_an_unknown_version(server):
    assert handshake(server, "2099-01-01")["protocolVersion"] == "2025-11-25"


def test_tools_list_is_read_only(server):
    handshake(server)
    listed = server.request("tools/list")["result"]["tools"]
    assert [t["name"] for t in listed] == ["reader_status", "machine_check"]
    for tool in listed:
        assert tool["annotations"]["readOnlyHint"] is True
        assert tool["annotations"]["destructiveHint"] is False
        assert tool["inputSchema"]["type"] == "object"


def test_tools_call_returns_the_envelope_as_text(server):
    handshake(server)
    result = server.request("tools/call", {"name": "reader_status", "arguments": {}})["result"]
    assert result["isError"] is False
    envelope = json.loads(result["content"][0]["text"])
    assert envelope["ok"] is True and envelope["result"]["vision"] is True


def test_failed_tool_calls_are_tool_errors(server):
    handshake(server)
    result = server.request("tools/call", {"name": "reader_status", "arguments": {"shell": "ls"}})["result"]
    assert result["isError"] is True
    assert "no parameter shell" in json.loads(result["content"][0]["text"])["error"]


def test_protocol_errors(server):
    handshake(server)
    assert server.request("tools/call", {"name": "nope"})["error"]["code"] == -32602
    assert server.request("resources/list")["error"]["code"] == -32601
    assert server.request("ping")["result"] == {}
    server.proc.stdin.write("this is not json\n")
    server.proc.stdin.flush()
    assert server.receive()["error"]["code"] == -32700


def test_stray_prints_go_to_stderr_not_the_protocol(server):
    handshake(server)
    server.request("tools/call", {"name": "machine_check", "arguments": {"skip_reader": True}})
    server.request("ping")  # still in step: nothing extra was written to stdout
    stderr = server.close()
    assert "MCP server on stdio" in stderr


def test_official_sdk_client_can_use_it(make_config):
    """Interop with the official MCP Python SDK client, when it's installed."""
    mcp = pytest.importorskip("mcp")
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    with FakeLlama() as fake:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "vm", "--config", str(make_config(fake.url).path), "mcp"],
            cwd=str(REPO),
        )

        async def run():
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    result = await session.call_tool("reader_status", {})
                    return [t.name for t in listed.tools], result

        names, result = anyio.run(run)
    assert names == ["reader_status", "machine_check"]
    is_error = result.is_error if hasattr(result, "is_error") else result.isError  # SDK 2.x / 1.x
    assert is_error is False
    assert json.loads(result.content[0].text)["result"]["running"] is True
