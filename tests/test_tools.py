import json

from tests.fake_llama import FakeLlama
from tests.test_check import GOOD_ANSWER
from vm import cli, tools


def test_every_tool_has_a_closed_schema_and_only_optional_params():
    for tool in tools.TOOLS.values():
        schema = tool.input_schema()
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert "required" not in schema
        for spec in schema["properties"].values():
            assert spec["type"] in ("string", "boolean") and spec["description"]


def test_reader_status_when_running(make_config):
    with FakeLlama() as fake:
        envelope = tools.call(make_config(fake.url), "reader_status")
    assert envelope == {
        "ok": True,
        "result": {
            "reader": "test",
            "url": fake.url,
            "running": True,
            "model": "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            "build": "b9999-abc1234",
            "context": 16384,
            "vision": True,
            "router": False,
        },
    }


def test_reader_status_when_stopped(make_config):
    envelope = tools.call(make_config("http://127.0.0.1:9/v1"), "reader_status")
    assert envelope["ok"] is True
    assert envelope["result"]["running"] is False
    assert "vm reader start" in envelope["result"]["problem"]


def test_reader_status_refuses_a_public_address(make_config):
    envelope = tools.call(make_config("http://8.8.8.8/v1"), "reader_status")
    assert envelope["result"]["running"] is False
    assert "not this PC" in envelope["result"]["problem"]


def test_bad_calls_come_back_as_errors_not_exceptions(make_config):
    cfg = make_config("http://127.0.0.1:9/v1")
    assert tools.call(cfg, "delete_everything") == {"ok": False, "error": "no tool named 'delete_everything'"}
    assert "no parameter" in tools.call(cfg, "reader_status", {"command": "rm -rf /"})["error"]
    assert "must be a boolean" in tools.call(cfg, "machine_check", {"skip_reader": "yes"})["error"]
    assert "no [readers.nope]" in tools.call(cfg, "reader_status", {"reader": "nope"})["error"]
    assert "photo not found" in tools.call(cfg, "machine_check", {"photo": "/nope.jpg"})["error"]


def test_machine_check_tool_returns_the_report(make_config):
    with FakeLlama(answer=GOOD_ANSWER) as fake:
        envelope = tools.call(make_config(fake.url), "machine_check")
    report = envelope["result"]
    assert envelope["ok"] is True
    assert report["checks"][1] == {"check": "Reader reads the test card", "status": "pass"}
    assert "_stages" not in report and "reader: test card" in report["timings"]
    json.dumps(envelope)  # everything in it is plain JSON


def test_cli_status_json_matches_the_tool(make_config, capsys):
    with FakeLlama() as fake:
        cfg = make_config(fake.url)
        assert cli.main(["--config", str(cfg.path), "status", "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == tools.call(cfg, "reader_status")


def test_cli_status_human(make_config, capsys):
    assert cli.main(["--config", str(make_config("http://127.0.0.1:9/v1").path), "status"]) == 1
    assert "not running" in capsys.readouterr().out


def test_cli_errors_are_json_with_json(make_config, capsys):
    cfg = make_config("http://127.0.0.1:9/v1")
    assert cli.main(["--config", str(cfg.path), "status", "--json", "--reader", "nope"]) == 2
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["ok"] is False and "no [readers.nope]" in envelope["error"]
