import json
import sys

from tests.fake_llama import FakeLlama
from vm import check, cli
from vm.timing import Stages

ROCMINFO = """\
*******
Agent 1
*******
  Name:                    AMD Ryzen 7 7700X 8-Core Processor
  Uuid:                    CPU-XX
  Marketing Name:          AMD Ryzen 7 7700X 8-Core Processor
  Vendor Name:             CPU
*******
Agent 2
*******
  Name:                    gfx1101
  Uuid:                    GPU-0123456789abcdef
  Marketing Name:          AMD Radeon RX 7800 XT
  Vendor Name:             AMD
  ISA Info:
    ISA 1
      Name:                    amdgcn-amd-amdhsa--gfx1101
"""

LLAMA_VERSION = """\
ggml_cuda_init: GGML_CUDA_FORCE_MMQ:    no
ggml_cuda_init: found 1 ROCm devices:
  Device 0: AMD Radeon RX 7800 XT, gfx1101 (0x1101), VMM: no, Wave Size: 32
version: 6873 (a1b2c3d4)
built with cc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0 for x86_64-linux-gnu
"""

GOOD_ANSWER = """\
Three colored shapes sit above the words KESTREL 47 on a pale background.
red circle
blue square
green triangle
Text: KESTREL 47"""


def test_parse_rocminfo_finds_the_gpu_only():
    assert check.parse_rocminfo(ROCMINFO) == [{"arch": "gfx1101", "name": "AMD Radeon RX 7800 XT"}]


def test_parse_llama_version():
    assert check.parse_llama_version(LLAMA_VERSION) == {
        "build": 6873,
        "commit": "a1b2c3d4",
        "built_with": "cc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0 for x86_64-linux-gnu",
        "backend": "ROCm",
    }


def test_parse_list_devices():
    text = "load_backend: loaded ROCm backend\nAvailable devices:\n  ROCm0: AMD Radeon RX 7800 XT (16368 MiB, 16112 MiB free)\n"
    assert check.parse_list_devices(text) == ["ROCm0: AMD Radeon RX 7800 XT (16368 MiB, 16112 MiB free)"]


def test_summarize_args_reads_short_long_and_equals_forms():
    argv = ["/x/llama-server", "-m", "/m/q4.gguf", "--mmproj=/m/mmproj.gguf", "--ctx-size", "16384", "--port", "8081", "-ngl", "99"]
    assert check.summarize_args(argv) == {
        "model": "/m/q4.gguf", "mmproj": "/m/mmproj.gguf", "context": "16384", "port": "8081", "gpu_layers": "99",
    }


def test_grade_card_passes_a_right_answer():
    assert all(item["ok"] for item in check.grade_card(GOOD_ANSWER))


def test_grade_card_catches_swapped_colors_and_bad_text():
    answer = "Shapes.\nblue circle\nred square\ngreen triangle\nText: KESTREL 41"
    grades = {g["item"]: g["ok"] for g in check.grade_card(answer)}
    assert grades == {"red circle": False, "blue square": False, "green triangle": True, 'text "KESTREL 47"': False}


def test_grade_card_is_not_fooled_by_words_containing_red():
    # "colored" contains "red"; that must not count as naming red.
    answer = "a blue-colored square\na red circle\na green triangle\nText: KESTREL 47"
    assert all(g["ok"] for g in check.grade_card(answer))


def test_check_reader_against_a_fake_server(make_config, tmp_path):
    photo = tmp_path / "photo.png"
    photo.write_bytes(check.TEST_CARD.read_bytes())
    with FakeLlama(answer=GOOD_ANSWER) as fake:
        cfg = make_config(fake.url)
        out = check.check_reader(cfg, None, str(photo), Stages(quiet=True))
    assert "error" not in out, out.get("error")
    assert out["server"]["vision"] is True
    assert out["card"]["size"] == [1280, 720]
    assert out["card"]["image_tokens"] == 920
    assert all(g["ok"] for g in out["card"]["grade"])
    assert out["photo"]["answer"] == GOOD_ANSWER
    # The images went as JPEG data URLs, like saved frames.
    image_part = fake.requests[-1]["body"]["messages"][0]["content"][0]
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_check_reader_warns_when_the_server_runs_another_model(make_config):
    with FakeLlama(answer=GOOD_ANSWER) as fake:
        cfg = make_config(fake.url, model_file="/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        out = check.check_reader(cfg, None, None, Stages(quiet=True))
    assert "Qwen3VL-8B-Instruct-Q4_K_M.gguf" in out["warning"]


def test_full_check_runs_without_rocm_and_says_what_failed(make_config, capsys):
    # This test machine has no GPU, ROCm, PyTorch or llama.cpp: every stage must still report.
    with FakeLlama(answer=GOOD_ANSWER) as fake:
        cfg = make_config(fake.url)
        code = cli.main(["--config", str(cfg.path), "check", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert code == 1  # PyTorch can't see a GPU here
    assert report["checks"][0] == {"check": "PyTorch sees the GPU", "status": "fail"}
    assert report["checks"][1] == {"check": "Reader reads the test card", "status": "pass"}
    assert set(report["timings"]) >= {"system", "rocm", "pytorch", "llama.cpp", "ffmpeg", "reader: test card"}


def test_human_report_renders(make_config, capsys):
    with FakeLlama(answer=GOOD_ANSWER) as fake:
        cfg = make_config(fake.url)
        cli.main(["--config", str(cfg.path), "check"])
    text = capsys.readouterr().out
    assert "Step 1 check" in text
    assert "✓ red circle" in text
    assert "10 frames at 1280×720 ≈ 9,200 tokens" in text
    assert "Time" in text and "total" in text


def test_reader_unreachable_is_reported_not_raised(make_config, capsys):
    cfg = make_config("http://127.0.0.1:9/v1")
    code = cli.main(["--config", str(cfg.path), "check", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert code == 1
    assert "vm reader start" in report["reader"]["error"]
    assert report["checks"][1]["status"] == "fail"


def test_torch_probe_reports_a_missing_torch():
    out = check.check_pytorch(sys.executable)
    if "torch" in out:  # a machine with torch installed: the probe ran for real
        assert "sees_gpu" in out
    else:
        assert "import torch failed" in out["error"]
        assert out["sees_gpu"] is False


def test_reader_only_skips_the_machine_and_passes_on_the_card(make_config, capsys):
    with FakeLlama(answer=GOOD_ANSWER) as fake:
        cfg = make_config(fake.url)
        code = cli.main(["--config", str(cfg.path), "check", "--reader-only", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert report["reader_only"] is True
    assert not {"rocm", "pytorch", "llama_cpp", "ffmpeg"} & report.keys()
    assert [c["check"] for c in report["checks"]] == ["Reader reads the test card", "Reader describes your photo"]


def test_reader_only_report_says_it_is_not_step_1(make_config, capsys):
    with FakeLlama(answer=GOOD_ANSWER) as fake:
        cfg = make_config(fake.url)
        cli.main(["--config", str(cfg.path), "check", "--reader-only"])
    text = capsys.readouterr().out
    assert "reader only" in text and "ROCm" not in text.split("Reader check")[0]
    assert "this doesn't pass step 1" in text


def test_heic_photos_get_a_conversion_hint(make_config, tmp_path, capsys):
    photo = tmp_path / "IMG_0001.HEIC"
    photo.write_bytes(b"not really heic")
    cfg = make_config("http://127.0.0.1:9/v1")
    assert cli.main(["--config", str(cfg.path), "check", "--reader-only", "--photo", str(photo)]) == 2
    assert "sips -s format jpeg" in capsys.readouterr().err
