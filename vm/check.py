"""Step 1: check the machine.

Reports the ROCm, PyTorch and llama.cpp already installed, then checks that
PyTorch sees the GPU and that the reader correctly describes a test image.
Nothing is installed or changed.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

from vm import images
from vm.config import Config, ConfigError
from vm.reader import Reader, ReaderError
from vm.timing import Stages

ASSETS = Path(__file__).resolve().parent / "assets"
TEST_CARD = ASSETS / "test_card.png"

# What the test card shows. scripts/make_test_card.py draws it.
CARD_SHAPES = [
    ("red", ("circle", "disc", "disk")),
    ("blue", ("square", "rectangle")),
    ("green", ("triangle",)),
]
CARD_TEXT = "KESTREL 47"
CARD_PROMPT = (
    "Describe this image in one or two sentences. Then list every shape you see, "
    "one per line, as '<color> <shape>'. Last, on a line starting 'Text:', copy any "
    "text in the image exactly."
)
PHOTO_PROMPT = (
    "Describe this photo in detail: the place, the main objects and their colors, "
    "any people and what they are doing, and any text you can read."
)
LLAMA_DIRS = ["~/llama.cpp/build/bin", "~/src/llama.cpp/build/bin", "/opt/llama.cpp/build/bin"]


def run(cmd: list[str], timeout: float = 60) -> tuple[int | None, str]:
    """Run a command; return (exit code, stdout+stderr). None if it couldn't run."""
    try:
        done = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, errors="replace"
        )
    except FileNotFoundError:
        return None, ""
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout:.0f} s"
    except OSError as e:
        return None, str(e)
    return done.returncode, (done.stdout + done.stderr).strip()


# ---------------------------------------------------------------- system


def check_system(python: str) -> dict:
    os_name = platform.platform()
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                os_name = f"{line.split('=', 1)[1].strip(chr(34))} ({platform.release()})"
    except OSError:
        pass
    return {"os": os_name, "vm_python": sys.executable, "torch_python": python}


# ---------------------------------------------------------------- ROCm


def parse_rocminfo(text: str) -> list[dict]:
    """GPU agents in rocminfo output: [{'arch': 'gfx1101', 'name': 'AMD Radeon RX 7800 XT'}]."""
    gpus: list[dict] = []
    current = None
    for line in text.splitlines():
        m = re.match(r"\s*Name:\s+(gfx[0-9a-f]+)\s*$", line)
        if m:
            current = {"arch": m.group(1), "name": None}
            gpus.append(current)
            continue
        m = re.match(r"\s*Marketing Name:\s+(.+?)\s*$", line)
        if m and current is not None and current["name"] is None:
            current["name"] = m.group(1)
            current = None
    return gpus


def check_rocm() -> dict:
    out: dict = {"version": None, "version_file": None}
    roots = [os.environ.get("ROCM_PATH"), "/opt/rocm"]
    for root in filter(None, roots):
        version_file = Path(root) / ".info" / "version"
        if version_file.is_file():
            out["version"] = version_file.read_text().strip()
            out["version_file"] = str(version_file)
            out["path"] = str(Path(root).resolve())
            break
    code, text = run(["hipconfig", "--version"], timeout=20)
    out["hipconfig"] = text.splitlines()[0] if code == 0 and text else None
    code, text = run(["amd-smi", "version"], timeout=20)
    out["amd_smi"] = text.splitlines()[0] if code == 0 and text else None
    code, text = run(["rocminfo"], timeout=30)
    if code is None and not text:
        out["rocminfo"] = "not found"
        out["gpus"] = []
    elif code != 0:
        out["rocminfo"] = f"failed (exit {code}): {text[-300:]}"
        out["gpus"] = []
    else:
        out["rocminfo"] = "ok"
        out["gpus"] = parse_rocminfo(text)
    kfd = Path("/dev/kfd")
    if not kfd.exists():
        out["kfd"] = "missing"
    elif os.access(kfd, os.R_OK | os.W_OK):
        out["kfd"] = "readable and writable"
    else:
        out["kfd"] = "no access (is this user in the render and video groups?)"
    out["hsa_override"] = os.environ.get("HSA_OVERRIDE_GFX_VERSION")
    return out


# ---------------------------------------------------------------- PyTorch

TORCH_PROBE = r"""
import json, sys, time
out = {"python": sys.version.split()[0], "executable": sys.executable}
try:
    import torch
except Exception as e:
    out["error"] = "import torch failed: %r" % (e,)
    print(json.dumps(out)); raise SystemExit
out["torch"] = torch.__version__
out["hip"] = getattr(torch.version, "hip", None)
out["cuda"] = getattr(torch.version, "cuda", None)
out["available"] = torch.cuda.is_available()
out["device_count"] = torch.cuda.device_count()
if out["available"] and out["device_count"]:
    p = torch.cuda.get_device_properties(0)
    out["device"] = p.name
    out["arch"] = getattr(p, "gcnArchName", None)
    out["total_gb"] = round(p.total_memory / 2**30, 1)
    try:
        free, _ = torch.cuda.mem_get_info(0)
        out["free_gb"] = round(free / 2**30, 1)
    except Exception:
        pass
    try:
        n = 2048
        g = torch.Generator().manual_seed(0)
        a, b = torch.randn(n, n, generator=g), torch.randn(n, n, generator=g)
        ref = a @ b
        ag, bg = a.cuda(), b.cuda()
        got = (ag @ bg).cpu()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            c = ag @ bg
        torch.cuda.synchronize()
        seconds = (time.perf_counter() - start) / 10
        out["matmul_tflops"] = round(2 * n**3 / seconds / 1e12, 1)
        out["matmul_rel_error"] = float((got - ref).abs().max() / ref.abs().max())
    except Exception as e:
        out["matmul_error"] = repr(e)
print(json.dumps(out))
"""


def check_pytorch(python: str) -> dict:
    code, text = run([python, "-c", TORCH_PROBE], timeout=300)
    last = text.splitlines()[-1] if text else ""
    try:
        out = json.loads(last)
    except json.JSONDecodeError:
        return {"error": f"probe failed (exit {code}): {text[-600:] or 'no output'}"}
    out["sees_gpu"] = bool(
        out.get("available")
        and out.get("device_count")
        and out.get("matmul_rel_error") is not None
        and out["matmul_rel_error"] < 1e-3
    )
    return out


# ---------------------------------------------------------------- llama.cpp


def parse_llama_version(text: str) -> dict:
    out: dict = {}
    m = re.search(r"version:\s*(\d+)\s*\(([0-9a-f]+)\)", text)
    if m:
        out["build"], out["commit"] = int(m.group(1)), m.group(2)
    m = re.search(r"built with (.+)", text)
    if m:
        out["built_with"] = m.group(1).strip()
    m = re.search(r"found (\d+) (ROCm|CUDA|HIP)[^\n]*devices", text)
    if m:
        out["backend"] = m.group(2)
    return out


def parse_list_devices(text: str) -> list[str]:
    devices, inside = [], False
    for line in text.splitlines():
        if line.strip().startswith("Available devices"):
            inside = True
            continue
        if inside:
            if not line.startswith((" ", "\t")) or ":" not in line:
                break
            devices.append(line.strip())
    return devices


def summarize_args(argv: list[str]) -> dict:
    """The flags of a llama-server command line that matter here."""
    names = {
        "-m": "model", "--model": "model",
        "--mmproj": "mmproj", "-mm": "mmproj",
        "-c": "context", "--ctx-size": "context",
        "-ngl": "gpu_layers", "--n-gpu-layers": "gpu_layers", "--gpu-layers": "gpu_layers",
        "--host": "host", "--port": "port",
    }
    out = {}
    for i, arg in enumerate(argv):
        key, value = arg, None
        if arg.startswith("--") and "=" in arg:
            key, value = arg.split("=", 1)
        elif i + 1 < len(argv):
            value = argv[i + 1]
        if key in names and value is not None:
            out[names[key]] = value
    return out


def running_llama_servers() -> list[dict]:
    found = []
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
            argv = [a.decode(errors="replace") for a in argv if a]
            if not argv or "llama-server" not in Path(argv[0]).name:
                continue
            try:
                exe = os.readlink(entry / "exe")
            except OSError:
                exe = argv[0]
        except OSError:
            continue
        found.append({"pid": int(entry.name), "exe": exe, "argv": argv, **summarize_args(argv)})
    return sorted(found, key=lambda s: s["pid"])


def find_llama_server(configured: str, running: list[dict]) -> tuple[str | None, str]:
    path = Path(os.path.expanduser(configured))
    if path.is_file():
        return str(path), "config.toml"
    on_path = shutil.which(configured)
    if on_path:
        return on_path, "config.toml (on PATH)"
    if running:
        return running[0]["exe"], f"running server, pid {running[0]['pid']}"
    for folder in LLAMA_DIRS:
        candidate = Path(os.path.expanduser(folder)) / "llama-server"
        if candidate.is_file():
            return str(candidate), "found on disk"
    return None, ""


def check_llama_cpp(binary_setting: str) -> dict:
    running = running_llama_servers()
    binary, source = find_llama_server(binary_setting, running)
    out: dict = {"binary": binary, "source": source, "running": running}
    if not binary:
        out["error"] = (
            f"llama-server not found (config says {binary_setting!r}). Set llama_server "
            "in config.toml to the binary from the build that runs Qwen4."
        )
        return out
    code, text = run([binary, "--version"], timeout=60)
    out.update(parse_llama_version(text))
    if "build" not in out:
        out["version_output"] = text[-400:]
    code, text = run([binary, "--list-devices"], timeout=60)
    out["devices"] = parse_list_devices(text) if code == 0 else []
    return out


# ---------------------------------------------------------------- ffmpeg (for step 2)


def check_ffmpeg() -> dict:
    code, text = run(["ffmpeg", "-hide_banner", "-version"], timeout=20)
    if code is None:
        return {"version": None}
    out = {"version": text.splitlines()[0] if text else None}
    code, text = run(["ffmpeg", "-hide_banner", "-filters"], timeout=20)
    for name in ("zscale", "tonemap", "libplacebo"):
        out[name] = bool(re.search(rf"\s{name}\s", text))
    return out


# ---------------------------------------------------------------- reader


def grade_card(answer: str) -> list[dict]:
    """Did the reader get each shape's color and the text right?"""
    lines = answer.lower().splitlines()
    colors = [color for color, _ in CARD_SHAPES]

    def has(word: str, line: str) -> bool:
        return re.search(rf"\b{word}\b", line) is not None

    items = []
    for color, shapes in CARD_SHAPES:
        others = [c for c in colors if c != color]
        ok = any(
            has(color, line)
            and any(has(shape, line) for shape in shapes)
            and not any(has(other, line) for other in others)
            for line in lines
        )
        items.append({"item": f"{color} {shapes[0]}", "ok": ok})
    squashed = re.sub(r"[^A-Z0-9]", "", answer.upper())
    items.append({"item": f'text "{CARD_TEXT}"', "ok": CARD_TEXT.replace(" ", "") in squashed})
    return items


def describe(reader: Reader, path: Path, prompt: str, baseline_tokens: int | None) -> dict:
    image = images.encode(path)
    reply = reader.chat(prompt, images=[image.data_url], max_tokens=400)
    image_tokens = None
    if reply.prompt_tokens is not None and baseline_tokens is not None:
        image_tokens = reply.prompt_tokens - baseline_tokens
    return {
        "path": str(path),
        "size": [image.width, image.height] if image.width else None,
        "note": image.note,
        "answer": reply.text,
        "seconds": round(reply.seconds, 2),
        "prompt_tokens": reply.prompt_tokens,
        "image_tokens": image_tokens,
        "completion_tokens": reply.completion_tokens,
    }


def check_reader(cfg: Config, name: str | None, photo: str | None, stages: Stages) -> dict:
    out: dict = {}
    try:
        reader = Reader.from_config(cfg, name)
        _, block = cfg.reader(name)
        out.update(name=reader.name, url=reader.url)
        with stages("reader: connect"):
            out["server"] = reader.info()
        configured_model = block.get("model_file")
        served = out["server"].get("model_path")
        if configured_model and served and Path(configured_model).name != Path(served).name:
            out["warning"] = (
                f"config.toml names {Path(configured_model).name} but the server at "
                f"{reader.url} is serving {Path(served).name}"
            )
        with stages("reader: text-only baseline"):
            baseline = reader.chat(CARD_PROMPT, max_tokens=1).prompt_tokens
            photo_baseline = reader.chat(PHOTO_PROMPT, max_tokens=1).prompt_tokens
        with stages("reader: test card"):
            out["card"] = describe(reader, TEST_CARD, CARD_PROMPT, baseline)
            out["card"]["grade"] = grade_card(out["card"]["answer"])
        if photo:
            with stages("reader: your photo"):
                out["photo"] = describe(reader, Path(photo), PHOTO_PROMPT, photo_baseline)
    except (ReaderError, ConfigError, OSError) as e:
        out["error"] = str(e)
    return out


# ---------------------------------------------------------------- report


PYTORCH_CHECK = "PyTorch sees the GPU"
CARD_CHECK = "Reader reads the test card"


def run_check(
    cfg: Config,
    reader_name: str | None,
    photo: str | None,
    skip_reader: bool,
    quiet: bool,
    reader_only: bool = False,
) -> dict:
    """reader_only tests just the reader: for a machine that isn't the one with the RX 7800 XT."""
    stages = Stages(quiet=quiet)
    python = cfg.section("machine").get("python") or sys.executable
    python = os.path.expanduser(python)
    try:
        _, block = cfg.reader(reader_name)
        binary_setting = block.get("llama_server") or "llama-server"
    except ConfigError:
        binary_setting = "llama-server"
    if reader_only and skip_reader:
        raise ConfigError("--reader-only with --skip-reader checks nothing")
    if photo and not Path(photo).is_file():
        raise ConfigError(f"photo not found: {photo}")
    if photo and Path(photo).suffix.lower() in (".heic", ".heif"):
        raise ConfigError(
            f"{Path(photo).name} is HEIC, which llama-server can't read. Convert it to JPEG "
            f"first, for example on a Mac: sips -s format jpeg -Z 1280 {photo} --out photo.jpg"
        )

    report: dict = {"step": 1, "reader_only": reader_only}
    with stages("system"):
        report["system"] = check_system(python)
    if not reader_only:
        with stages("rocm"):
            report["rocm"] = check_rocm()
        with stages("pytorch"):
            report["pytorch"] = check_pytorch(python)
        with stages("llama.cpp"):
            report["llama_cpp"] = check_llama_cpp(binary_setting)
        with stages("ffmpeg"):
            report["ffmpeg"] = check_ffmpeg()
    if not skip_reader:
        report["reader"] = check_reader(cfg, reader_name, photo, stages)

    checks = []
    if not reader_only:
        checks.append({"check": PYTORCH_CHECK, "status": "pass" if report["pytorch"].get("sees_gpu") else "fail"})
    reader = report.get("reader")
    if reader is None:
        checks.append({"check": CARD_CHECK, "status": "skipped"})
    else:
        card_ok = "card" in reader and all(i["ok"] for i in reader["card"]["grade"])
        checks.append({"check": CARD_CHECK, "status": "pass" if card_ok else "fail"})
        checks.append({
            "check": "Reader describes your photo",
            "status": "judge it yourself" if "photo" in reader else "not run (pass --photo)",
        })
    report["checks"] = checks
    report["passed"] = all(c["status"] == "pass" for c in checks if c["check"] in (PYTORCH_CHECK, CARD_CHECK))
    report["timings"] = stages.seconds
    report["_stages"] = stages
    return report


def _yes(flag) -> str:
    return "yes" if flag else "no"


def render(report: dict) -> str:
    title = "reader only" if report.get("reader_only") else "machine check"
    lines: list[str] = [f"Video memory · step 1 · {title}", ""]

    def row(label: str, value) -> None:
        lines.append(f"  {label:<14}{value}")

    s = report["system"]
    lines.append("System")
    row("OS", s["os"])
    row("Python", s["torch_python"])

    if not report.get("reader_only"):
        r = report["rocm"]
        lines += ["", "ROCm"]
        row("version", f"{r['version']}  ({r.get('path', r['version_file'])})" if r["version"] else "not found in /opt/rocm or $ROCM_PATH")
        if r.get("hipconfig"):
            row("hipconfig", r["hipconfig"])
        if r.get("amd_smi"):
            row("amd-smi", r["amd_smi"])
        gpus = ", ".join(f"{g['arch']} {g['name'] or ''}".strip() for g in r["gpus"]) or f"none ({r['rocminfo']})"
        row("GPUs", gpus)
        row("/dev/kfd", r["kfd"])
        row("HSA override", r["hsa_override"] or "not set")

        p = report["pytorch"]
        lines += ["", "PyTorch"]
        if p.get("error"):
            row("error", p["error"])
        else:
            build = f"HIP {p['hip']}" if p.get("hip") else (f"CUDA {p['cuda']} (not a ROCm build)" if p.get("cuda") else "CPU only (not a ROCm build)")
            row("version", f"{p['torch']}  ({build})")
            if p.get("available") and p.get("device_count"):
                free = f", {p['free_gb']} GB free" if p.get("free_gb") is not None else ""
                row("GPU", f"{p.get('device')} · {p.get('arch')} · {p.get('total_gb')} GB{free}")
                if "matmul_rel_error" in p:
                    row("matmul", f"2048×2048 fp32 · {p['matmul_tflops']} TFLOPS · relative error {p['matmul_rel_error']:.1e}")
                else:
                    row("matmul", f"failed: {p.get('matmul_error')}")
            else:
                row("GPU", "not visible to PyTorch")

        ll = report["llama_cpp"]
        lines += ["", "llama.cpp"]
        if ll.get("error"):
            row("error", ll["error"])
        else:
            row("binary", f"{ll['binary']}  ({ll['source']})")
            if "build" in ll:
                row("version", f"b{ll['build']} ({ll['commit']})" + (f", {ll['backend']} backend" if ll.get("backend") else ""))
            else:
                row("version", f"couldn't read it: {ll.get('version_output', '')!r}")
            if ll.get("built_with"):
                row("built with", ll["built_with"])
            row("devices", "; ".join(ll["devices"]) or "none listed")
        for server in ll.get("running", []):
            bits = [f"pid {server['pid']}", server["exe"]]
            bits += [f"{k} {Path(server[k]).name if k in ('model', 'mmproj') else server[k]}"
                     for k in ("model", "mmproj", "context", "port") if k in server]
            row("running", " · ".join(bits))
        if not ll.get("running"):
            row("running", "no llama-server running")

        f = report["ffmpeg"]
        lines += ["", "ffmpeg (needed in step 2)"]
        if f.get("version"):
            row("version", f["version"])
            row("HDR filters", f"zscale {_yes(f['zscale'])} · tonemap {_yes(f['tonemap'])} · libplacebo {_yes(f['libplacebo'])}")
        else:
            row("version", "not found")

    rd = report.get("reader")
    if rd is not None:
        lines += ["", f"Reader ({rd.get('name', '?')}, {rd.get('url', '?')})"]
        if rd.get("server"):
            sv = rd["server"]
            model = Path(sv["model_path"]).name if sv.get("model_path") else "?"
            vision = {True: "yes", False: "NO (no mmproj loaded)", None: "not reported"}[sv.get("vision")]
            row("server", f"llama-server {sv.get('build') or ''} · {model} · context {sv.get('context')} · vision {vision}".replace("  ", " "))
        if rd.get("warning"):
            row("warning", rd["warning"])
        if rd.get("error"):
            row("error", rd["error"].replace("\n", "\n" + " " * 14))
        for key, label in (("card", "test card"), ("photo", "your photo")):
            if key not in rd:
                continue
            d = rd[key]
            size = f"{d['size'][0]}×{d['size'][1]}" if d.get("size") else "original size"
            tokens = f"{d['image_tokens']} image tokens" if d.get("image_tokens") is not None else "image tokens not reported"
            row(label, f"{Path(d['path']).name} · {size} · {tokens} · {d['seconds']} s")
            if d.get("note"):
                row("", d["note"])
            for text_line in d["answer"].splitlines() or ["(empty answer)"]:
                lines.append(f"  {'':<14}│ {text_line}")
            if "grade" in d:
                row("auto-check", "  ".join(f"{'✓' if i['ok'] else '✗'} {i['item']}" for i in d["grade"]))
        card = rd.get("card", {})
        if card.get("image_tokens") and card.get("size") == [1280, 720]:
            row("token math", f"10 frames at 1280×720 ≈ {10 * card['image_tokens']:,} tokens (the doc assumes ~9,000)")

    lines += ["", "Reader check" if report.get("reader_only") else "Step 1 check"]
    for c in report["checks"]:
        lines.append(f"  {c['status'].upper() if c['status'] in ('pass', 'fail') else '----':<6}{c['check']}" +
                     ("" if c["status"] in ("pass", "fail") else f": {c['status']}"))
    if report.get("reader_only"):
        lines.append("  ROCm, PyTorch and llama.cpp on the RX 7800 XT weren't checked: this doesn't pass step 1.")
    lines += ["", "Time", report["_stages"].table()]
    return "\n".join(lines)


def main(cfg: Config, args) -> int:
    report = run_check(cfg, args.reader, args.photo, args.skip_reader, quiet=args.json, reader_only=args.reader_only)
    stages = report.pop("_stages")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        report["_stages"] = stages
        print(render(report))
    return 0 if report["passed"] else 1
