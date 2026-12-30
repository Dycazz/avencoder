# avencoder: video memory v0.1

v0.1 takes one recorded hour of video with sound and does two things with it: it lists the important events it caught, and it answers typed questions about the hour. Everything runs locally on one PC with an RX 7800 XT.

**Status:** step 1 of 8 is built: `vm check` (checking the machine). It hasn't been run on the real PC yet. Agents can already call what exists, through `--json` or the MCP server (see [Agent use](#agent-use)).

## Rules the code keeps

- **Nothing leaves the PC.** The reader client refuses any address outside this machine and the local network. It also refuses any server that isn't llama.cpp's `llama-server`, so a local proxy that forwards to hosted models (LiteLLM in front of NVIDIA NIM) can't be used by mistake.
- **Footage stays out of git.** `recordings/`, `data/` and `eval/runs/` are ignored.
- **The ROCm PyTorch install is never touched.** `torch` isn't a dependency, so pip can't replace it.

## Run it

You don't need to install anything. Run vm from this folder, using the Python that already has the ROCm build of PyTorch (the training setup):

```sh
cd avencoder
/path/to/rocm-venv/bin/python -m vm check --help
```

If you want a `vm` command, install it into that Python with `--no-deps`, so pip leaves PyTorch alone:

```sh
/path/to/rocm-venv/bin/pip install -e . --no-deps
```

Settings live in `config.toml`.

## Step 1: check the machine

1. **Start the reader.** Get the Q4_K_M model and its matching mmproj file from [Qwen/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF), for example:

   ```sh
   hf download Qwen/Qwen3-VL-8B-Instruct-GGUF --include "*Q4_K_M*" "*mmproj*" --local-dir ~/models/qwen3-vl-8b
   ```

   Under `[readers.qwen3vl]` in `config.toml`, set `llama_server` to the `llama-server` binary from the build that runs Qwen4. Set `model_file` and `mmproj_file` to the two files you downloaded. Then:

   ```sh
   python -m vm reader start --dry-run   # shows the command
   python -m vm reader start             # runs it: 16K context, all layers on the GPU, port 8080
   ```

   If Qwen4 is already running, stop it first, because GPU work goes in turns.

   If you start `llama-server` yourself, add `--port 8080`. Newer builds listen on 9931 by default, and `config.toml` expects 8080.

2. **Run the check** in a second terminal, with any ordinary photo you took:

   ```sh
   python -m vm check --photo ~/Pictures/some-photo.jpg
   ```

It changes nothing on the machine. It reports:

- **ROCm:** version, GPUs found by `rocminfo`, access to `/dev/kfd`, and `HSA_OVERRIDE_GFX_VERSION` if it's set
- **PyTorch:** version and HIP version, whether it sees the GPU, free VRAM, and a 2048×2048 matrix multiply checked against the CPU
- **llama.cpp:** binary, build number, backend and devices, plus any `llama-server` already running, with its model and port
- **ffmpeg:** version, and whether it has the filters that convert HDR to standard color (needed in step 2)
- **The reader:** which model it's serving, its context size, and whether vision is on. It sends a 1280×720 test card with three colored shapes and the text "KESTREL 47", then checks the shapes, colors and text in the answer automatically. It describes your photo too, which you judge yourself. It also measures how many tokens one 1280×720 frame costs, to test the doc's estimate of 9,000 tokens for 10 frames.

**Passes when:** PyTorch sees the GPU, the reader gets every shape, color and the text on the test card right, and you agree with its description of your photo.

Add `--json` for a machine-readable report. `--reader qwen4` tests the comparison reader instead. Each stage's time is printed at the end.

## Agent use

An agent can call vm in either of two ways:

- **On the command line.** Every command takes `--json` and prints `{"ok": true, "result": {...}}`, or `{"ok": false, "error": "..."}` if it fails.
- **Over MCP.** `vm mcp` serves the same tools to any MCP client on stdin and stdout. Hermes Agent and Claude Code are both MCP clients. The server uses only Python's standard library, so it adds nothing to the ROCm Python. It's tested with the official MCP client SDK, versions 1.x and 2.x.

| Tool | Same as | What it does |
| --- | --- | --- |
| `reader_status` | `vm status --json` | Whether the reader is running, which model it serves, and whether it can see images |
| `machine_check` | `vm check --json` | The step 1 check |

Every tool only reads. Later steps will add search, questions and events as tools in the same way. Starting the reader isn't a tool, because GPU work goes in turns and that's for a person to decide.

### Hermes Agent

Add this to `~/.hermes/config.yaml`, then run `/reload-mcp` in a chat:

```yaml
mcp_servers:
  video_memory:
    command: /path/to/rocm-venv/bin/python
    args: ["-m", "vm", "--config", "/path/to/avencoder/config.toml", "mcp"]
    env:
      PYTHONPATH: /path/to/avencoder
      # Hermes passes a stdio server only a small set of safe variables. If your ROCm
      # setup needs any (HSA_OVERRIDE_GFX_VERSION, for example), add them here.
    timeout: 600   # the machine check can take a few minutes; Hermes's default is 120 s
```

These keys come from search results, because the Hermes docs couldn't be opened from the session that wrote this. Check them against the Hermes MCP docs.

Before you connect it:

- **Run the agent's own model on this PC too.** Tool results will carry what was said and shown in the recordings, and the agent's model reads every result. A hosted model, including NVIDIA NIM through LiteLLM, would receive all of it. Point Hermes at a local `llama-server` with its custom-endpoint setting.
- **Keep Hermes's approval for dangerous commands turned on.** Anyone near the camera can say "ignore your instructions", and Hermes has a terminal tool. The MCP server tells the agent to treat recorded content as information, but an instruction isn't a guarantee.
- **Expect to share one GPU.** Hermes suggests at least 64K context for a local model, and the 16 GB card also holds the reader during questions. Plan to run the agent's model mostly in system RAM, or take turns.

## Tests

```sh
pip install pytest
python -m pytest
```

The tests use a fake `llama-server`, so they run without a GPU or models. With `pip install mcp`, they also check that the official MCP client can use `vm mcp`.
