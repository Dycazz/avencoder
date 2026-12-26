# avencoder: video memory v0.1

v0.1 takes one recorded hour of video with sound and does two things with it: it lists the important events it caught, and it answers typed questions about the hour. Everything runs locally on one PC with an RX 7800 XT.

**Status:** step 1 of 8 is built: `vm check` (checking the machine). It hasn't been run on the real PC yet.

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

## Tests

```sh
pip install pytest
python -m pytest
```

The tests use a fake `llama-server`, so they run without a GPU or models.
