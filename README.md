# gravity

<p align="center">
  <a href="https://astro-weights.dev/gravity/"><img alt="gravity: run large models on consumer hardware" src="https://astro-weights.dev/gravity/social-preview.png" width="640"></a>
</p>

**Run an open model with an adapter, and know which adapter, at what strength, on every answer.**

gravity is our fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) for running the LoRA adapters that [astro-weights](https://github.com/astro-weights/astro-weights) makes. An adapter is a small course correction to a model, and when you measure one you need to know it was actually on, or actually off, for every request. Stock llama.cpp makes that easy to get wrong.

## What gravity adds
- Pinned files. `--model-sha256` and `--lora-sha256` check the base model and each adapter before loading. A wrong file stops the server and names both hashes.
- Eval mode. `--eval-mode` turns on one slot and no prompt cache, starts every adapter at strength 0, and fills any missing sampling field with a fixed default.
- Strict `lora` lists. Bad `lora` entries get HTTP 400 instead of being ignored.
- A receipt on every answer in eval mode. Each answer reports the strength and sha256 of every adapter, the model's sha256, which fields gravity filled or overrode, and the device that ran it.

gravity follows upstream llama.cpp releases (currently v1.0.0) and keeps its MIT licence.

[![CI](https://github.com/astro-weights/gravity/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/astro-weights/gravity/actions/workflows/ci.yml?query=branch%3Amain)
[![CUDA build](https://github.com/astro-weights/gravity/actions/workflows/cuda.yml/badge.svg?event=schedule)](https://github.com/astro-weights/gravity/actions/workflows/cuda.yml)
[![macOS release build](https://github.com/astro-weights/gravity/actions/workflows/macos.yml/badge.svg)](https://github.com/astro-weights/gravity/actions/workflows/macos.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Based on llama.cpp v1.0.0, see [UPSTREAM.md](UPSTREAM.md). Upstream README: [README.upstream.md](README.upstream.md).

## Download

Release [gravity-v0.1.6](https://github.com/astro-weights/gravity/releases/tag/gravity-v0.1.6) has two prebuilt packages: macOS on Apple silicon (arm64) and Linux x86_64. The Linux package is new in 0.1.6 and runs on the CPU only (no GPU backend); `gravity click` is macOS only. On other platforms, build from source (see the docs below).

On a Mac with [Homebrew](https://brew.sh/), install it from the astro-weights tap:

```bash
brew install astro-weights/tap/gravity
```

Or use the install script (macOS arm64 only). It needs no `sudo`, puts the `gravity` command in `~/.local/bin` and the binaries it runs in `~/.local/libexec/gravity`:

```bash
curl -fsSL https://raw.githubusercontent.com/astro-weights/gravity/main/scripts/install.sh | sh
```

To install by hand instead, download the tarball for your platform and its checksum file into one folder, then check the tarball against the checksum. macOS arm64:

```bash
curl -LO https://github.com/astro-weights/gravity/releases/download/gravity-v0.1.6/gravity-0.1.6-macos-arm64.tar.gz
curl -LO https://github.com/astro-weights/gravity/releases/download/gravity-v0.1.6/gravity-0.1.6-macos-arm64.tar.gz.sha256
shasum -a 256 -c gravity-0.1.6-macos-arm64.tar.gz.sha256
```

Linux x86_64:

```bash
curl -LO https://github.com/astro-weights/gravity/releases/download/gravity-v0.1.6/gravity-0.1.6-linux-x86_64.tar.gz
curl -LO https://github.com/astro-weights/gravity/releases/download/gravity-v0.1.6/gravity-0.1.6-linux-x86_64.tar.gz.sha256
sha256sum -c gravity-0.1.6-linux-x86_64.tar.gz.sha256
```

A match prints the file name followed by `OK`. The expected sha256 values:

| Package | sha256 |
|---|---|
| `gravity-0.1.6-macos-arm64.tar.gz` | `c3a7037476fc2907a0befc60d129a42ea743125f586ba600fee7dafc2509aff0` |
| `gravity-0.1.6-linux-x86_64.tar.gz` | `eebe01f552271bc481dd609481abd06e8a1b6890c96638b822c7e94891469997` |

Unpack it and check the server's options (use `linux-x86_64` in place of `macos-arm64` on Linux):

```bash
tar -xzf gravity-0.1.6-macos-arm64.tar.gz
cd gravity-0.1.6-macos-arm64
bin/gravity serve --help
```

The macOS build is not notarized. Files fetched with `curl` run as they are. A file downloaded in a browser gets macOS's quarantine flag, and Gatekeeper blocks the binaries until you clear it. Run this in the folder that holds the unpacked directory:

```bash
xattr -dr com.apple.quarantine gravity-0.1.6-macos-arm64
```

Each tarball has a build attestation from this repository's release workflow. To check it, install the [GitHub CLI](https://cli.github.com/) and run:

```bash
gh attestation verify gravity-0.1.6-macos-arm64.tar.gz -R astro-weights/gravity
```

## Quickstart

Run one of our published adapters on its base model:

```bash
gravity run gemma-4-e4b-terse -- --port 8080
```

`gravity run` downloads the base model and the adapter from Hugging Face at fixed commits, checks each file's sha256 before using it, and serves them with the adapter on at strength 1. This one is 5.0 GB of base model plus a 0.4 MB adapter ([model card](https://huggingface.co/glitch401/gemma-4-E4B-terse)). `gravity run --list` shows every name with its sizes and card. Read the card before you rely on an adapter. Downloads stay in `~/Library/Caches/gravity` on macOS and `$XDG_CACHE_HOME/gravity` (default `~/.cache/gravity`) on Linux (`GRAVITY_CACHE` sets another folder), and an interrupted download resumes. `--eval` starts eval mode instead: strength 0 until a request sets `lora`, and a receipt on every answer. Arguments after `--` go to `llama-server`. `gravity run` is in the macOS package since 0.1.5 and in the Linux package since 0.1.6.

Or run any GGUF model. `gravity serve` passes its arguments to `llama-server`, and `gravity cli` to `llama-cli`.

```bash
gravity serve -m MODEL.gguf -ngl 99 --port 8080
```

Always pass `--port`: without it, gravity listens on 9931. Either server speaks the OpenAI chat API:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is 17 * 23?"}], "max_tokens": 1024}'
```

For the web UI, open http://127.0.0.1:8080 in a browser (included in the prebuilt package since 0.1.3).

Or download a model from Hugging Face and serve it in one step, or ask one question in the terminal:

```bash
gravity serve -hf ggml-org/gemma-3-270m-GGUF -ngl 99 --port 8080
gravity cli -m MODEL.gguf -ngl 99 -p "What is 17 * 23?" -st
```

To pin the files by hand and switch the adapter per request, see the [Quickstart](https://astro-weights.dev/gravity/docs/how-to/quickstart/).

### Click on screen (macOS)

Since 0.1.6. `gravity click` takes a screenshot of your main display, asks a running Granite Vision or Qwen3.5-4B server where the thing you describe is, and shows a red dot there. Press Return to click on the dot. Esc, any other key or 60 s without a key cancels. It never starts a server, so start one first:

```bash
gravity serve -m MODEL.gguf --mmproj MMPROJ.gguf
gravity click "the Save button"
```

It picks a profile from the model name the server reports. Qwen takes `--preset fast|balanced|precise` (default `fast`); Granite has no presets. `--no-zoom` skips the second, zoomed-in pass. `--dry-run` prints where it would click as JSON and never clicks. The first run asks macOS for permission for the app "Gravity Click", not your terminal, then exits; switch it on in System Settings and run again. Models, preset times, permissions and exit codes: [Click on screen](https://astro-weights.dev/gravity/docs/how-to/click/).

## Docs

Full documentation: <https://astro-weights.dev/gravity/docs/>

- [Quickstart](https://astro-weights.dev/gravity/docs/how-to/quickstart/)
- [Click on screen](https://astro-weights.dev/gravity/docs/how-to/click/) (macOS)
- [Install](https://astro-weights.dev/gravity/docs/how-to/install/) (macOS, Linux x86_64)
- [Build from source](https://astro-weights.dev/gravity/docs/how-to/build/)
- [Evaluate an adapter](https://astro-weights.dev/gravity/docs/how-to/evaluate-adapter/) with astro-weights
- [Stream MoE experts](https://astro-weights.dev/gravity/docs/how-to/stream-moe-experts/) (experimental)
- [Flags and fields](https://astro-weights.dev/gravity/docs/reference/flags-and-fields/)
- [Upstream base and licence](https://astro-weights.dev/gravity/docs/reference/upstream/)
- [What gravity adds](https://astro-weights.dev/gravity/docs/explanation/what-gravity-adds/)
- [Measured](https://astro-weights.dev/gravity/docs/explanation/measured/)
- [What gravity is not](https://astro-weights.dev/gravity/docs/explanation/what-gravity-is-not/)

## Upstream base and rebase policy

- Base: llama.cpp `v1.0.0`, commit `b1b770d90d94`.
- Move the base only to an upstream `v*` release, at most once a month, each move its own pull request.
- gravity's changes stay as separate commits on top of the base.

Details: [UPSTREAM.md](UPSTREAM.md).

## Licence

MIT. Copyright (c) 2023-2026 The ggml authors. See [LICENSE](LICENSE). gravity is built on llama.cpp by the ggml authors.

Dependencies:

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
