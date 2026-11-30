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

Release [gravity-v0.1.0](https://github.com/astro-weights/gravity/releases/tag/gravity-v0.1.0) has one prebuilt package, for macOS on Apple silicon (arm64). On other platforms, build from source (see the docs below).

With [Homebrew](https://brew.sh/), install it from the astro-weights tap:

```bash
brew install astro-weights/tap/gravity
```

It conflicts with Homebrew's `llama.cpp` formula, because both install `llama-server` and `llama-cli`. If you have `llama.cpp`, run `brew unlink llama.cpp` first; `brew link llama.cpp` switches back.

Or use the install script. It needs no `sudo` and puts the binaries in `~/.local/bin`:

```bash
curl -fsSL https://raw.githubusercontent.com/astro-weights/gravity/main/scripts/install.sh | sh
```

To install by hand instead, download the tarball and its checksum file into one folder, then check the tarball against the checksum:

```bash
curl -LO https://github.com/astro-weights/gravity/releases/download/gravity-v0.1.0/gravity-0.1.0-macos-arm64.tar.gz
curl -LO https://github.com/astro-weights/gravity/releases/download/gravity-v0.1.0/gravity-0.1.0-macos-arm64.tar.gz.sha256
shasum -a 256 -c gravity-0.1.0-macos-arm64.tar.gz.sha256
```

A match prints `gravity-0.1.0-macos-arm64.tar.gz: OK`. The expected sha256 is `24d22ad81e161612631c05725c1a6e288010bbefbe5a09e8560376c75f635a76`.

Unpack it and start the server:

```bash
tar -xzf gravity-0.1.0-macos-arm64.tar.gz
cd gravity-0.1.0-macos-arm64
bin/llama-server --help
```

The build is unsigned and not notarized. Files fetched with `curl` run as they are. A file downloaded in a browser gets macOS's quarantine flag, and Gatekeeper blocks the binaries until you clear it. Run this in the folder that holds the unpacked directory:

```bash
xattr -dr com.apple.quarantine gravity-0.1.0-macos-arm64
```

The tarball has a build attestation from this repository's release workflow. To check it, install the [GitHub CLI](https://cli.github.com/) and run:

```bash
gh attestation verify gravity-0.1.0-macos-arm64.tar.gz -R astro-weights/gravity
```

## Docs

Full documentation: <https://astro-weights.dev/gravity/docs/>

- [Install on a Mac](https://astro-weights.dev/gravity/docs/how-to/install/)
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
