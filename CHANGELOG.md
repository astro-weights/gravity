# Changelog

All notable changes to gravity are listed here. gravity is a fork of llama.cpp; this file lists only what gravity adds or changes. Upstream changes are in upstream's release notes. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow [Semantic Versioning](https://semver.org/); while the version is 0.x, any release may break things.

## [Unreleased]

### Added

- `gravity click` can ask a model server on another machine: `--server URL` (`--url` still works; env `GRAVITY_BASE_URL`; a trailing `/v1` is fine) and `--api-key KEY` (env `GRAVITY_API_KEY`) send the screenshot there with `Authorization: Bearer`. Because the screenshot leaves your Mac, it asks once in the terminal per remote server (`scheme://host:port`, kept in `~/Library/Application Support/gravity/remote-hosts`) and sends nothing without that answer; redirects are not followed. Loopback servers are unchanged.

### Changed

- `gravity serve` and `gravity run` refuse to start llama-server on a `--host` beyond this machine (anything but 127.x, localhost, ::1 or a `.sock` path) unless an API key is set (`--api-key`, `--api-key-file` or `LLAMA_API_KEY`); with a key they turn `/slots` and the web UI off unless you pass `--slots` or `--webui`. Loopback launches are unchanged.

## [0.1.6] - 2026-12-03

Tag `gravity-v0.1.6`. Based on llama.cpp v1.0.0 (`b1b770d90`), same as 0.1.5.

### Added

- A Linux x86_64 package (CPU only, no GPU backend) beside the macOS arm64 one. It has the same `gravity` command and layout; `gravity click` is macOS only.
- `gravity click "INSTRUCTION"` (macOS): asks a running Granite Vision server where to click on a screenshot, shows a red dot, and clicks only after you press Return on the dot (Esc cancels). It runs as `Gravity Click.app`, so Screen Recording and mouse-event permission are listed in System Settings under that name, whichever terminal you use; the first run asks for them and opens System Settings. Release builds are signed with a project certificate (self-signed, no Developer ID), so the permissions stay on across updates. Before clicking it checks the screen under the dot again and cancels if it changed since the screenshot.
- `gravity click` asks the model a second time on a zoomed-in crop around its first answer, which lands clicks on small targets more often. Each click takes about twice as long (about 10.6 s instead of 5.2 s with the f16 model on an M3 Pro). `--no-zoom` asks once, which is faster and slightly better on web pages.
- `gravity click` works with Qwen3.5 as well as Granite Vision. It picks the prompt and answer format from the model name the server reports, or from `--profile granite|qwen`. For Qwen it switches thinking off and offers three speed/accuracy presets (M3 Pro, 3024×1964 screen): `--preset fast` (default, about 8 s a click), `balanced` (about 14 s) and `precise` (about 40 s, the most accurate). Zoom did about 5 points worse on phone-shaped screenshots in testing, so use `--no-zoom` there.
- `gravity run qwen3.5-4b` downloads Qwen3.5-4B (Q8_0) and its image projector, both pinned by sha256, and serves them where `gravity click` looks by default. A catalog entry whose second file is named `mmproj*` is passed as an image projector rather than as an adapter. `gravity run` reports the catalog name as the model id, so `gravity click` picks the right profile.

### Changed

- `gravity run` on Linux keeps downloads in `$XDG_CACHE_HOME/gravity` (default `~/.cache/gravity`); macOS keeps `~/Library/Caches/gravity`. It checks sha256 with `sha256sum` when `shasum` is missing.

## [0.1.5] - 2026-12-01

Tag `gravity-v0.1.5`. Based on llama.cpp v1.0.0 (`b1b770d90`), same as 0.1.4. Only the macOS package changes.

### Added

- `gravity run NAME` downloads a published adapter and its base model, then serves them with the adapter on at strength 1. `gravity run --list` shows the names: `qwen3.5-9b-terse` and `gemma-4-e4b-terse`. Each file comes from Hugging Face at a fixed commit and must match its sha256 before it is used; the base models are the Q4_K_M GGUFs from unsloth (5.7 GB and 5.0 GB). Downloads are kept in `~/Library/Caches/gravity` and an interrupted download resumes. `--eval` starts the server in eval mode instead (strength 0 until a request sets it, with a receipt on every answer). Arguments after `--` go to `llama-server`.

### Changed

- `scripts/install.sh` installs the 0.1.4 layout: `gravity` to `~/.local/bin` and the binaries to `~/.local/libexec/gravity`. It removes the `llama-server`, `llama-cli` and `llama-gravity-repack` that 0.1.0 to 0.1.3 put in `~/.local/bin`; a `llama-server` or `llama-cli` there that is not gravity's is kept. It installs 0.1.4 and later only.

## [0.1.4] - 2026-12-01

Tag `gravity-v0.1.4`. Based on llama.cpp v1.0.0 (`b1b770d90`), same as 0.1.3. Only the macOS package changes.

### Changed

- The macOS package has one command, `gravity`: `gravity serve` runs `llama-server`, `gravity cli` runs `llama-cli`, `gravity repack` runs `llama-gravity-repack`, and `gravity --version` prints the version. Arguments pass through unchanged. The three binaries moved from `bin/` to `libexec/gravity/`, off PATH, so gravity no longer clashes with Homebrew's `llama.cpp`.

## [0.1.3] - 2026-12-01

Tag `gravity-v0.1.3`. Based on llama.cpp v1.0.0 (`b1b770d90`), same as 0.1.2. Only the macOS package changes.

### Fixed

- The prebuilt macOS package now includes the web UI. In 0.1.2 and earlier the package was built without it, so `llama-server` answered `/` with 404. The UI is built from `tools/ui` with `npm ci` and its lockfile; it is not downloaded. The package script stops if no UI got embedded.

## [0.1.2] - 2026-11-30

Tag `gravity-v0.1.2`. Based on llama.cpp v1.0.0 (`b1b770d90`), same as 0.1.0, plus the two upstream fixes listed below.

What the eval-mode penalty change does and does not show: on Gemma 4 E4B tool calls (BFCL multi-turn, 20 tasks, 4 trials each, bf16 GGUF), gravity 0.1.1 scored 10/80, gravity with this change 13/80 and vLLM 13/80. The difference between 0.1.1 and this change is -3.75 points with a 95% interval of -10.00 to +1.25, so it is not evidence that the change raises the score. The change is made because it matches how OpenAI and vLLM count penalties.

With a Q4 GGUF of the same model and a presence penalty applied over the whole reply, the model repeated tool calls in a loop; bf16 and Q8_0 GGUFs did not. For tool calls on small models, prefer a Q8_0 or bf16 GGUF.

### Added

- `convert_hf_to_gguf.py` converts the text model of Granite Vision checkpoints whose `text_config` has no `architectures` (Granite Vision 5.0). Upstream fix #32237 (`3549c274d`), picked onto the 1.0.0 base.

### Changed

- `--eval-mode`: penalties and DRY now count only the tokens the reply generates. Before, the server fed the prompt to the sampler chain, so with `presence_penalty` set the first tokens of a reply were penalized for repeating the last 64 prompt tokens (for example a file name from a tool result). OpenAI and vLLM count generated tokens only. When the request sets a repeat, presence or frequency penalty and no `repeat_last_n`, eval mode fills `repeat_last_n` with the slot's context size, so the penalty covers the whole reply. The receipt adds `repeat_last_n` and `penalty_scope: "generated"`. Outside eval mode nothing changes.

### Fixed

- Gemma 4 tool calls: when the model opened a thought and went straight to a tool call without closing the thought, the parser kept the tool call inside the reasoning text and the reply had no tool call. The thought now also ends at `<|tool_call>`. Upstream fix #32232 (`1c2adc75f`), picked onto the 1.0.0 base.

## [0.1.1] - 2026-11-30

Tag `gravity-v0.1.1`. Based on llama.cpp v1.0.0 (`b1b770d90`), same as 0.1.0.

### Added

- `scripts/install.sh` installs the macOS arm64 release: `curl -fsSL https://raw.githubusercontent.com/astro-weights/gravity/main/scripts/install.sh | sh`. It checks the sha256, installs to `~/.local/bin` (`GRAVITY_PREFIX` changes the prefix, `GRAVITY_VERSION` the release) and never uses sudo.

### Fixed

- `--eval-mode`: a request without `samplers` got the chain `[top_k, temperature]` even when it set `top_p`, `min_p`, `typical_p`, `top_n_sigma`, `xtc_probability`, `dry_multiplier` or a repeat, presence or frequency penalty, so those fields had no effect and the receipt did not say so. The filled chain now adds the stage of each such field, in upstream's order; `gravity.samplers` shows it.
- `llama-server --version` in the release download printed `build 1`, because the release build checked out only the last commit. It now prints the real upstream build number.

## [0.1.0] - 2026-11-30

Tag `gravity-v0.1.0`. gravity tags carry the `gravity-` prefix because upstream llama.cpp already uses `v0.1.0` to `v1.0.0`. Based on llama.cpp v1.0.0 (`b1b770d90`).

### Added

- A prebuilt download for Apple Silicon Macs: `gravity-0.1.0-macos-arm64.tar.gz` with `llama-server`, `llama-cli` and `llama-gravity-repack`, built by `scripts/package-macos.sh` (Metal, static, macOS 13.3 or later). `llama-server --version` prints the gravity version.
- `--model-sha256` and `--lora-sha256` check the model and each adapter file at startup; a mismatch stops the server before it loads anything.
- `--eval-mode`: one slot, no prompt cache, every adapter at scale 0 at start, fixed defaults for absent sampling fields, refusal of routes that could run without them.
- The `gravity` provenance object in eval-mode responses and `GET /props`: gravity `version`, upstream `build`, devices available and used, `device_info`, `layers_on_device`, `output_device`, model and adapter sha256, adapter scales, seed, temperature, samplers, and which fields were filled or overridden.
- Experimental, off by default: `--gravity-stream` (with `--moe-cache-mib`) reads MoE cache misses from the model file, output bit-identical to the cache without it; `--gravity-stream-threads` sets the read threads.
- Expert LoRA tensors of cached experts are copied to the cache device once instead of every token; an adapter on streamed experts gives bit-identical output with streaming on or off (server test).
- Prototype, off by default: `--gravity-residency-mib` drops cold expert pages of the mmap after each decode. It also works with the MoE cache when `--gravity-stream` covers every expert, and turns itself off under GPU-wrapped experts (full Metal offload), with experts the stream does not cover, and where the OS cannot drop pages.
- `llama-gravity-repack` rewrites a MoE GGUF with 4096-byte alignment and a per-expert offset index; stock llama.cpp still loads the result.
- `scripts/gravity-bench.py` compares stock mmap, MoE cache and `--gravity-stream`, cold and warm, and writes JSON.

### Changed

- A bad per-request `lora` list (or `POST /lora-adapters` body) returns HTTP 400 instead of being partly ignored.

### Fixed

- `--lora-init-without-apply` now starts every global adapter scale at 0 (v1.0.0 left them at 1.0).
- A request without `lora` after one with `lora` no longer reuses a prompt cache computed under the other adapter setting (upstream #30367, cherry-picked).
- The GGUF writer, `gguf-split` and `llama-quantize` keep a file's `general.alignment`.

### Known gaps

- Only Metal on Apple Silicon is tested as a release binary. There is no CUDA download; CUDA builds from source and runs in a scheduled CI build.
- `--gravity-stream` covers MoE experts only, and warmup and prompt processing still read experts through the mmap.
- The prebuilt server has no web UI (built with `-DLLAMA_USE_PREBUILT_UI=OFF`).
- The macOS binaries are not notarized; the tarball README says how to clear the quarantine flag.
