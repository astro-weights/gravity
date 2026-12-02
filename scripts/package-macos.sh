#!/usr/bin/env bash
# Build and package the gravity macOS arm64 (Metal) release tarball.
# Run from the repo root: scripts/package-macos.sh
# Output: dist/gravity-<version>-macos-arm64.tar.gz and .tar.gz.sha256
# Static build: the binaries link only system libraries, so they run from any directory.
set -euo pipefail

version=$(sed -n 's/^#define GRAVITY_VERSION "\(.*\)"$/\1/p' common/build-info.h)
[ -n "$version" ] || { echo "GRAVITY_VERSION not found in common/build-info.h" >&2; exit 1; }
name="gravity-${version}-macos-arm64"
build=build-release
# bin/gravity (scripts/gravity) runs libexec/gravity/<bin>. The real binaries stay off PATH, so they
# never clash with Homebrew's llama.cpp. Command names are set in scripts/gravity only.
bins=(llama-server llama-cli llama-gravity-repack)

# The web UI is built from tools/ui with `npm ci` (pinned by package-lock.json) and embedded in
# llama-server; never downloaded (LLAMA_USE_PREBUILT_UI=OFF). Without npm the build would quietly
# embed nothing, so npm is required.
command -v npm >/dev/null || { echo "npm not found: the web UI is built from tools/ui with npm" >&2; exit 1; }

# Same flags as .github/workflows/macos.yml, plus static libs, a vendored TLS library and the web UI.
cmake -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=13.3 \
    -DGGML_NATIVE=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_RPC=ON -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_BUILD_UI=ON \
    -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_BORINGSSL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$build" --config Release -j "$(sysctl -n hw.ncpu)" --target "${bins[@]}"
# 0.1.2 shipped with 'UI: embedded 0 assets': fail instead
grep -q '^#define LLAMA_UI_HAS_ASSETS 1' "$build/tools/ui/ui.h" || { echo "web UI not embedded ($build/tools/ui/ui.h)" >&2; exit 1; }

stage="dist/$name"
rm -rf "$stage" "dist/$name.tar.gz" "dist/$name.tar.gz.sha256"
mkdir -p "$stage/bin" "$stage/libexec/gravity" "$stage/licenses"
for b in "${bins[@]}"; do
    cp "$build/bin/$b" "$stage/libexec/gravity/"
    # only /usr/lib and /System libraries may remain
    if otool -L "$stage/libexec/gravity/$b" | tail -n +2 | grep -vE '^[[:space:]]+(/usr/lib/|/System/Library/)'; then
        echo "$b links a non-system library (listed above)" >&2; exit 1
    fi
done

# gravity click: a Swift helper, system frameworks only
swiftc -O -target arm64-apple-macos13.3 scripts/gravity-click.swift -o "$stage/libexec/gravity/gravity-click"
if otool -L "$stage/libexec/gravity/gravity-click" | tail -n +2 | grep -vE '^[[:space:]]+(/usr/lib/|/System/Library/)'; then
    echo "gravity-click links a non-system library (listed above)" >&2; exit 1
fi

# bin/gravity, and the `gravity run` catalog beside the binaries (install.sh and the Homebrew
# formula copy all of libexec/gravity)
cp scripts/gravity "$stage/bin/gravity"
chmod 755 "$stage/bin/gravity"
cp scripts/gravity-catalog.tsv "$stage/libexec/gravity/catalog.tsv"
for c in version "cli --version"; do
    # shellcheck disable=SC2086
    "$stage/bin/gravity" $c 2>&1 | grep -qF "gravity $version" || { echo "bin/gravity $c does not print gravity $version" >&2; exit 1; }
done
"$stage/bin/gravity" click --help >/dev/null || { echo "bin/gravity click --help failed" >&2; exit 1; }
"$stage/bin/gravity" run --list | grep '^qwen3.5-9b-terse ' >/dev/null || { echo "bin/gravity run --list does not list the catalog" >&2; exit 1; }

cp LICENSE "$stage/"
cp licenses/* "$stage/licenses/"
cp vendor/cpp-httplib/LICENSE "$stage/licenses/LICENSE-cpp-httplib"
cp vendor/hash/sha256/LICENSE "$stage/licenses/LICENSE-sha256"
cp vendor/hash/xxhash/LICENSE "$stage/licenses/LICENSE-xxhash"
cp vendor/hash/rotate-bits/LICENSE.md "$stage/licenses/LICENSE-rotate-bits"
cp "$build"/_deps/boringssl-src/LICENSE "$stage/licenses/LICENSE-boringssl"

cat > "$stage/README.md" <<EOF
# gravity ${version} for macOS (Apple Silicon, Metal)

gravity is a fork of llama.cpp: https://github.com/astro-weights/gravity
Changes in this release: CHANGELOG.md in the repo.

    bin/gravity --version
    bin/gravity serve -m model.gguf --lora adapter.gguf --eval-mode
    bin/gravity serve -m model.gguf --port 8080    # web UI: http://127.0.0.1:8080
    bin/gravity cli -m model.gguf -p "What is 17 * 23?" -st
    bin/gravity run --list
    bin/gravity run qwen3.5-9b-terse -- --port 8080    # downloads 5.7 GB once

bin/gravity is the only command. The llama.cpp binaries it runs
(llama-server, llama-cli, llama-gravity-repack) are in libexec/gravity,
off PATH. Help for one command: bin/gravity serve --help

Needs macOS 13.3 or later on an Apple Silicon Mac. If macOS blocks the
binaries because they are not notarized, run once:

    xattr -dr com.apple.quarantine ${name}

LICENSE is gravity's licence (MIT, same as upstream llama.cpp). licenses/
holds the notices of bundled third-party code.
EOF

tar -C dist -czf "dist/$name.tar.gz" "$name"
(cd dist && shasum -a 256 "$name.tar.gz" > "$name.tar.gz.sha256")
cat "dist/$name.tar.gz.sha256"
