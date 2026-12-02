#!/usr/bin/env bash
# Build and package the gravity Linux x86_64 (CPU) release tarball.
# Run from the repo root on Ubuntu 22.04 (glibc 2.35; the binaries run on that glibc or newer):
#   scripts/package-linux.sh
# Output: dist/gravity-<version>-linux-x86_64.tar.gz and .tar.gz.sha256
# CPU only: one libggml-cpu-<level>.so per x86 level (SSE4.2 up to AVX-512/AMX); llama.cpp loads the best
# one for the machine at start. Shared libraries sit beside the binaries in libexec/gravity (RUNPATH $ORIGIN).
# Same layout as scripts/package-macos.sh: bin/gravity is the only command, real binaries off PATH.
set -euo pipefail

version=$(sed -n 's/^#define GRAVITY_VERSION "\(.*\)"$/\1/p' common/build-info.h)
[ -n "$version" ] || { echo "GRAVITY_VERSION not found in common/build-info.h" >&2; exit 1; }
name="gravity-${version}-linux-x86_64"
build=build-release
bins=(llama-server llama-cli llama-gravity-repack)

[ "$(uname -sm)" = "Linux x86_64" ] || { echo "build on Linux x86_64, not $(uname -sm)" >&2; exit 1; }
command -v npm >/dev/null || { echo "npm not found: the web UI is built from tools/ui with npm" >&2; exit 1; }

# OpenMP off: no libgomp dependency (ggml's own thread pool instead). Web UI and TLS as on macOS.
# shellcheck disable=SC2016  # $ORIGIN is for the linker, not the shell
cmake -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_OPENMP=OFF \
    -DGGML_RPC=ON -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=ON \
    -DLLAMA_BUILD_BORINGSSL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
# The backend modules (libggml-cpu-*.so) are dependencies of ggml, so these targets build them too.
cmake --build "$build" --config Release -j "$(nproc)" --target "${bins[@]}"
grep -q '^#define LLAMA_UI_HAS_ASSETS 1' "$build/tools/ui/ui.h" || { echo "web UI not embedded ($build/tools/ui/ui.h)" >&2; exit 1; }

stage="dist/$name"
rm -rf "$stage" "dist/$name.tar.gz" "dist/$name.tar.gz.sha256"
mkdir -p "$stage/bin" "$stage/libexec/gravity" "$stage/licenses"
x="$stage/libexec/gravity"
for b in "${bins[@]}"; do cp "$build/bin/$b" "$x/"; done
cp -P "$build"/bin/*.so* "$x/"   # -P: keep the soname symlinks as links
ls "$x"/libggml-cpu-*.so >/dev/null || { echo "no libggml-cpu-*.so backends built" >&2; exit 1; }
# Every library must resolve to the system (/lib, /usr/lib) or to libexec/gravity itself, never the build tree.
for f in "$x"/*; do
    [ -L "$f" ] && continue
    if ldd "$f" | grep -vE "=> (/lib|/usr/lib|/lib64|$(cd "$x" && pwd))/|linux-vdso|ld-linux" | grep .; then
        echo "$f links a library outside the system and libexec/gravity (listed above)" >&2; exit 1
    fi
done

cp scripts/gravity "$stage/bin/gravity"
chmod 755 "$stage/bin/gravity"
cp scripts/gravity-catalog.tsv "$x/catalog.tsv"

cp LICENSE "$stage/"
cp licenses/* "$stage/licenses/"
cp vendor/cpp-httplib/LICENSE "$stage/licenses/LICENSE-cpp-httplib"
cp vendor/hash/sha256/LICENSE "$stage/licenses/LICENSE-sha256"
cp vendor/hash/xxhash/LICENSE "$stage/licenses/LICENSE-xxhash"
cp vendor/hash/rotate-bits/LICENSE.md "$stage/licenses/LICENSE-rotate-bits"
cp "$build"/_deps/boringssl-src/LICENSE "$stage/licenses/LICENSE-boringssl"

cat > "$stage/README.md" <<EOF
# gravity ${version} for Linux (x86_64, CPU)

gravity is a fork of llama.cpp: https://github.com/astro-weights/gravity
Changes in this release: CHANGELOG.md in the repo.

    bin/gravity --version
    bin/gravity serve -m model.gguf --lora adapter.gguf --eval-mode
    bin/gravity serve -m model.gguf --port 8080    # web UI: http://127.0.0.1:8080
    bin/gravity cli -m model.gguf -p "What is 17 * 23?" -st

bin/gravity is the only command. The llama.cpp binaries it runs
(llama-server, llama-cli, llama-gravity-repack) and their libraries are in
libexec/gravity, off PATH. Help for one command: bin/gravity serve --help

CPU only, no GPU. Needs glibc 2.35 or newer (Ubuntu 22.04, Debian 12,
Fedora 36 or later). At start llama.cpp picks the fastest CPU backend
(libexec/gravity/libggml-cpu-*.so) for this processor.

LICENSE is gravity's licence (MIT, same as upstream llama.cpp). licenses/
holds the notices of bundled third-party code.
EOF

tar -C dist -czf "dist/$name.tar.gz" "$name"
(cd dist && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
cat "dist/$name.tar.gz.sha256"
