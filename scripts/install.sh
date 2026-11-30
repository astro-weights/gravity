#!/bin/sh
# Install the gravity release binaries for macOS on Apple Silicon (Metal).
#
#   curl -fsSL https://raw.githubusercontent.com/astro-weights/gravity/main/scripts/install.sh | sh
#
# GRAVITY_VERSION  release to install (default: the version below)
# GRAVITY_PREFIX   install prefix (default: $HOME/.local). Binaries go to $GRAVITY_PREFIX/bin,
#                  LICENSE, licenses/ and README.md to $GRAVITY_PREFIX/share/gravity.
#
# Never uses sudo. Safe to run again: it replaces the installed files.
# Everything runs inside main, so a download cut off halfway runs nothing.
set -eu

die() {
    echo "gravity install: $*" >&2
    exit 1
}

main() {
    version=${GRAVITY_VERSION:-0.1.0}
    prefix=${GRAVITY_PREFIX:-$HOME/.local}
    name="gravity-$version-macos-arm64"
    url="https://github.com/astro-weights/gravity/releases/download/gravity-v$version/$name.tar.gz"

    # hw.optional.arm64 is 1 on Apple Silicon, also from a shell running under Rosetta
    if [ "$(uname -s)" != Darwin ] || [ "$(/usr/sbin/sysctl -n hw.optional.arm64 2>/dev/null || true)" != 1 ]; then
        die "release binaries are for macOS on Apple Silicon (arm64) only; this machine is $(uname -s) $(uname -m).
Build from source instead: https://github.com/astro-weights/gravity"
    fi

    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    trap 'exit 1' INT TERM

    echo "Downloading $name.tar.gz"
    # no --retry: macOS curl 8.14 then exits 0 on a 404
    curl -fsSL -o "$tmp/$name.tar.gz" "$url" ||
        die "download failed: $url (is gravity-v$version a published release?)"
    curl -fsSL -o "$tmp/$name.tar.gz.sha256" "$url.sha256" ||
        die "download failed: $url.sha256"

    want=$(cut -d ' ' -f 1 "$tmp/$name.tar.gz.sha256")
    got=$(shasum -a 256 "$tmp/$name.tar.gz" | cut -d ' ' -f 1)
    [ -n "$want" ] && [ "$want" = "$got" ] ||
        die "checksum mismatch for $name.tar.gz (expected '$want', got '$got'); nothing installed"
    echo "Checksum OK"

    tar -xzf "$tmp/$name.tar.gz" -C "$tmp"
    src="$tmp/$name"
    [ -x "$src/bin/llama-server" ] || die "unexpected tarball layout: no bin/llama-server"

    mkdir -p "$prefix/bin" "$prefix/share" || die "cannot create $prefix/bin (set GRAVITY_PREFIX to a folder you own)"
    for f in "$src"/bin/*; do
        b=$(basename "$f")
        # copy then rename: overwriting a running or signed binary in place can make macOS kill it
        cp "$f" "$prefix/bin/.$b.new"
        mv -f "$prefix/bin/.$b.new" "$prefix/bin/$b"
    done
    rm -rf "$prefix/share/gravity"
    mkdir "$prefix/share/gravity"
    cp -R "$src/LICENSE" "$src/licenses" "$src/README.md" "$prefix/share/gravity/"

    line=$("$prefix/bin/llama-server" --version 2>&1 | grep '^gravity ') ||
        die "installed llama-server does not report a gravity version"
    echo "Installed $line to $prefix/bin: $(cd "$src/bin" && echo *)"

    case ":$PATH:" in
        *":$prefix/bin:"*)
            found=$(command -v llama-server || true)
            if [ "$found" != "$prefix/bin/llama-server" ]; then
                echo "Note: llama-server on your PATH is $found, not gravity's. Put $prefix/bin earlier in PATH."
            fi
            ;;
        *)
            echo "Add $prefix/bin to your PATH, for example in ~/.zshrc:"
            echo "    export PATH=\"$prefix/bin:\$PATH\""
            ;;
    esac
}

main "$@"
