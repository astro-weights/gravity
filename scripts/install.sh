#!/bin/sh
# Install the gravity release binaries: macOS on Apple Silicon (Metal) or Linux x86_64 (CPU).
#
#   curl -fsSL https://raw.githubusercontent.com/astro-weights/gravity/main/scripts/install.sh | sh
#
# GRAVITY_VERSION  release to install (default: the version below)
# GRAVITY_PREFIX   install prefix (default: $HOME/.local). The `gravity` command goes to
#                  $GRAVITY_PREFIX/bin, the binaries it runs to $GRAVITY_PREFIX/libexec/gravity,
#                  LICENSE, licenses/ and README.md to $GRAVITY_PREFIX/share/gravity.
#
# Since 0.1.4 only `gravity` goes on PATH. llama-server, llama-cli and llama-gravity-repack left in
# $GRAVITY_PREFIX/bin by 0.1.0-0.1.3 are removed; a llama-server or llama-cli there that is not
# gravity's (no gravity version) is kept.
#
# Never uses sudo. Safe to run again: it replaces the installed files.
# Everything runs inside main, so a download cut off halfway runs nothing.
set -eu

die() {
    echo "gravity install: $*" >&2
    exit 1
}

main() {
    version=${GRAVITY_VERSION:-0.1.6}
    prefix=${GRAVITY_PREFIX:-$HOME/.local}
    os=$(uname -s)
    arch=$(uname -m)
    # hw.optional.arm64 is 1 on Apple Silicon, also from a shell running under Rosetta
    if [ "$os" = Darwin ] && [ "$(/usr/sbin/sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ]; then
        target=macos-arm64
    elif [ "$os" = Linux ] && [ "$arch" = x86_64 ]; then
        target=linux-x86_64
    else
        die "release binaries are for macOS on Apple Silicon (arm64) and Linux x86_64 (CPU) only; this machine is $os $arch.
Build from source instead: https://github.com/astro-weights/gravity"
    fi
    name="gravity-$version-$target"
    url="https://github.com/astro-weights/gravity/releases/download/gravity-v$version/$name.tar.gz"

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
    # minimal Linux images have sha256sum but no (perl) shasum
    if command -v shasum >/dev/null 2>&1; then
        got=$(shasum -a 256 "$tmp/$name.tar.gz" | cut -d ' ' -f 1)
    else
        got=$(sha256sum "$tmp/$name.tar.gz" | cut -d ' ' -f 1)
    fi
    [ -n "$want" ] && [ "$want" = "$got" ] ||
        die "checksum mismatch for $name.tar.gz (expected '$want', got '$got'); nothing installed"
    echo "Checksum OK"

    tar -xzf "$tmp/$name.tar.gz" -C "$tmp"
    src="$tmp/$name"
    [ -x "$src/bin/gravity" ] && [ -x "$src/libexec/gravity/llama-server" ] ||
        die "unexpected tarball layout: no bin/gravity (this script installs 0.1.4 and later)"

    mkdir -p "$prefix/bin" "$prefix/libexec/gravity" "$prefix/share" ||
        die "cannot create $prefix/bin (set GRAVITY_PREFIX to a folder you own)"
    for f in "$src"/libexec/gravity/* "$src/bin/gravity"; do
        d=$prefix/${f#"$src"/}
        # copy then rename: overwriting a running or signed binary in place can make macOS kill it
        # cp -R: libexec/gravity also holds a directory, "Gravity Click.app"
        # -P: the Linux package keeps shared-library soname links as links
        new=$(dirname "$d")/.$(basename "$d").new
        rm -rf "$new"
        cp -RP "$f" "$new"
        [ ! -d "$d" ] || rm -rf "$d"  # mv would put the new directory inside the old one
        mv -f "$new" "$d"
    done
    rm -rf "$prefix/share/gravity"
    mkdir "$prefix/share/gravity"
    cp -R "$src/LICENSE" "$src/licenses" "$src/README.md" "$prefix/share/gravity/"

    line=$("$prefix/bin/gravity" --version 2>&1 | grep '^gravity ') ||
        die "installed gravity does not report a gravity version"
    echo "Installed $line: $prefix/bin/gravity (run, serve, cli, repack; click on macOS)"

    # 0.1.0-0.1.3 put the llama.cpp binaries themselves in bin
    for b in llama-server llama-cli llama-gravity-repack; do
        old=$prefix/bin/$b
        [ -e "$old" ] || continue
        if [ "$b" = llama-gravity-repack ] || "$old" --version 2>&1 | grep -q '^gravity '; then
            rm -f "$old"
            echo "Removed $old (from an earlier gravity; now: gravity serve, gravity cli, gravity repack)"
        fi
    done

    case ":$PATH:" in
        *":$prefix/bin:"*)
            found=$(command -v gravity || true)
            if [ "$found" != "$prefix/bin/gravity" ]; then
                echo "Note: gravity on your PATH is $found, not this one. Put $prefix/bin earlier in PATH."
            fi
            ;;
        *)
            echo "Add $prefix/bin to your PATH, for example in ~/.zshrc:"
            echo "    export PATH=\"$prefix/bin:\$PATH\""
            ;;
    esac
}

main "$@"
