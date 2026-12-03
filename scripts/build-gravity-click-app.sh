#!/bin/bash
# Build "Gravity Click.app" into a directory: scripts/build-gravity-click-app.sh OUTDIR VERSION
# Used by scripts/package-macos.sh and scripts/test-gravity-click.sh, so the test builds what ships.
# The bundle gives gravity click its own macOS permission identity (System Settings lists "Gravity
# Click", whatever terminal started it). macOS ties the permissions to the signature:
# - GRAVITY_CLICK_P12 set (base64 .p12, password in GRAVITY_CLICK_P12_PASSWORD; release builds):
#   signed with that self-signed certificate. The designated requirement names the certificate,
#   not the build, so permissions survive updates. No Developer ID, no notarization.
# - unset (dev and PR builds): ad-hoc. Each build is a new identity; toggles may need switching again.
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 OUTDIR VERSION" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
app="$1/Gravity Click.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
swiftc -O -target arm64-apple-macos13.3 "$here/gravity-click/Core.swift" "$here/gravity-click/main.swift" -o "$app/Contents/MacOS/gravity-click"
sed "s/@VERSION@/$2/g" "$here/gravity-click.Info.plist" >"$app/Contents/Info.plist"
plutil -lint "$app/Contents/Info.plist" >/dev/null
if [ -n "${GRAVITY_CLICK_P12:-}" ]; then
    # Throwaway keychain, on the user search list only while signing: on hosted macOS 26 runners
    # `codesign --keychain` alone says "no identity found" (release gravity-v0.1.6). No trust setting:
    # the identity signs while untrusted, and add-trusted-cert waits on a GUI prompt.
    kd=$(mktemp -d)
    kc="$kd/sign.keychain-db"
    old=()
    while IFS= read -r k; do k=${k#*\"}; old+=("${k%\"}"); done < <(security list-keychains -d user)
    trap 'security list-keychains -d user -s "${old[@]}"; security delete-keychain "$kc" 2>/dev/null; rm -rf "$kd"' EXIT
    kp=$(uuidgen)
    security create-keychain -p "$kp" "$kc"
    security unlock-keychain -p "$kp" "$kc"
    printf %s "$GRAVITY_CLICK_P12" | base64 -D >"$kd/id.p12"
    security import "$kd/id.p12" -k "$kc" -P "${GRAVITY_CLICK_P12_PASSWORD:-}" -T /usr/bin/codesign >/dev/null
    security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$kp" "$kc" >/dev/null
    security list-keychains -d user -s "$kc" "${old[@]}"
    id=$(security find-identity -p codesigning "$kc" | awk '$1 == "1)" { print $2; exit }')
    [ -n "$id" ] || { echo "no code-signing identity in GRAVITY_CLICK_P12" >&2; exit 1; }
    codesign --keychain "$kc" -s "$id" --force "$app"  # errors stay visible; prints "replacing existing signature"
else
    codesign -s - --force "$app" 2>/dev/null
fi
codesign --verify --strict "$app"
# system frameworks only
if otool -L "$app/Contents/MacOS/gravity-click" | tail -n +2 | grep -vE '^[[:space:]]+(/usr/lib/|/System/Library/)'; then
    echo "gravity-click links a non-system library (listed above)" >&2; exit 1
fi
