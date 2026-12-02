#!/bin/bash
# Build "Gravity Click.app" (ad-hoc signed) into a directory: scripts/build-gravity-click-app.sh OUTDIR VERSION
# Used by scripts/package-macos.sh and scripts/test-gravity-click.sh, so the test builds what ships.
# The bundle gives gravity click its own macOS permission identity (System Settings lists "Gravity
# Click", whatever terminal started it). Ad-hoc signing: no Developer ID; macOS ties the permissions
# to the signature, so a rebuilt app may need its toggles switched on again.
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 OUTDIR VERSION" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
app="$1/Gravity Click.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
swiftc -O -target arm64-apple-macos13.3 "$here/gravity-click.swift" -o "$app/Contents/MacOS/gravity-click"
sed "s/@VERSION@/$2/g" "$here/gravity-click.Info.plist" >"$app/Contents/Info.plist"
plutil -lint "$app/Contents/Info.plist" >/dev/null
codesign -s - --force "$app" 2>/dev/null
codesign --verify --strict "$app"
# system frameworks only
if otool -L "$app/Contents/MacOS/gravity-click" | tail -n +2 | grep -vE '^[[:space:]]+(/usr/lib/|/System/Library/)'; then
    echo "gravity-click links a non-system library (listed above)" >&2; exit 1
fi
