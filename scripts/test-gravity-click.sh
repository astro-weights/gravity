#!/bin/bash
# Offline test of `gravity click`: builds gravity-click, runs it against a stub OpenAI server with
# PNG fixtures. Every run uses --dry-run (or fails before the click code); it never clicks, takes no
# screenshot and touches no macOS permission.
#   bash scripts/test-gravity-click.sh
set -eu
[ "$(uname -s)" = Darwin ] || { echo "gravity click is macOS only; skipped"; exit 0; }
here=$(cd "$(dirname "$0")" && pwd)
t=$(mktemp -d)
spid=
trap '[ -z "$spid" ] || { kill "$spid"; wait "$spid"; } 2>/dev/null || :; rm -rf "$t"' EXIT
pass=0

fail() { echo "FAIL: $*" >&2; exit 1; }
ok() { pass=$((pass + 1)); }

swiftc -O -target arm64-apple-macos13.3 "$here/gravity-click.swift" -o "$t/gravity-click" || fail "swiftc"
mkdir -p "$t/pkg/bin" "$t/pkg/libexec/gravity"
cp "$here/gravity" "$t/pkg/bin/gravity"
cp "$t/gravity-click" "$t/pkg/libexec/gravity/gravity-click"

# gray PNGs of the three shapes
python3 - "$t" <<'PY'
import struct, sys, zlib
def png(path, w, h):
    chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    raw = (b"\0" + b"\x80" * w) * h
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
d = sys.argv[1]
png(d + "/wide.png", 3024, 1964); png(d + "/tall.png", 1000, 2000); png(d + "/square.png", 1000, 1000)
PY

# stub server: replies with the text in $t/reply, checks each request, logs problems to $t/bad
cat >"$t/stub.py" <<'PY'
import http.server, json, sys
d = sys.argv[1]
PROMPT = 'Find the UI element for this instruction: "the OK button". Output its bounding box as [x1, y1, x2, y2] with coordinates normalized to 0-1000. Output only the box.'
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            assert self.path == "/v1/chat/completions", self.path
            assert body["temperature"] == 0 and body["max_tokens"] == 64, body
            msgs = body["messages"]
            assert len(msgs) == 1 and msgs[0]["role"] == "user", "no system message"
            img, txt = msgs[0]["content"]
            assert img["type"] == "image_url" and img["image_url"]["url"].startswith("data:image/png;base64,"), "image first"
            assert txt == {"type": "text", "text": PROMPT}, txt
        except AssertionError as e:
            open(d + "/bad", "a").write(repr(e) + "\n")
        out = json.dumps({"choices": [{"message": {"content": open(d + "/reply").read()}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    def log_message(self, *a): pass
s = http.server.HTTPServer(("127.0.0.1", 0), H)
open(d + "/port", "w").write(str(s.server_port))
s.serve_forever()
PY
python3 "$t/stub.py" "$t" &
spid=$!
for _ in $(seq 50); do [ -s "$t/port" ] && break; sleep 0.1; done
[ -s "$t/port" ] || fail "stub server did not start"
stub=http://127.0.0.1:$(cat "$t/port")

# gc IMAGE REPLY [extra args]: one dry run against the stub, JSON on stdout
gc() {
    img=$1 reply=$2
    shift 2
    printf '%s' "$reply" >"$t/reply"
    "$t/pkg/bin/gravity" click --dry-run --image "$t/$img.png" --scale 2 --url "$stub" "$@" "the OK button" </dev/null
}
# check IMAGE REPLY KEY EXPECTED: JSON field KEY equals EXPECTED (a JSON value)
check() {
    out=$(gc "$1" "$2") || fail "$1 '$2': exit $?"
    python3 - "$out" "$3" "$4" <<'PY' || fail "$1 '$2' $3: got $out, want $4"
import json, sys
j = json.loads(sys.argv[1])
assert j[sys.argv[2]] == json.loads(sys.argv[3]), j[sys.argv[2]]
PY
    ok
}

# box centre -> image px -> points; wide 3024x1964 at scale 2
check wide '[400, 400, 600, 600]' model '[500, 500]'
check wide '[400, 400, 600, 600]' box '[400, 400, 600, 600]'
check wide '[400, 400, 600, 600]' image_px '[1512, 982]'
check wide '[400, 400, 600, 600]' point '[756, 491]'
check wide '[400, 400, 600, 600]' image_size '[3024, 1964]'
check wide '[400, 400, 600, 600]' scale '2'
# extra text around the box, floats, a clamped box
check wide 'Box: [400.0, 400.0, 600.0, 600.0].' image_px '[1512, 982]'
check wide '[990, 990, 2000, 2000]' image_px '[3023, 1963]'
# tall 1000x2000: y = ym/1000 * W * 16/9 = 1600
check tall '[450, 850, 550, 950]' image_px '[500, 1600]'
check square '[400, 400, 600, 600]' image_px '[500, 500]'
check wide '[400, 400, 600, 600]' reply '"[400, 400, 600, 600]"'

# fewer than 4 numbers: exit 4, reply on stdout
rc=0
gc wide '(500, 500)' >"$t/out" 2>/dev/null || rc=$?
[ "$rc" = 4 ] && grep -qF '(500, 500)' "$t/out" || fail "no box: rc $rc"
ok

# the stub saw image-before-text, the exact prompt, no system message, temperature 0
[ ! -e "$t/bad" ] || fail "bad requests: $(cat "$t/bad")"
ok

# no server (a port that was just free): exit 2
port=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
rc=0
"$t/pkg/bin/gravity" click --dry-run --image "$t/wide.png" --url "http://127.0.0.1:$port" x </dev/null 2>"$t/err" || rc=$?
[ "$rc" = 2 ] && grep -q 'no server at' "$t/err" || fail "no server: rc $rc $(cat "$t/err")"
ok

# usage errors: exit 2 (all before any screen or click code)
for args in "--bogus x" "--dry-run" "--dry-run a b" "--url" "--show 0 x"; do
    rc=0
    # shellcheck disable=SC2086
    "$t/pkg/bin/gravity" click $args </dev/null 2>/dev/null || rc=$?
    [ "$rc" = 2 ] || fail "'$args': rc $rc"
    ok
done

# click path (no --dry-run/--show) with stdin that is not a terminal: exit 2, no click, no newline sent
printf '[400, 400, 600, 600]' >"$t/reply"
rc=0
"$t/pkg/bin/gravity" click --image "$t/wide.png" --scale 2 --url "$stub" "the OK button" </dev/null 2>"$t/err" || rc=$?
[ "$rc" = 2 ] && grep -q 'needs a terminal' "$t/err" || fail "non-tty stdin: rc $rc $(cat "$t/err")"
ok

# an error that is not "cannot connect" is not reported as "no server": exit 2, 'request to ... failed'
rc=0
"$t/pkg/bin/gravity" click --dry-run --image "$t/wide.png" --url "foo://127.0.0.1" x </dev/null 2>"$t/err" || rc=$?
[ "$rc" = 2 ] && grep -q 'request to foo://127.0.0.1 failed' "$t/err" && ! grep -q 'no server' "$t/err" || fail "other URL error: rc $rc $(cat "$t/err")"
ok

# --help through the wrapper and directly
"$t/pkg/bin/gravity" click --help | grep -q '^usage: gravity click' || fail "wrapper --help"
ok
"$t/gravity-click" --help >/dev/null || fail "--help"
ok

# the overlay path (--show) never clicks: with --image it needs no permission and exits by itself.
# Opt-in only because it flashes a red dot on the screen: SHOW=1 bash scripts/test-gravity-click.sh
if [ -n "${SHOW:-}" ]; then
    printf '[400, 400, 600, 600]' >"$t/reply"
    s=$(date +%s)
    "$t/pkg/bin/gravity" click --image "$t/wide.png" --scale 2 --show 3 --url "$stub" "the OK button" </dev/null >/dev/null
    [ $(($(date +%s) - s)) -ge 3 ] || fail "--show returned early"
    ok
fi

echo "gravity click: $pass/$pass passed"
