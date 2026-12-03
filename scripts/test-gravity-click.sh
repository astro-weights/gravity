#!/bin/bash
# Offline test of `gravity click`: builds Gravity Click.app, runs it against a stub OpenAI server
# with PNG fixtures. Every run uses --image with --dry-run (or fails before the click code), which
# skips all permission code: it never clicks, takes no screenshot and touches no macOS permission.
#   bash scripts/test-gravity-click.sh
set -eu
[ "$(uname -s)" = Darwin ] || { echo "gravity click is macOS only; skipped"; exit 0; }
here=$(cd "$(dirname "$0")" && pwd)
t=$(mktemp -d)
spid= rpid=
trap '[ -z "$spid" ] || { kill "$spid"; wait "$spid"; } 2>/dev/null || :; [ -z "$rpid" ] || { kill "$rpid"; wait "$rpid"; } 2>/dev/null || :; rm -rf "$t"' EXIT
pass=0
skipped=0
# never read or write the real settings folder; the caller's server and key do not count
unset GRAVITY_BASE_URL GRAVITY_API_KEY
export GRAVITY_CONFIG_DIR="$t/cfg/gravity"

fail() { echo "FAIL: $*" >&2; exit 1; }
ok() { pass=$((pass + 1)); }

# the same script package-macos.sh runs: plist, ad-hoc signature and system-library check included
mkdir -p "$t/pkg/bin" "$t/pkg/libexec/gravity"
"$here/build-gravity-click-app.sh" "$t/pkg/libexec/gravity" 0.0.0-test || fail "build-gravity-click-app.sh"
cp "$here/gravity" "$t/pkg/bin/gravity"
app="$t/pkg/libexec/gravity/Gravity Click.app"
bin="$app/Contents/MacOS/gravity-click"
plutil -lint "$app/Contents/Info.plist" >/dev/null || fail "plutil"
codesign --verify --strict "$app" || fail "codesign"
ok
[ "$(plutil -extract CFBundleIdentifier raw "$app/Contents/Info.plist")" = dev.astro-weights.gravity.click ] &&
    [ "$(plutil -extract LSUIElement raw "$app/Contents/Info.plist")" = true ] &&
    [ "$(plutil -extract CFBundleShortVersionString raw "$app/Contents/Info.plist")" = 0.0.0-test ] || fail "Info.plist keys"
ok
# nothing in the click app reads stdin or synthesizes key events
! grep -nE 'readLine|CGEvent\(keyboardEventSource|osascript|isatty|tcflush' "$here"/gravity-click/*.swift || fail "stdin or key synthesis in gravity-click/*.swift"
ok

# certificate signing (release builds): a throwaway self-signed cert in a throwaway keychain. Two
# builds of different versions must differ in cdhash but keep one designated requirement naming the
# certificate, which is what lets macOS keep the permissions across updates.
o=/usr/bin/openssl
$o req -x509 -newkey rsa:2048 -nodes -keyout "$t/k.pem" -out "$t/c.pem" -days 2 -subj "/CN=gravity click test" \
    -addext "keyUsage=critical,digitalSignature" -addext "extendedKeyUsage=critical,codeSigning" 2>/dev/null &&
    $o pkcs12 -export -inkey "$t/k.pem" -in "$t/c.pem" -out "$t/t.p12" -passout pass:pw || fail "make test cert"
for v in 1 2; do
    mkdir -p "$t/s$v"
    GRAVITY_CLICK_P12=$(base64 <"$t/t.p12") GRAVITY_CLICK_P12_PASSWORD=pw \
        "$here/build-gravity-click-app.sh" "$t/s$v" "0.0.$v" || fail "signed build $v"
    codesign --verify --strict "$t/s$v/Gravity Click.app" || fail "signed build $v verify"
    codesign -d -r- "$t/s$v/Gravity Click.app" 2>&1 | grep designated >"$t/dr$v"
    codesign -dvvv "$t/s$v/Gravity Click.app" 2>&1 | grep -E '^(CDHash|Authority)=' >"$t/id$v"
done
grep -qE 'certificate (leaf|root) = H"' "$t/dr1" && cmp -s "$t/dr1" "$t/dr2" || fail "designated requirement: $(cat "$t/dr1" "$t/dr2")"
grep -q '^Authority=gravity click test$' "$t/id1" && ! cmp -s "$t/id1" "$t/id2" || fail "authority/cdhash: $(cat "$t/id1" "$t/id2")"
ok

# gray PNGs of the three shapes
python3 - "$t" <<'PY'
import struct, sys, zlib
def png(path, w, h, white_rows=0):
    chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    raw = (b"\0" + b"\xff" * w) * white_rows + (b"\0" + b"\x80" * w) * (h - white_rows)
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
d = sys.argv[1]
png(d + "/wide.png", 3024, 1964); png(d + "/tall.png", 1000, 2000); png(d + "/square.png", 1000, 1000)
png(d + "/speck.png", 1000, 1000, 1); png(d + "/half.png", 1000, 1000, 500)  # stale-dot fixtures
PY

# stub server: replies with the text in $t/reply, checks each request, logs problems to $t/bad.
# GET /v1/models names the model in $t/model (default a Granite file name); requests must use the
# matching profile's prompt, and the qwen one must switch thinking off
cat >"$t/stub.py" <<'PY'
import base64, http.server, json, os, struct, sys
d = sys.argv[1]
bind = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1"
PROMPTS = {
    "granite": 'Find the UI element for this instruction: "{q}". Output its bounding box as [x1, y1, x2, y2] with coordinates normalized to 0-1000. Output only the box.',
    "qwen": 'Where should I click to: "{q}"? Output the click point as (x, y) with coordinates normalized to 0-1000. Output only the point.',
}
def profile_of(text):  # which prompt, with any instruction in place of {q}
    for name, p in PROMPTS.items():
        a, b = p.split("{q}")
        if text.startswith(a) and text.endswith(b) and len(text) > len(a) + len(b):
            return name
def model():
    try:
        return open(d + "/model").read()
    except FileNotFoundError:
        return "granite-vision-5.0-4b-f16.gguf"
class H(http.server.BaseHTTPRequestHandler):
    def log_req(self):  # one line per request: method, path, the Authorization header ("-" if none)
        open(d + "/reqs", "a").write("%s %s %s\n" % (self.command, self.path, self.headers.get("Authorization") or "-"))
    def do_GET(self):
        self.log_req()
        if os.path.exists(d + "/redirect"):  # a server that sends the client elsewhere
            self.send_response(302); self.send_header("Location", "http://127.0.0.1:%d/leak" % s.server_port)
            self.send_header("Content-Length", "0"); self.end_headers(); return
        out = json.dumps({"object": "list", "data": [{"id": model(), "object": "model"}]}).encode()
        self.send_response(200 if self.path == "/v1/models" else 404); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    def do_POST(self):
        self.log_req()
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            assert self.path == "/v1/chat/completions", self.path
            assert body["temperature"] == 0 and body["max_tokens"] == 64, body
            msgs = body["messages"]
            assert len(msgs) == 1 and msgs[0]["role"] == "user", "no system message"
            img, txt = msgs[0]["content"]
            assert img["type"] == "image_url" and img["image_url"]["url"].startswith("data:image/png;base64,"), "image first"
            assert txt["type"] == "text" and profile_of(txt["text"]), txt
            qwen = profile_of(txt["text"]) == "qwen"
            assert body.get("chat_template_kwargs") == ({"enable_thinking": False} if qwen else None), body.get("chat_template_kwargs")
            open(d + "/asked", "a").write(("qwen" if qwen else "granite") + "\n")
        except AssertionError as e:
            open(d + "/bad", "a").write(repr(e) + "\n")
        # size of the PNG sent (IHDR), one line per request: the --zoom pass must send full size
        png = base64.b64decode(img["image_url"]["url"].split(",", 1)[1])
        open(d + "/sizes", "a").write("%d %d\n" % struct.unpack(">II", png[16:24]))
        open(d + "/last.png", "wb").write(png)
        # replies: next line of $t/queue if any (--zoom asks twice), else $t/reply
        try:
            q = open(d + "/queue").read().split("\n")
        except FileNotFoundError:
            q = [""]
        if q[0]:
            text = q[0]
            open(d + "/queue", "w").write("\n".join(q[1:]))
        else:
            text = open(d + "/reply").read()
        out = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    def log_message(self, *a): pass
s = http.server.HTTPServer((bind, 0), H)
open(d + "/port", "w").write(str(s.server_port))
s.serve_forever()
PY
python3 "$t/stub.py" "$t" &
spid=$!
for _ in $(seq 50); do [ -s "$t/port" ] && break; sleep 0.1; done
[ -s "$t/port" ] || fail "stub server did not start"
stub=http://127.0.0.1:$(cat "$t/port")

# gc IMAGE REPLY [extra args]: one dry run against the stub, JSON on stdout. The binary runs
# directly (GRAVITY_CLICK_DIRECT); the `open` path has its own tests below
# --no-zoom unless the extra args start with --zoom (zoom is the default; the --zoom tests ask twice)
gc() {
    img=$1 reply=$2
    shift 2
    if [ "${1:-}" = --zoom ]; then shift; else set -- --no-zoom "$@"; fi
    printf '%s' "$reply" >"$t/reply"
    GRAVITY_CLICK_DIRECT=1 "$t/pkg/bin/gravity" click --dry-run --image "$t/$img.png" --scale 2 --url "$stub" "$@" "the OK button" </dev/null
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
GRAVITY_CLICK_DIRECT=1 "$t/pkg/bin/gravity" click --dry-run --image "$t/wide.png" --url "http://127.0.0.1:$port" x </dev/null 2>"$t/err" || rc=$?
[ "$rc" = 2 ] && grep -q 'no server at' "$t/err" || fail "no server: rc $rc $(cat "$t/err")"
ok

# --- the real path: gravity click launches the app with `open` (no GRAVITY_CLICK_DIRECT) ---
# dry run: the JSON comes back on stdout, exit 0
printf '%s' '[400, 400, 600, 600]' >"$t/reply"
rc=0
out=$("$t/pkg/bin/gravity" click --dry-run --image "$t/wide.png" --scale 2 --url "$stub" "the OK button" </dev/null 2>"$t/err") || rc=$?
[ "$rc" = 0 ] && [ ! -s "$t/err" ] && python3 - "$out" <<'PY' || fail "open path dry run: rc $rc out '$out' err $(cat "$t/err")"
import json, sys
assert json.loads(sys.argv[1])["point"] == [756, 491]
PY
ok
# a reply without a box: exit 4 passed through, the reply on stdout, the message on stderr
printf '%s' '(500, 500)' >"$t/reply"
rc=0
out=$("$t/pkg/bin/gravity" click --dry-run --image "$t/wide.png" --url "$stub" "the OK button" </dev/null 2>"$t/err") || rc=$?
[ "$rc" = 4 ] && [ "$out" = '(500, 500)' ] && grep -q 'no box' "$t/err" || fail "open path no box: rc $rc out '$out' $(cat "$t/err")"
ok
# no server: exit 2 passed through
rc=0
"$t/pkg/bin/gravity" click --dry-run --image "$t/wide.png" --url "http://127.0.0.1:$port" x </dev/null 2>"$t/err" || rc=$?
[ "$rc" = 2 ] && grep -q 'no server at' "$t/err" || fail "open path no server: rc $rc $(cat "$t/err")"
ok

# --result: the exit code lands in the file on every path
printf '%s' '[400, 400, 600, 600]' >"$t/reply"
"$bin" --dry-run --image "$t/wide.png" --scale 2 --url "$stub" --result "$t/rc0" x >/dev/null
[ "$(cat "$t/rc0")" = 0 ] || fail "--result 0: $(cat "$t/rc0")"
ok
printf '%s' 'none' >"$t/reply"
rc=0
"$bin" --dry-run --image "$t/wide.png" --url "$stub" --result "$t/rc4" x >/dev/null 2>&1 || rc=$?
[ "$rc" = 4 ] && [ "$(cat "$t/rc4")" = 4 ] || fail "--result 4: rc $rc $(cat "$t/rc4")"
ok
"$bin" --result "$t/rc2" --bogus >/dev/null 2>&1 || :
[ "$(cat "$t/rc2")" = 2 ] || fail "--result 2"
ok

# stale-dot check: the comparison the Return handler runs before it clicks
"$bin" --compare "$t/square.png" "$t/square.png" | grep -q '"same": true' || fail "--compare same"
ok
"$bin" --compare "$t/square.png" "$t/speck.png" | grep -q '"same": true' || fail "--compare one changed row"
ok
rc=0
"$bin" --compare "$t/square.png" "$t/half.png" | grep -q '"same": false' || fail "--compare half white"
"$bin" --compare "$t/square.png" "$t/half.png" >/dev/null || rc=$?
[ "$rc" = 1 ] || fail "--compare changed: rc $rc"
ok
# in the Return handler the check sits between the permission check and the click
awk '/func screenChanged/ { next } /screenChanged\(\)/ { s = NR } /^        click\(at: point\)/ { c = NR } END { exit !(s && c == s + 1) }' \
    "$here/gravity-click/main.swift" || fail "stale-dot check not right before click(at:)"
ok

# --zoom: second pass on a 0.33 crop around the first answer, upscaled to the full size.
# wide 3024x1964, first [400,400,600,600] -> px (1512, 982); crop 998x648 at (1013, 658)
zoom() {  # FIRST SECOND KEY WANT [IMAGE]
    printf '%s\n%s\n' "$1" "$2" >"$t/queue"
    : >"$t/sizes"
    out=$(gc "${5:-wide}" unused --zoom) || fail "--zoom $1 / $2: exit $?"
    python3 - "$out" "$3" "$4" <<'PY' || fail "--zoom $1 / $2: $3 got $out, want $4"
import json, sys
j = json.loads(sys.argv[1])
v = j
for k in sys.argv[2].split("."):
    v = v[k]
sys.exit(v != json.loads(sys.argv[3]))
PY
    [ "${5:-wide}" != wide ] || [ "$(cat "$t/sizes")" = "3024 1964
3024 1964" ] || fail "--zoom sent sizes $(cat "$t/sizes")"
    ok
}
zoom '[400, 400, 600, 600]' '[0, 0, 0, 0]' zoom.crop '[1013, 658, 998, 648]'
zoom '[400, 400, 600, 600]' '[0, 0, 0, 0]' image_px '[1013, 658]'
zoom '[400, 400, 600, 600]' '[500, 500, 500, 500]' image_px '[1512, 982]'
zoom '[0, 0, 0, 0]' '[1000, 1000, 1000, 1000]' image_px '[998, 648]'  # crop clamped to the corner
zoom '[1000, 1000, 1000, 1000]' '[0, 0, 0, 0]' zoom.crop '[2026, 1316, 998, 648]'
zoom '[400, 400, 600, 600]' 'no box here' image_px '[1512, 982]'  # second pass unparsed: first answer
zoom '[400, 400, 600, 600]' '[0, 0, 0, 0]' point '[506.5, 329]'
# tall 1000x2000, first centre (500, 900): crop centred on the plain point (500, 1800), clamped to
# y0 1340 (reference behaviour); the tall169 point (500, 1600) stays the fallback
zoom '[450, 850, 550, 950]' '[0, 0, 0, 0]' zoom.crop '[335, 1340, 330, 660]' tall
zoom '[450, 850, 550, 950]' 'no box here' image_px '[500, 1600]' tall
# --zoom upscale is bit-equal to PIL crop(rect).resize((W, H), LANCZOS) (Research's reference).
# Needs Pillow; skipped without it. Noise images, wide and tall, plus one with alpha.
if python3 -c 'import PIL' 2>/dev/null; then
    # noisep: Display P3 profile like real screenshots (pixels must pass through unconverted)
    for spec in "noisew 1200 780 RGB [400,400,600,600]" "noiset 600 1100 RGB [100,850,300,950]" "noisea 900 700 RGBA [0,0,10,10]" "noisep 3024 1964 RGBA [400,400,600,600]"; do
        set -- $spec
        python3 - "$t/$1.png" "$2" "$3" "$4" <<'PY'
import random, sys
from PIL import Image
f, w, h, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
r = random.Random(f)
im = Image.frombytes(mode, (w, h), r.randbytes(w * h * len(mode)))
icc = "/System/Library/ColorSync/Profiles/Display P3.icc"
im.save(f, icc_profile=open(icc, "rb").read()) if f.endswith("noisep.png") else im.save(f)
PY
        printf '%s\n%s\n' "$5" '[0, 0, 0, 0]' >"$t/queue"
        out=$(GRAVITY_CLICK_ZOOM_DUMP="$t/$1.z.png" gc "$1" unused --zoom) || fail "--zoom $1"
        python3 - "$t/$1.png" "$t/$1.z.png" "$out" <<'PY' || fail "--zoom $1 not bit-equal to PIL LANCZOS"
import json, sys
from PIL import Image
src, dump, out = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
x0, y0, cw, ch = (int(v) for v in out["zoom"]["crop"])
im = Image.open(src).convert("RGB")
ref = im.crop((x0, y0, x0 + cw, y0 + ch)).resize(im.size, Image.LANCZOS)
got = Image.open(dump).convert("RGB")
d = max(abs(a - b) for a, b in zip(ref.tobytes(), got.tobytes()))
print(f"{src.rsplit('/', 1)[1]}: max diff {d}", file=sys.stderr)
sys.exit(got.size != ref.size or d != 0)
PY
        ok
    done
else
    echo "Pillow missing: --zoom LANCZOS bit-equality check skipped"
fi

# qwen profile (Research GB1b): picked from the server's model name, point (x, y), no tall169 rule,
# thinking off, zoom on; --preset precise = a50u 0.5 crop, screenshots over 3200 px scaled down to 3200
printf 'qwen3.5-4b-f16.gguf' >"$t/model"
qw() {  # IMAGE REPLY KEY WANT [extra args]: one qwen dry run, --no-zoom unless the extra args start with --zoom
    img=$1 reply=$2 key=$3 want=$4
    shift 4
    if [ "${1:-}" = --zoom ]; then shift; else set -- --no-zoom "$@"; fi
    printf '%s' "$reply" >"$t/reply"
    : >"$t/sizes"; : >"$t/asked"
    out=$(GRAVITY_CLICK_DIRECT=1 "$t/pkg/bin/gravity" click --dry-run --image "$t/$img.png" --scale 2 --url "$stub" "$@" "the OK button" </dev/null) ||
        fail "qwen $img '$reply': exit $?"
    python3 - "$out" "$key" "$want" <<'PY' || fail "qwen $img '$reply' $key: got $out, want $want"
import json, sys
v = json.loads(sys.argv[1])
for k in sys.argv[2].split("."):
    v = v[k]
sys.exit(v != json.loads(sys.argv[3]))
PY
    ok
}
qw wide '(500, 250)' profile '"qwen"'
qw wide '(500, 250)' image_px '[1512, 491]'
qw wide '(500, 250)' point '[756, 245.5]'
qw wide '(500, 250)' zoom 'null'  # with --no-zoom (qw's default)
[ "$(cat "$t/asked")" = qwen ] || fail "qwen: asked $(cat "$t/asked")"
ok
qw tall '(500, 900)' image_px '[500, 1800]'  # no tall169 rule for qwen
qw wide '<think>1, 2, 3, 4</think>(500, 250)' image_px '[1512, 491]'
python3 - "$t" <<'PY'
import struct, sys, zlib
chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
open(sys.argv[1] + "/huge.png", "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4000, 2000, 8, 0, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress((b"\0" + b"\x80" * 4000) * 2000)) + chunk(b"IEND", b""))
PY
qw huge '(500, 500)' image_px '[2000, 1000]' --preset precise  # answer of the 3200x1600 image, mapped onto 4000x2000
[ "$(cat "$t/sizes")" = "3200 1600" ] || fail "qwen sent $(cat "$t/sizes"), want 3200 1600"
ok
# 6400x3201: 3201 * 0.5 = 1600.5 rounds half to even like Python's round() -> 1600
python3 - "$t" <<'PY'
import struct, sys, zlib
chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
open(sys.argv[1] + "/half.even.png", "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 6400, 3201, 8, 0, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress((b"\0" + b"\x80" * 6400) * 3201)) + chunk(b"IEND", b""))
PY
qw half.even '(500, 500)' image_px '[3200, 1600.5]' --preset precise
[ "$(cat "$t/sizes")" = "3200 1600" ] || fail "qwen half-even: sent $(cat "$t/sizes"), want 3200 1600"
ok
# zoom is the qwen default: two requests; 0.5 crop around the plain pass-1 point (1512, 491) -> (756, 0)
printf '%s\n%s\n' '(500, 250)' '(0, 0)' >"$t/queue"
qw wide unused zoom.crop '[756, 0, 1512, 982]' --zoom --preset precise
[ "$(wc -l <"$t/sizes")" -eq 2 ] || fail "qwen zoom: $(wc -l <"$t/sizes") requests"
ok
printf '%s\n%s\n' '(500, 250)' '(500, 500)' >"$t/queue"
qw wide unused image_px '[1512, 491]' --zoom --preset precise
printf '%s\n%s\n' '(500, 250)' 'no point' >"$t/queue"
qw wide unused image_px '[1512, 491]' --zoom --preset precise  # pass 2 unparsed: pass-1 point
printf '%s\n%s\n' '(500, 500)' '(0, 0)' >"$t/queue"
qw huge unused zoom.crop '[1000, 500, 2000, 1000]' --zoom --preset precise
[ "$(cat "$t/sizes")" = "3200 1600
3200 1600" ] || fail "qwen zoom on 4000x2000 sent $(cat "$t/sizes")"
ok
: >"$t/sizes"
printf '%s' '(500, 250)' >"$t/reply"
GRAVITY_CLICK_DIRECT=1 "$t/pkg/bin/gravity" click --dry-run --image "$t/wide.png" --url "$stub" "the OK button" </dev/null >/dev/null ||
    fail "qwen default run"
[ "$(wc -l <"$t/sizes")" -eq 2 ] || fail "qwen: zoom not on by default ($(wc -l <"$t/sizes") requests)"
ok
qw wide '[400, 400, 600, 600]' profile '"granite"' --profile granite --no-zoom
[ "$(cat "$t/asked")" = granite ] || fail "--profile granite on a qwen server asked $(cat "$t/asked")"
ok
printf '%s' 'I cannot see it' >"$t/reply"
rc=0
GRAVITY_CLICK_DIRECT=1 "$t/pkg/bin/gravity" click --dry-run --image "$t/wide.png" --url "$stub" "the OK button" </dev/null >/dev/null 2>"$t/err" || rc=$?
[ "$rc" = 4 ] && grep -q 'no point (x, y)' "$t/err" || fail "qwen no point: rc $rc $(cat "$t/err")"
ok
# Pillow bit-equality on the qwen path (skipped without Pillow): pass 1 = resize to the 3200 cap;
# zoom image = crop resized once, straight to the cap (Research's gb1b.py)
if python3 -c 'import PIL' 2>/dev/null; then
    python3 -c 'import random, sys; from PIL import Image; r = random.Random(7); Image.frombytes("RGB", (3600, 2000), r.randbytes(3600 * 2000 * 3)).save(sys.argv[1])' "$t/qnoise.png"
    printf '%s' '(300, 700)' >"$t/reply"
    out=$(GRAVITY_CLICK_DIRECT=1 GRAVITY_CLICK_ZOOM_DUMP="$t/qnoise.z.png" "$t/pkg/bin/gravity" click --preset precise --dry-run --image "$t/qnoise.png" --url "$stub" "the OK button" </dev/null) ||
        fail "qwen noise run"
    cp "$t/last.png" "$t/qnoise.z.sent.png"
    GRAVITY_CLICK_DIRECT=1 "$t/pkg/bin/gravity" click --preset precise --no-zoom --dry-run --image "$t/qnoise.png" --url "$stub" "the OK button" </dev/null >/dev/null ||
        fail "qwen noise --no-zoom run"
    python3 - "$t" "$out" <<'PY' || fail "qwen path not bit-equal to PIL"
import json, sys
from PIL import Image
t, out = sys.argv[1], json.loads(sys.argv[2])
im = Image.open(t + "/qnoise.png").convert("RGB")
cap = (3200, round(2000 * 3200 / 3600))
x0, y0, cw, ch = (int(v) for v in out["zoom"]["crop"])
want = {
    "pass 1": (im.resize(cap, Image.LANCZOS), t + "/last.png"),
    "zoom": (im.crop((x0, y0, x0 + cw, y0 + ch)).resize(cap, Image.LANCZOS), t + "/qnoise.z.png"),
    "zoom sent": (None, t + "/qnoise.z.sent.png"),
}
want["zoom sent"] = (want["zoom"][0], want["zoom sent"][1])
bad = 0
for k, (ref, f) in want.items():
    got = Image.open(f).convert("RGB")
    d = max(abs(a - b) for a, b in zip(ref.tobytes(), got.tobytes())) if got.size == ref.size else -1
    print(f"qwen {k}: size {got.size} max diff {d}", file=sys.stderr)
    bad |= d != 0
sys.exit(bad)
PY
    ok
else
    echo "Pillow missing: qwen LANCZOS bit-equality check skipped"
fi
# --preset fast (Research GB1d c1280+n1024): pass 1 capped at 1280 px, then a 1024 px native crop
# around the plain pass-1 point (1512, 491): origin truncated, (488, -21) clamped to (1000, 0)
printf '%s\n%s\n' '(500, 250)' '(500, 500)' >"$t/queue"
qw wide unused zoom.crop '[1000, 0, 1024, 1024]' --zoom --preset fast
[ "$(cat "$t/sizes")" = "1280 831
1024 1024" ] || fail "fast preset sent $(cat "$t/sizes")"
ok
printf '%s\n%s\n' '(500, 250)' '(500, 500)' >"$t/queue"
qw wide unused image_px '[1512, 512]' --zoom --preset fast
printf '%s\n%s\n' '(500, 250)' '(500, 500)' >"$t/queue"
qw wide unused preset '"fast"' --zoom --preset fast
qw wide '(500, 250)' preset '"fast"'  # fast is the qwen default
# --preset balanced (Research GB1e c1920.r512x2): pass 1 capped at 1920 px, then a 512 px crop of the
# full screenshot around (1512, 491), origin (1256, 235), magnified 2x to 1024 px
printf '%s\n%s\n' '(500, 250)' '(0, 0)' >"$t/queue"
qw wide unused zoom.crop '[1256, 235, 512, 512]' --zoom --preset balanced
[ "$(cat "$t/sizes")" = "1920 1247
1024 1024" ] || fail "balanced preset sent $(cat "$t/sizes")"
ok
printf '%s\n%s\n' '(500, 250)' '(0, 0)' >"$t/queue"
qw wide unused image_px '[1256, 235]' --zoom --preset balanced
printf '%s\n%s\n' '(500, 250)' '(500, 500)' >"$t/queue"
qw wide unused image_px '[1512, 491]' --zoom --preset balanced
if python3 -c 'import PIL' 2>/dev/null; then
    printf '%s' '(300, 700)' >"$t/reply"
    out=$(GRAVITY_CLICK_DIRECT=1 GRAVITY_CLICK_ZOOM_DUMP="$t/bal.z.png" "$t/pkg/bin/gravity" click --preset balanced --dry-run --image "$t/qnoise.png" --url "$stub" "the OK button" </dev/null) ||
        fail "balanced noise run"
    GRAVITY_CLICK_DIRECT=1 "$t/pkg/bin/gravity" click --preset balanced --no-zoom --dry-run --image "$t/qnoise.png" --url "$stub" "the OK button" </dev/null >/dev/null ||
        fail "balanced noise --no-zoom run"
    python3 - "$t" "$out" <<'PY' || fail "balanced preset not bit-equal to PIL"
import json, sys
from PIL import Image
t, out = sys.argv[1], json.loads(sys.argv[2])
im = Image.open(t + "/qnoise.png").convert("RGB")
x0, y0, cw, ch = (int(v) for v in out["zoom"]["crop"])
bad = 0
for k, ref, f in [("pass 1", im.resize((1920, round(2000 * 1920 / 3600)), Image.LANCZOS), t + "/last.png"),
                  ("crop x2", im.crop((x0, y0, x0 + cw, y0 + ch)).resize((cw * 2, ch * 2), Image.LANCZOS), t + "/bal.z.png")]:
    got = Image.open(f).convert("RGB")
    d = max(abs(a - b) for a, b in zip(ref.tobytes(), got.tobytes())) if got.size == ref.size else -1
    print(f"balanced {k}: size {got.size} max diff {d}", file=sys.stderr)
    bad |= d != 0
sys.exit(bad)
PY
    ok
fi
if python3 -c 'import PIL' 2>/dev/null; then
    # pass 1 = PIL resize to the 1280 cap; pass 2 = the crop's own pixels
    printf '%s' '(300, 700)' >"$t/reply"
    out=$(GRAVITY_CLICK_DIRECT=1 GRAVITY_CLICK_ZOOM_DUMP="$t/fast.z.png" "$t/pkg/bin/gravity" click --preset fast --dry-run --image "$t/qnoise.png" --url "$stub" "the OK button" </dev/null) ||
        fail "fast noise run"
    GRAVITY_CLICK_DIRECT=1 "$t/pkg/bin/gravity" click --preset fast --no-zoom --dry-run --image "$t/qnoise.png" --url "$stub" "the OK button" </dev/null >/dev/null ||
        fail "fast noise --no-zoom run"
    python3 - "$t" "$out" <<'PY' || fail "fast preset not bit-equal to PIL"
import json, sys
from PIL import Image
t, out = sys.argv[1], json.loads(sys.argv[2])
im = Image.open(t + "/qnoise.png").convert("RGB")
x0, y0, cw, ch = (int(v) for v in out["zoom"]["crop"])
bad = 0
for k, ref, f in [("pass 1", im.resize((1280, round(2000 * 1280 / 3600)), Image.LANCZOS), t + "/last.png"),
                  ("native crop", im.crop((x0, y0, x0 + cw, y0 + ch)), t + "/fast.z.png")]:
    got = Image.open(f).convert("RGB")
    d = max(abs(a - b) for a, b in zip(ref.tobytes(), got.tobytes())) if got.size == ref.size else -1
    print(f"fast {k}: size {got.size} max diff {d}", file=sys.stderr)
    bad |= d != 0
sys.exit(bad)
PY
    ok
fi
for args in "--profile granite --preset fast" "--profile granite --preset balanced" "--profile granite --preset precise" "--preset turbo"; do
    rc=0
    # shellcheck disable=SC2086
    "$bin" $args --dry-run --image "$t/wide.png" --url "$stub" x >/dev/null 2>&1 || rc=$?
    [ "$rc" = 2 ] || fail "'$args': rc $rc"
    ok
done
rc=0
"$bin" --profile llama x >/dev/null 2>&1 || rc=$?
[ "$rc" = 2 ] || fail "--profile llama: rc $rc"
ok
rm "$t/model"

# --no-zoom: one request, "zoom": null
: >"$t/sizes"
out=$(gc wide '[400, 400, 600, 600]')
[ "$(wc -l <"$t/sizes")" -eq 1 ] && python3 -c 'import json,sys; sys.exit(json.loads(sys.argv[1])["zoom"] is not None)' "$out" || fail "--no-zoom: $out"
ok

# usage errors: exit 2 (all before any screen or click code)
for args in "--bogus x" "--dry-run" "--dry-run a b" "--url" "--show 0 x"; do
    rc=0
    # shellcheck disable=SC2086
    "$t/pkg/bin/gravity" click $args </dev/null 2>/dev/null || rc=$?
    [ "$rc" = 2 ] || fail "'$args': rc $rc"
    ok
done

# an error that is not "cannot connect" is not reported as "no server": exit 2, 'request to ... failed'
rc=0
GRAVITY_CLICK_DIRECT=1 "$t/pkg/bin/gravity" click --dry-run --image "$t/wide.png" --url "foo://127.0.0.1" x </dev/null 2>"$t/err" || rc=$?
[ "$rc" = 2 ] && grep -q 'request to foo://127.0.0.1 failed' "$t/err" && ! grep -q 'no server' "$t/err" || fail "other URL error: rc $rc $(cat "$t/err")"
ok

# --help through the wrapper and directly
"$t/pkg/bin/gravity" click --help | grep -q '^usage: gravity click' || fail "wrapper --help"
ok
"$bin" --help | grep -q 'Gravity Click' || fail "--help"
ok

# --- server, API key, remote consent ---
# no screenshot of this Mac leaves it for a server the user did not allow; the key goes with the screenshot
printf '%s' '[400, 400, 600, 600]' >"$t/reply"
sv() {  # ARGS: dry run through the binary directly (no wrapper), JSON on stdout
    GRAVITY_CLICK_DIRECT=1 "$t/pkg/bin/gravity" click --dry-run --no-zoom --image "$t/wide.png" --scale 2 "$@" "the OK button" </dev/null
}
want_auth() {  # AUTH: the stub logged at least GET + POST, all with this Authorization header
    awk -v w="$1" '{ sub(/^[A-Z]+ [^ ]+ /, ""); if ($0 != w) bad = 1 } END { exit bad || NR < 2 }' "$t/reqs" ||
        fail "Authorization: wanted '$1', stub saw: $(cat "$t/reqs")"
    ok
}
: >"$t/reqs"; sv --url "$stub" --api-key K1 >/dev/null; want_auth "Bearer K1"
: >"$t/reqs"; GRAVITY_API_KEY=K2 sv --url "$stub" >/dev/null; want_auth "Bearer K2"
: >"$t/reqs"; GRAVITY_API_KEY=K2 sv --url "$stub" --api-key K1 >/dev/null; want_auth "Bearer K1"  # flag beats env
: >"$t/reqs"; sv --url "$stub" >/dev/null; want_auth "-"
: >"$t/reqs"; GRAVITY_API_KEY= sv --url "$stub" >/dev/null; want_auth "-"  # empty env = unset
# --server is --url; GRAVITY_BASE_URL when no flag; a flag beats it; trailing / and /v1 are dropped
want=$(sv --url "$stub")
[ "$(sv --server "$stub")" = "$want" ] || fail "--server differs from --url"
[ "$(GRAVITY_BASE_URL=$stub sv)" = "$want" ] || fail "GRAVITY_BASE_URL not used"
[ "$(GRAVITY_BASE_URL=http://127.0.0.1:1 sv --server "$stub")" = "$want" ] || fail "--server did not beat GRAVITY_BASE_URL"
for u in "$stub/" "$stub/v1" "$stub/v1/" "$stub//v1//"; do
    [ "$(sv --server "$u")" = "$want" ] || fail "--server '$u' not normalised"
    [ "$(GRAVITY_BASE_URL=$u sv)" = "$want" ] || fail "GRAVITY_BASE_URL '$u' not normalised"
done
ok
# the real path (`open`) starts the app with a fresh environment: the wrapper hands the env on
: >"$t/reqs"
GRAVITY_API_KEY=K3 GRAVITY_BASE_URL=$stub "$t/pkg/bin/gravity" click --dry-run --image "$t/wide.png" "the OK button" </dev/null >/dev/null ||
    fail "open path with env"
want_auth "Bearer K3"
# a redirect must not take the screenshot or the key to another host: not followed
touch "$t/redirect"; : >"$t/reqs"
rc=0
sv --url "$stub" --api-key K1 >/dev/null 2>"$t/err" || rc=$?
rm "$t/redirect"
[ "$rc" = 2 ] && grep -q 'HTTP 302' "$t/err" && ! grep -q /leak "$t/reqs" || fail "redirect: rc $rc $(cat "$t/err") $(cat "$t/reqs")"
ok
# --help and --compare never ask
GRAVITY_BASE_URL=http://203.0.113.5 "$t/pkg/bin/gravity" click --help </dev/null | grep -q '^usage: gravity click' || fail "--help with a remote server"
ok
GRAVITY_BASE_URL=http://203.0.113.5 "$t/pkg/bin/gravity" click --compare "$t/square.png" "$t/square.png" </dev/null >/dev/null 2>&1 || fail "--compare with a remote server"
ok
# loopback never asks and never touches the settings folder (every loopback run above went through here)
[ ! -e "$GRAVITY_CONFIG_DIR" ] || fail "loopback runs created $GRAVITY_CONFIG_DIR"
for u in http://127.0.0.1:1 http://localhost:1 "http://[::1]:1"; do
    rc=0
    "$t/pkg/bin/gravity" click --dry-run --image "$t/wide.png" --server "$u" x </dev/null 2>"$t/err" || rc=$?
    [ "$rc" = 2 ] && grep -q 'no server at' "$t/err" && ! grep -q 'Type yes' "$t/err" || fail "$u: rc $rc $(cat "$t/err")"
done
[ ! -e "$GRAVITY_CONFIG_DIR" ] || fail "loopback runs created $GRAVITY_CONFIG_DIR"
ok

# A server that is not this machine: the stub listens on the LAN address of this Mac.
lan=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || :)
if [ -n "$lan" ]; then
    mkdir "$t/r"
    printf '%s' '[400, 400, 600, 600]' >"$t/r/reply"
    python3 "$t/stub.py" "$t/r" "$lan" &
    rpid=$!
    for _ in $(seq 50); do [ -s "$t/r/port" ] && break; sleep 0.1; done
    [ -s "$t/r/port" ] && curl -sS -m 3 -o /dev/null "http://$lan:$(cat "$t/r/port")/v1/models" || lan=
fi
if [ -z "$lan" ]; then
    echo "SKIP: no non-loopback address (ipconfig getifaddr en0/en1) or the stub is not reachable on it; 12 remote checks skipped"
    skipped=12
else
    remote=http://$lan:$(cat "$t/r/port")
    rgc() {  # ARGS: wrapper (the `open` path) dry run against the remote stub
        "$t/pkg/bin/gravity" click --dry-run --image "$t/wide.png" --scale 2 "$@" "the OK button"
    }
    : >"$t/r/reqs"
    # 1. the app alone, no consent: exit 2, nothing sent (also with --image: the image leaves too)
    rc=0
    "$bin" --dry-run --image "$t/wide.png" --server "$remote" x </dev/null 2>"$t/err" || rc=$?
    [ "$rc" = 2 ] && grep -qF "screenshots would go to $remote; run gravity click once in a terminal to allow it (or add it to $GRAVITY_CONFIG_DIR/remote-hosts)" "$t/err" ||
        fail "app without consent: rc $rc $(cat "$t/err")"
    [ ! -s "$t/r/reqs" ] || fail "app without consent sent: $(cat "$t/r/reqs")"
    ok
    # 2. wrapper, answer other than yes / EOF: exit 1, nothing sent, nothing remembered
    for ans in no YES "yes please" ""; do
        rc=0
        printf '%s\n' "$ans" | rgc --server "$remote" >/dev/null 2>"$t/err" || rc=$?
        [ "$rc" = 1 ] && grep -q 'not allowed; nothing sent' "$t/err" || fail "answer '$ans': rc $rc $(cat "$t/err")"
    done
    rc=0
    rgc --server "$remote" </dev/null >/dev/null 2>"$t/err" || rc=$?
    [ "$rc" = 1 ] && grep -q 'not allowed; nothing sent' "$t/err" || fail "no terminal: rc $rc $(cat "$t/err")"
    [ ! -s "$t/r/reqs" ] && [ ! -e "$GRAVITY_CONFIG_DIR" ] || fail "declined, but sent or remembered: $(cat "$t/r/reqs")"
    ok
    # 3. yes: the exact prompt, the entry (file 600, folder 700), and the run goes on
    rc=0
    out=$(echo yes | rgc --server "$remote" 2>"$t/err") || rc=$?
    [ "$rc" = 0 ] && [ -s "$t/r/reqs" ] || fail "answer yes: rc $rc $(cat "$t/err")"
    [ "$(cat "$t/err")" = "gravity click sends a screenshot of your screen to $remote on every run.
Type yes to allow this server (remembered in $GRAVITY_CONFIG_DIR/remote-hosts):" ] || fail "prompt text: $(cat "$t/err")"
    [ "$(cat "$GRAVITY_CONFIG_DIR/remote-hosts")" = "$remote" ] || fail "entry: $(cat "$GRAVITY_CONFIG_DIR/remote-hosts")"
    [ "$(stat -f %Lp "$GRAVITY_CONFIG_DIR/remote-hosts")" = 600 ] && [ "$(stat -f %Lp "$GRAVITY_CONFIG_DIR")" = 700 ] || fail "modes"
    ok
    # 4. with the entry: no prompt, also for spellings of the same server; the app alone runs too
    for u in "$remote" "$remote/" "$remote/v1" "HTTP://$lan:${remote##*:}" "http://user@$lan:${remote##*:}"; do
        rc=0
        rgc --server "$u" </dev/null >/dev/null 2>"$t/err" || rc=$?
        [ "$rc" = 0 ] && ! grep -q 'Type yes' "$t/err" || fail "$u with entry: rc $rc $(cat "$t/err")"
    done
    "$bin" --dry-run --image "$t/wide.png" --server "$remote" x </dev/null >/dev/null || fail "app with entry"
    [ "$(wc -l <"$GRAVITY_CONFIG_DIR/remote-hosts")" -eq 1 ] || fail "entry written twice"
    ok
    # 5. a consent is for one scheme://host:port
    rc=0
    rgc --server "http://$lan:1" </dev/null >/dev/null 2>"$t/err" || rc=$?
    [ "$rc" = 1 ] && grep -q 'Type yes' "$t/err" || fail "other port: rc $rc $(cat "$t/err")"
    rc=0
    "$bin" --dry-run --image "$t/wide.png" --server "https://$lan:${remote##*:}" x </dev/null 2>"$t/err" || rc=$?
    [ "$rc" = 2 ] && grep -q 'screenshots would go to https://' "$t/err" || fail "other scheme: rc $rc $(cat "$t/err")"
    ok
    # 6. GRAVITY_BASE_URL decides too; the key travels, and plain http with a key is called out
    : >"$t/r/reqs"
    GRAVITY_BASE_URL=$remote GRAVITY_API_KEY=K4 rgc </dev/null >/dev/null 2>"$t/err" || fail "remote via env: $(cat "$t/err")"
    cp "$t/r/reqs" "$t/reqs"
    want_auth "Bearer K4"
    grep -q 'plain http' "$t/err" || fail "no plain http warning: $(cat "$t/err")"
    ok
    rgc --server "$remote" </dev/null >/dev/null 2>"$t/err" || fail "remote without key"
    ! grep -q 'plain http' "$t/err" || fail "plain http warning without a key"
    ok
    GRAVITY_BASE_URL=http://203.0.113.5:9 rgc --server "$remote" </dev/null >/dev/null 2>"$t/err" || fail "--server vs env: $(cat "$t/err")"
    ok
fi

# the overlay path (--show) never clicks: with --image it needs no permission and exits by itself.
# Opt-in only because it flashes a red dot on the screen: SHOW=1 bash scripts/test-gravity-click.sh
if [ -n "${SHOW:-}" ]; then
    printf '[400, 400, 600, 600]' >"$t/reply"
    s=$(date +%s)
    "$t/pkg/bin/gravity" click --image "$t/wide.png" --scale 2 --show 3 --url "$stub" "the OK button" </dev/null >/dev/null
    [ $(($(date +%s) - s)) -ge 3 ] || fail "--show returned early"
    ok

    # wrapper gone (its temp folder removed, as on Ctrl-C): the app quits within 2 s, long before --show 30 ends
    mkdir "$t/gone"
    "$bin" --image "$t/wide.png" --scale 2 --show 30 --url "$stub" --result "$t/gone/rc" "the OK button" >/dev/null &
    gpid=$!
    sleep 1
    rm -rf "$t/gone"
    s=$(date +%s)
    wait "$gpid" || [ $? = 1 ]
    [ $(($(date +%s) - s)) -le 2 ] || fail "app kept running after its result folder was removed"
    ok
fi

[ ! -e "$t/bad" ] || fail "bad requests: $(cat "$t/bad")"
echo "gravity click: $pass/$pass passed ($skipped skipped)"
