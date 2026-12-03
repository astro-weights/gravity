#!/bin/sh
# Offline test of `gravity run` (scripts/gravity): a fake Hugging Face tree served as file://,
# a two-row catalog of tiny files, and a stub llama-server that records its arguments.
#   sh scripts/test-gravity-run.sh
set -eu
src=$(cd "$(dirname "$0")" && pwd)/gravity
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
pass=0

fail() {
    echo "FAIL: $*" >&2
    exit 1
}
ok() {
    pass=$((pass + 1))
}
sha() {
    if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1"; else sha256sum "$1"; fi | cut -d ' ' -f 1
}

# package layout: bin/gravity + libexec/gravity/llama-server (stub)
mkdir -p "$t/pkg/bin" "$t/pkg/libexec/gravity" "$t/hf"
cp "$src" "$t/pkg/bin/gravity"
cat >"$t/pkg/libexec/gravity/llama-server" <<'EOF'
#!/bin/sh
printf '%s\n' "$@" >"$ARGS_OUT"
EOF
chmod 755 "$t/pkg/bin/gravity" "$t/pkg/libexec/gravity/llama-server"

# fake HF: <repo>/resolve/<commit>/<file>
put() { # repo commit file content
    mkdir -p "$t/hf/$1/resolve/$2"
    printf '%s' "$4" >"$t/hf/$1/resolve/$2/$3"
}
put org/base-GGUF c1 base.gguf "base model bytes 0123456789"
put me/adapter c2 lora.gguf "adapter bytes"
put org/big-GGUF c3 big.gguf "a longer base file for the resume check, 0123456789abcdef"
put org/vis-GGUF c4 vis.gguf "vision base bytes"
put org/vis-GGUF c4 mmproj-vis.gguf "image projector bytes"
f=$t/hf/org/base-GGUF/resolve/c1/base.gguf
g=$t/hf/me/adapter/resolve/c2/lora.gguf
h=$t/hf/org/big-GGUF/resolve/c3/big.gguf
bs=$(sha "$f")
as=$(sha "$g")
hs=$(sha "$h")
v=$t/hf/org/vis-GGUF/resolve/c4/vis.gguf
m=$t/hf/org/vis-GGUF/resolve/c4/mmproj-vis.gguf
vs=$(sha "$v")
ms=$(sha "$m")
size() { wc -c <"$1" | tr -d ' '; }

tab=$(printf '\t')
{
    echo "name${tab}base_repo${tab}base_commit${tab}base_file${tab}base_bytes${tab}base_sha256${tab}adapter_repo${tab}adapter_commit${tab}adapter_file${tab}adapter_bytes${tab}adapter_sha256${tab}flags${tab}card_url"
    echo "tiny${tab}org/base-GGUF${tab}c1${tab}base.gguf${tab}$(size "$f")${tab}$bs${tab}me/adapter${tab}c2${tab}lora.gguf${tab}$(size "$g")${tab}$as${tab}-ngl 99 -c 8192${tab}https://example.org/tiny"
    echo "bad${tab}org/base-GGUF${tab}c1${tab}base.gguf${tab}$(size "$f")${tab}0000000000000000000000000000000000000000000000000000000000000000${tab}me/adapter${tab}c2${tab}lora.gguf${tab}$(size "$g")${tab}$as${tab}-ngl 99${tab}https://example.org/bad"
    echo "big${tab}org/big-GGUF${tab}c3${tab}big.gguf${tab}$(size "$h")${tab}$hs${tab}me/adapter${tab}c2${tab}lora.gguf${tab}$(size "$g")${tab}$as${tab}-ngl 99${tab}https://example.org/big"
    echo "vis${tab}org/vis-GGUF${tab}c4${tab}vis.gguf${tab}$(size "$v")${tab}$vs${tab}org/vis-GGUF${tab}c4${tab}mmproj-vis.gguf${tab}$(size "$m")${tab}$ms${tab}-ngl 99 --reasoning off${tab}https://example.org/vis"
} >"$t/catalog.tsv"

export GRAVITY_CATALOG="$t/catalog.tsv" GRAVITY_CACHE="$t/cache" HF_ENDPOINT="file://$t/hf" ARGS_OUT="$t/args"
gr() { "$t/pkg/bin/gravity" "$@"; }
has() { grep -qxF -- "$1" "$t/args" || fail "llama-server args lack '$1': $(tr '\n' ' ' <"$t/args")"; }

# --list
gr run --list >"$t/out"
grep -q '^tiny ' "$t/out" && grep -q '^big ' "$t/out" && grep -q 'example.org/tiny' "$t/out" || fail "--list: $(cat "$t/out")"
ok

# unknown name: exit 2 and the list on stderr
rc=0
gr run nope 2>"$t/err" || rc=$?
[ "$rc" = 2 ] && grep -q '^tiny ' "$t/err" || fail "unknown name: rc $rc"
ok

# unknown option before --: exit 2
rc=0
gr run tiny --port 1 2>/dev/null || rc=$?
[ "$rc" = 2 ] || fail "option before --: rc $rc"
ok

# first run downloads both, passes pins and catalog flags, adapter at strength 1
gr run tiny 2>"$t/err"
[ "$(grep -c '^Downloading' "$t/err")" = 2 ] || fail "first run: $(cat "$t/err")"
has --model-sha256 && has "$bs" && has --lora-sha256 && has "$as" && has -ngl && has 99 && has -c && has 8192
has "$t/cache/$bs.gguf" && has "$t/cache/$as.gguf"
grep -qx -- --eval-mode "$t/args" && fail "eval mode without --eval"
grep -q 'strength 1' "$t/err" && grep -q '127.0.0.1:9931' "$t/err" || fail "first run notes: $(cat "$t/err")"
ok

# second run: cached, no download
gr run tiny 2>"$t/err"
grep -q '^Downloading' "$t/err" && fail "second run downloaded again"
ok

# --eval and args after -- pass through; the URL shows --port
gr run tiny --eval -- --port 18000 --alias x 2>"$t/err"
has --eval-mode && has --port && has 18000 && has --alias
grep -q '127.0.0.1:18000' "$t/err" && grep -q 'strength 0 until a request sets it' "$t/err" || fail "--eval notes: $(cat "$t/err")"
ok

# vision row: the second file (mmproj*) is an image projector -> --mmproj, no --lora, no --eval
gr run vis 2>"$t/err"
has --mmproj && has "$t/cache/$ms.gguf" && has --model-sha256 && has "$vs" && has --reasoning && has off
grep -qx -- --lora "$t/args" && fail "vision row passed --lora"
grep -q 'Image projector: mmproj-vis.gguf' "$t/err" || fail "vision notes: $(cat "$t/err")"
ok
# the catalog name is the model id (gravity click reads it); an --alias after -- wins
has --alias && has vis
gr run vis -- --alias mine 2>/dev/null
has mine
[ "$(grep -cx -- --alias "$t/args")" = 1 ] || fail "two --alias: $(tr '\n' ' ' <"$t/args")"
ok
gr run --list | grep -q '^vis .*image projector' || fail "--list kind: $(gr run --list)"
ok
rc=0
gr run vis --eval 2>/dev/null || rc=$?
[ "$rc" != 0 ] || fail "--eval on a vision row ran"
ok

# wrong sha256: exit 1, nothing kept
rm -rf "$t/cache"
rc=0
gr run bad 2>"$t/err" || rc=$?
[ "$rc" = 1 ] && grep -q 'expected 0000' "$t/err" || fail "bad sha: rc $rc $(cat "$t/err")"
[ -e "$t/cache/0000000000000000000000000000000000000000000000000000000000000000.gguf" ] && fail "bad file kept"
ls "$t/cache"/*.part >/dev/null 2>&1 && fail "bad .part kept"
ok

# an interrupted download resumes from the .part
mkdir -p "$t/cache"
head -c 20 "$h" >"$t/cache/$hs.gguf.part"
gr run big 2>"$t/err"
[ "$(sha "$t/cache/$hs.gguf")" = "$hs" ] || fail "resume: wrong file"
[ -e "$t/cache/$hs.gguf.part" ] && fail "resume: .part left"
ok

# default cache: ~/Library/Caches/gravity on macOS, $XDG_CACHE_HOME/gravity elsewhere
if [ "$(uname -s)" = Darwin ]; then want=$t/home/Library/Caches/gravity; else want=$t/xdg/gravity; fi
env -u GRAVITY_CACHE HOME="$t/home" XDG_CACHE_HOME="$t/xdg" "$t/pkg/bin/gravity" run tiny 2>/dev/null
[ -f "$want/$bs.gguf" ] || fail "default cache: no $want/$bs.gguf"
ok

# other commands still dispatch; unknown command exits 2
gr serve --foo
has --foo
rc=0
gr bogus 2>/dev/null || rc=$?
[ "$rc" = 2 ] || fail "bogus: rc $rc"
ok

echo "gravity run: $pass checks passed"
