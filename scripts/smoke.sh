#!/usr/bin/env bash
# Boot the image the way the cluster does. Without a model directory it checks
# what can be checked without the weights: the server starts, /health is 503,
# /v1/status needs the key and names the missing files, errors have the
# {"error": {"reason", "message"}} body. With a model directory (second argument,
# holding buffalo_l/det_10g.onnx and buffalo_l/w600k_r50.onnx) it also proves the
# real thing: a generated picture with no face returns no faces, and, when a
# third argument names a photograph, that it returns at least one 512-float face.
set -euo pipefail
image=${1:?usage: smoke.sh IMAGE [MODEL_DIR [PHOTO]]}
models=${2:-}
photo=${3:-}
name=faces-smoke-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
mount=()
[ -n "$models" ] && mount=(-v "$(cd "$models" && pwd):/models:ro")
docker run -d --name "$name" -p 127.0.0.1::8000 -e FACES_API_KEY=smoke-key \
  --read-only --tmpfs /tmp "${mount[@]}" "$image" >/dev/null
port=$(docker port "$name" 8000/tcp | head -1 | cut -d: -f2)
base="http://127.0.0.1:$port"
key='Authorization: Bearer smoke-key'
code() { curl -s -o /dev/null -w '%{http_code}' "$@"; }
want=503; [ -n "$models" ] && want=200
for _ in $(seq 1 60); do
  [ "$(code "$base/health")" = "$want" ] && break
  sleep 1
done
[ "$(code "$base/health")" = "$want" ]
[ "$(code "$base/v1/status")" = 401 ]
status=$(curl -s -H "$key" "$base/v1/status")
echo "status: $status"
grep -q '"max_images"' <<<"$status"
post() { curl -s -H "$key" -H 'Content-Type: application/json' -d "$1" "$base/v1/embeddings"; }
grep -q '"reason":"unauthorized"' <<<"$(curl -s -H 'Content-Type: application/json' -d '{"input":"x"}' "$base/v1/embeddings")"
grep -q '"reason":"not_found"' <<<"$(curl -s "$base/nope")"
# Without a key the container must refuse to start at all.
if docker run --rm -e FACES_API_KEY= "$image" python -c 'import app.main' >/dev/null 2>&1; then
  echo "started with an empty key"; exit 1
fi
# A 64x64 grey PNG, generated here.
blank=$(python3 -c "
import base64, struct, zlib
def chunk(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
raw = b''.join(b'\x00' + b'\x80' * 192 for _ in range(64))
print(base64.b64encode(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 64, 64, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b'')).decode())")
if [ -z "$models" ]; then
  grep -q 'model files missing' <<<"$status"
  grep -q '"reason":"not_ready"' <<<"$(post "{\"input\":\"$blank\"}")"
else
  grep -q '"ready":true' <<<"$status"
  grep -q '"reason":"not_an_image"' <<<"$(post '{"model":"faces","input":"ping"}')"
  body=$(post "{\"model\":\"faces\",\"input\":\"$blank\"}")
  echo "blank: $body"
  grep -q '"data":\[\]' <<<"$body"
  if [ -n "$photo" ]; then
    python3 -c "
import base64, json, sys
print(json.dumps({'model': 'faces', 'input': [base64.b64encode(open(sys.argv[1], 'rb').read()).decode()]}))" "$photo" > "/tmp/faces-smoke-$$.json"
    curl -s -H "$key" -H 'Content-Type: application/json' -d "@/tmp/faces-smoke-$$.json" "$base/v1/embeddings" | python3 -c "
import json, sys
body = json.load(sys.stdin)
faces = body['data']
assert faces and all(len(f['embedding']) == 512 for f in faces), body.get('error')
norm = sum(v * v for v in faces[0]['embedding']) ** 0.5
assert abs(norm - 1) < 1e-3, norm
print('photo:', len(faces), 'face(s),', body['images'])"
    rm -f "/tmp/faces-smoke-$$.json"
  fi
fi
if [ -n "$models" ] && [ -n "$photo" ]; then
  # A full queue answers 429 even to a caller in the middle of a large upload
  # (not a connection reset): eight large requests at once, one slot + four waiting.
  python3 - "$base" "$photo" <<'PY'
import base64, concurrent.futures, json, sys, urllib.error, urllib.request
base, photo = sys.argv[1], sys.argv[2]
picture = base64.b64encode(open(photo, "rb").read()).decode()
# As many copies as make a body of a few MB (enough to still be uploading when
# refused), never past 16 pictures or about 16 MB: far under the body cap.
copies = max(1, min(16, 16_000_000 // len(picture)))
body = json.dumps({"model": "faces", "input": [picture] * copies}).encode()
def call(_):
    request = urllib.request.Request(base + "/v1/embeddings", body, {"Authorization": "Bearer smoke-key", "Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(request, timeout=300).status
    except urllib.error.HTTPError as exc:
        return exc.code
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    codes = sorted(pool.map(call, range(8)))
print("burst:", codes, "body MB", round(len(body) / 1e6, 1))
assert set(codes) <= {200, 429} and 429 in codes and codes.count(200) >= 5, codes
PY
fi
echo "smoke: ok"
