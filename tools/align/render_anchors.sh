#!/usr/bin/env bash
# Render the 2-step klein/O1 anchors through the ComfyUI-ref server and drop them in
# the anchors trees next to the official full-param renders. The PNG/latent anchors
# are what the C++ gates byte-compare against; every dump_*.py --steps invocation
# re-renders the same chain in-process and refuses to write unless the terminal latent
# is bitwise the anchor's, so a render that diverged cannot silently become a fixture.
#
# Usage: tools/align/render_anchors.sh   (GPU must be free; stops the server after)
#
# The graphs' SaveImage filename_prefix stays "*_fast2": the rendered PNG's tEXt
# chunk embeds json.dumps(graph), so touching the prefix would change every anchor's
# bytes (md5s, png_prompt.txt fixtures - the whole frozen-anchor set). The mv_out
# search prefixes below therefore match the graphs, not the anchor file names; only
# the destination carries the _2step spelling.
set -euo pipefail
REF_DIR="$HOME/repos/ComfyUI-ref"
PY="$HOME/apps/ComfyUI/venv214/bin/python"
API_DIR="$(cd "$(dirname "$0")" && pwd)/anchor_api"
LOG=/tmp/render_anchors.log

cd "$REF_DIR"
CUDA_VISIBLE_DEVICES=0 "$PY" main.py --port 8199 --user-directory "$REF_DIR/user" \
  --listen 127.0.0.1 --disable-auto-launch > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 120); do
  curl -sf http://127.0.0.1:8199/queue >/dev/null 2>&1 && break
  sleep 2
done
curl -sf http://127.0.0.1:8199/queue >/dev/null || { echo "server did not come up"; exit 1; }

render() {  # render <api json> - POST and wait until the queue drains
  local graph="$1"
  curl -sf -X POST http://127.0.0.1:8199/api/prompt -H 'Content-Type: application/json' \
    -d "{\"prompt\": $(cat "$graph"), \"client_id\": \"anchor-render\"}" >/dev/null
  while true; do
    sleep 5
    local running queued
    running=$(curl -sf http://127.0.0.1:8199/queue | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["queue_running"]))')
    queued=$(curl -sf http://127.0.0.1:8199/queue | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["queue_pending"]))')
    [ "$running" = "0" ] && [ "$queued" = "0" ] && break
  done
}

render "$API_DIR/klein_dev_t2i_api.json"
render "$API_DIR/klein_base_t2i_api.json"
render "$API_DIR/klein_base_i2i_api.json"
render "$API_DIR/o1_t2i_api.json"
render "$API_DIR/o1_i2i_api.json"

# SaveImage/SaveLatent land in the server's output dir; move them next to the official
# anchors (SaveLatent names its files .latent in this ComfyUI version; the anchor trees
# keep the .safetensors spelling the dump tools load_file() on either extension).
# The klein graphs share the SaveImage/SaveLatent prefix (one counter, .latent sorts
# before .png), so the glob pins the extension instead of trusting ls order.
mv_out() {  # mv_out <prefix> <ext> <dest>
  local src; src=$(ls "$REF_DIR/output/$1"*."$2" 2>/dev/null | head -1)
  [ -n "$src" ] || { echo "missing output for $1.$2"; exit 1; }
  mv "$src" "$3"
}
mv_out klein_ref_s7_fast2 png     "$REF_DIR/anchors/klein_ref_s7_2step.png"
mv_out klein_ref_s7_fast2 latent  "$REF_DIR/anchors/klein_ref_s7_2step.safetensors"
mv_out klein_base_ref_s7_fast2 png     "$REF_DIR/anchors/klein_base_ref_s7_2step.png"
mv_out klein_base_ref_s7_fast2 latent  "$REF_DIR/anchors/klein_base_ref_s7_2step.safetensors"
mv_out klein_base_i2i_s7_fast2 png     "$REF_DIR/anchors/klein_base_i2i_s7_2step.png"
mv_out klein_base_i2i_s7_fast2 latent  "$REF_DIR/anchors/klein_base_i2i_s7_2step.safetensors"
mv_out o1_int8_s7_fast2 png     "$REF_DIR/anchors_o1/o1_int8_s7_2step.png"
mv_out o1_int8_s7_fast2 latent  "$REF_DIR/anchors_o1/o1_int8_s7_2step.latent"
mv_out o1_i2i_int8_s7_fast2 png     "$REF_DIR/anchors_o1/o1_i2i_int8_s7_2step.png"
mv_out o1_i2i_int8_s7_fast2 latent  "$REF_DIR/anchors_o1/o1_i2i_int8_s7_2step.latent"

ls -la "$REF_DIR/anchors/"*_2step.* "$REF_DIR/anchors_o1/"*_2step.*
echo "2-step anchors rendered"
