#!/usr/bin/env bash
# M0: can a container (where Ganjalf may run) reach FilmCraft on the desktop?
#   docker_probe.sh KIT_DIR ASSETS_DIR OUT_DIR
# Needs FilmCraft running with --control 9886 and FILMCRAFT_CONTROL_TOKEN, M0_BRIDGE_SECRET
# in the environment. Values are passed with `-e NAME` (taken from the environment, never on
# the command line). Three ways are tried; each prints its own verdict.
set -uo pipefail
KIT="$1"; ASSETS="$2"; OUT="$3"; mkdir -p "$OUT"
IMAGE="${M0_IMAGE:-python:3.12-slim}"
docker pull -q "$IMAGE" >/dev/null || { echo "immagine $IMAGE non disponibile"; exit 1; }
run() { docker run --rm -e FILMCRAFT_CONTROL_TOKEN -e M0_BRIDGE_SECRET \
  -v "$KIT:/kit:ro" -v "$OUT:/out" "$@"; }

echo "-- a) --network host, 127.0.0.1:9886"
run --network host "$IMAGE" python3 -I /kit/m0_desktop.py --host 127.0.0.1 --port 9886 \
  --clip "$ASSETS/clip_a.mp4" --out /out/a_network_host --desktop-out "$OUT/a_network_host" >/dev/null 2>&1
echo "esito a: $?"

echo "-- b) rete bridge, host.docker.internal (host-gateway)"
run --add-host host.docker.internal:host-gateway "$IMAGE" python3 -I /kit/m0_desktop.py \
  --host host.docker.internal --port 9886 --clip "$ASSETS/clip_a.mp4" \
  --out /out/b_host_gateway --desktop-out "$OUT/b_host_gateway" >/dev/null 2>&1
echo "esito b: $? (su Docker Engine Linux ci si aspetta un rifiuto: FilmCraft ascolta solo su 127.0.0.1)"

echo "-- c) ponte: serve nel container con porta pubblicata, desktop sull'host in uscita"
CID=$(docker run -d --rm -e M0_BRIDGE_SECRET -v "$KIT:/kit:ro" -v "$OUT:/out" -p 127.0.0.1:8899:8899 \
  "$IMAGE" python3 -I /kit/m0_relay.py serve --bind 0.0.0.0 --port 8899)
sleep 2
python3 -I "$KIT/m0_relay.py" desktop --server http://127.0.0.1:8899 > "$OUT/c_desktop.log" 2>&1 & DESK=$!
sleep 1
docker exec -e M0_BRIDGE_SECRET "$CID" python3 -I /kit/m0_relay.py client \
  --server http://127.0.0.1:8899 --clip "$ASSETS/clip_b.mp4" --out /out/c_relay.json > "$OUT/c_relay.txt" 2>&1
echo "esito c: $?"
kill "$DESK" 2>/dev/null; docker stop "$CID" >/dev/null 2>&1
ls -1 "$OUT"
