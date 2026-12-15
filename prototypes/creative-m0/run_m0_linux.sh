#!/usr/bin/env bash
# Ganjalf Creative Studio — M0 feasibility tests on Linux.
#
#   bash prototypes/creative-m0/run_m0_linux.sh [--skip-docker] [--skip-desktop]
#
# Touches nothing of Ganjalf: it downloads FilmCraft into ~/.cache/ganjalf-m0,
# works in ~/GanjalfM0 and writes the results to ~/GanjalfM0/results.
# It never prints the control token or the bridge secret.
set -uo pipefail

FC_VERSION="0.21.1"
FC_SHA256="899e882e0b09ecbb7f3903b3babc61e774fb9c517074e3f0c47afb1b91b9a172"
FC_URL="https://github.com/storytold/filmcraft/releases/download/v${FC_VERSION}/filmcraft-${FC_VERSION}-linux-x86_64.tar.gz"

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$KIT/../.." && pwd)"
BACKEND="$REPO/studio/backend"
GANJALF_PY="${GANJALF_PY:-${GANJALF_HOME:-$HOME/.ganjalf-studio}/unsloth_studio/bin/python}"
BASE="${M0_BASE:-$HOME/GanjalfM0}"
CACHE="$HOME/.cache/ganjalf-m0"
RESULTS="$BASE/results"
SKIP_DOCKER=0; SKIP_DESKTOP=0
for arg in "$@"; do
  case "$arg" in
    --skip-docker) SKIP_DOCKER=1 ;;
    --skip-desktop) SKIP_DESKTOP=1 ;;
  esac
done

say() { printf '\n== %s\n' "$*"; }
mkdir -p "$CACHE" "$RESULTS"

say "Sistema"
{
  echo "date: $(date -Is)"; uname -a
  echo "bwrap: $(command -v bwrap) $(bwrap --version 2>/dev/null)"
  echo "docker: $(docker --version 2>/dev/null)"
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  echo "ganjalf python: $GANJALF_PY"; echo "ganjalf commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
} | tee "$RESULTS/system.txt"

say "FilmCraft $FC_VERSION"
TARBALL="$CACHE/filmcraft-$FC_VERSION-linux-x86_64.tar.gz"
if [ ! -f "$TARBALL" ]; then curl -fL --proto '=https' -o "$TARBALL.part" "$FC_URL" && mv "$TARBALL.part" "$TARBALL"; fi
echo "$FC_SHA256  $TARBALL" | sha256sum -c - || { echo "checksum FilmCraft errato: mi fermo"; exit 1; }
FC_DIR="$CACHE/filmcraft-$FC_VERSION-linux-x86_64"
[ -d "$FC_DIR" ] || tar -xzf "$TARBALL" -C "$CACHE"
FC_CLI="$FC_DIR/bin/filmcraft-cli"; FC_APP="$FC_DIR/bin/filmcraft"
"$FC_CLI" --version | tee -a "$RESULTS/system.txt"

new_project() {  # $1 = name; fresh folder with the three test assets
  local p="$BASE/$1"
  rm -rf "$p"; mkdir -p "$p/assets/source"
  bash "$KIT/make_assets.sh" "$p/assets/source" >/dev/null
  echo "$p"
}

say "1. Headless, senza sandbox"
P1=$(new_project headless-plain)
python3 -I "$KIT/m0_headless.py" --cli "$FC_CLI" --project "$P1" --nvenc > "$RESULTS/1_headless_plain.txt" 2>&1
echo "esito: $?"; cp "$P1/qc/m0_headless.json" "$RESULTS/1_headless_plain.json" 2>/dev/null

say "2. Headless dentro la sandbox di Ganjalf"
# The sandbox mounts /usr/local/bin read-only, but not ~/.cache: the CLI must be somewhere it can see.
SANDBOX_CLI=""
for c in /usr/local/bin/filmcraft-cli /usr/bin/filmcraft-cli; do [ -x "$c" ] && SANDBOX_CLI="$c" && break; done
if [ -z "$SANDBOX_CLI" ]; then
  echo "filmcraft-cli non è in /usr/local/bin: la sandbox non lo vedrebbe."
  echo "Per questa prova: sudo install -m 755 '$FC_CLI' /usr/local/bin/filmcraft-cli  (poi rilancia)"
  echo "not run: filmcraft-cli not under /usr/local/bin" > "$RESULTS/2_headless_sandbox.txt"
elif [ ! -x "$GANJALF_PY" ]; then
  echo "Python di Ganjalf non trovato in $GANJALF_PY (imposta GANJALF_PY)"
else
  P2=$(new_project headless-sandbox)
  "$GANJALF_PY" -I "$KIT/m0_headless.py" --cli "$SANDBOX_CLI" --project "$P2" \
    --ganjalf-backend "$BACKEND" --sandbox-mode required --nvenc > "$RESULTS/2_headless_sandbox.txt" 2>&1
  echo "esito: $?"; cp "$P2/qc/m0_headless.json" "$RESULTS/2_headless_sandbox.json" 2>/dev/null
fi

if [ "$SKIP_DESKTOP" = 0 ]; then
  say "3. App desktop con il canale di controllo"
  P3=$(new_project desktop)
  umask 077
  FILMCRAFT_CONTROL_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
  M0_BRIDGE_SECRET="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
  export FILMCRAFT_CONTROL_TOKEN M0_BRIDGE_SECRET
  "$FC_APP" --control 9886 > "$RESULTS/3_app.log" 2>&1 &
  APP_PID=$!
  for _ in $(seq 1 30); do sleep 1; python3 -c "import socket;socket.create_connection(('127.0.0.1',9886),1)" 2>/dev/null && break; done
  python3 -I "$KIT/m0_desktop.py" --clip "$P3/assets/source/clip_a.mp4" --out "$RESULTS/3_desktop" > "$RESULTS/3_desktop.txt" 2>&1
  echo "controllo diretto: $?"

  say "4. Ponte di prova (stesso PC)"
  python3 -I "$KIT/m0_relay.py" serve --port 8899 > "$RESULTS/4_serve.log" 2>&1 & SERVE_PID=$!
  python3 -I "$KIT/m0_relay.py" desktop --server http://127.0.0.1:8899 > "$RESULTS/4_desktop.log" 2>&1 & DESK_PID=$!
  sleep 1
  python3 -I "$KIT/m0_relay.py" client --clip "$P3/assets/source/clip_b.mp4" --out "$RESULTS/4_relay_local.json" > "$RESULTS/4_relay_local.txt" 2>&1
  echo "ponte locale: $?"
  kill "$DESK_PID" "$SERVE_PID" 2>/dev/null

  if [ "$SKIP_DOCKER" = 0 ] && docker info >/dev/null 2>&1; then
    say "5. Docker verso l'app sul desktop"
    bash "$KIT/docker_probe.sh" "$KIT" "$P3/assets/source" "$RESULTS/5_docker" 2>&1 | tee "$RESULTS/5_docker.txt"
  else
    echo "Docker non disponibile o saltato" | tee "$RESULTS/5_docker.txt"
  fi
  kill "$APP_PID" 2>/dev/null
  unset FILMCRAFT_CONTROL_TOKEN M0_BRIDGE_SECRET
fi

say "Fatto. Risultati in $RESULTS"
ls -1 "$RESULTS"
