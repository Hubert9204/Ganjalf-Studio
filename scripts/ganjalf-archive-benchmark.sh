#!/usr/bin/env bash
# Measures how this computer indexes an archive of 1, 5 and 20 GB, with Ganjalf off so that the graphics
# card is free: stops it in order, runs scripts/ganjalf-archive-benchmark.py, starts it again.
#
#   bash scripts/ganjalf-archive-benchmark.sh [options of the Python script, such as --sizes 1,5]
#
# It needs about 40 GB free in the home folder and takes hours. A Ganjalf that is at work is not stopped,
# and one that was off stays off. The archive is made up and is deleted at the end; no real document,
# knowledge base or setting is touched.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${GANJALF_HOME:-$HOME/.ganjalf-studio}"
PORT="${GANJALF_PORT:-8888}"
PYTHON="$DATA/unsloth_studio/bin/python"

[ -x "$PYTHON" ] || { echo "Non trovo Python di Ganjalf in $PYTHON"; exit 1; }
export UNSLOTH_STUDIO_HOME="$DATA"

"$PYTHON" "$REPO/scripts/ganjalf-archive-benchmark.py" --only-check "$@" || exit 1

was_on=0
if curl -s -o /dev/null --max-time 5 "http://127.0.0.1:$PORT/api/health"; then
  was_on=1
  bash "$REPO/scripts/ganjalf-remote.sh" stop || exit 1
fi

awake=()
# Without it a computer left alone may go to sleep half way.
if command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --what=sleep:idle --why=prova true 2>/dev/null; then
  awake=(systemd-inhibit --what=sleep:idle --who=Ganjalf "--why=misura dell'archivio")
fi
"${awake[@]}" "$PYTHON" "$REPO/scripts/ganjalf-archive-benchmark.py" "$@"
result=$?

[ "$was_on" = 0 ] || bash "$REPO/scripts/ganjalf-remote.sh" start
exit "$result"
