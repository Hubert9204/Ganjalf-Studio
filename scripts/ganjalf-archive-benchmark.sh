#!/usr/bin/env bash
# Measures how this computer indexes an archive of 1, 5 and 20 GB, with Ganjalf off so that the graphics
# card is free: stops it in order, runs scripts/ganjalf-archive-benchmark.py, starts it again.
#
#   bash scripts/ganjalf-archive-benchmark.sh [options of the Python script, such as --sizes 1,5]
#
# It needs about 40 GB free in the home folder and takes hours. A Ganjalf that is at work is not stopped,
# and one that was off stays off. The archive is made up and is deleted at the end; no real document,
# knowledge base or setting is touched. Ctrl+C, a closed terminal or a measure that fails end the same
# way: what was measured is kept, the test folder is deleted, Ganjalf is started again. Only a power cut
# or a SIGKILL leave it off, with the test folder in place.
#
# Exit codes: that of the measure (2: it went to its end and a criterion is not met, see the report); if the measure went well and Ganjalf did not start again, that of
# Start (1 not started, 3 on but not confirmed); 130 when interrupted.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${GANJALF_HOME:-$HOME/.ganjalf-studio}"
PORT="${GANJALF_PORT:-8888}"
PYTHON="$DATA/unsloth_studio/bin/python"
MEASURE="$REPO/scripts/ganjalf-archive-benchmark.py"
REMOTE="$REPO/scripts/ganjalf-remote.sh"

was_on=0
child=""

finish() {
  local result=$1 started=0
  # Nothing may stop the way back.
  trap '' INT TERM HUP
  if [ -n "$child" ] && kill -0 "$child" 2>/dev/null; then
    echo "Interrotto: chiudo la misura e cancello la cartella di prova."
    kill -TERM "$child"
    wait "$child"
  fi
  if [ "$was_on" = 1 ]; then
    echo "Riavvio Ganjalf, che era acceso."
    bash "$REMOTE" start
    started=$?
    case "$started" in
      0) echo "Ganjalf e' di nuovo acceso." ;;
      3) echo "ATTENZIONE: Ganjalf e' stato avviato ma non ha ancora confermato di essere pronto." ;;
      *)
        echo "ATTENZIONE: Ganjalf NON e' ripartito (codice $started) ed e' spento."
        echo "Per avviarlo: bash $REMOTE start"
        ;;
    esac
  fi
  [ "$result" != 0 ] || result=$started
  exit "$result"
}

[ -x "$PYTHON" ] || { echo "Non trovo Python di Ganjalf in $PYTHON"; exit 1; }
export UNSLOTH_STUDIO_HOME="$DATA"

# Room and model, before anything is stopped.
"$PYTHON" "$MEASURE" --only-check "$@" || exit 1

trap 'finish 130' INT TERM
# The terminal is gone: what is left to say goes to a file.
trap 'exec >>"$HOME/ganjalf-misura-archivio.log" 2>&1; finish 130' HUP
if curl -s -o /dev/null --max-time 5 "http://127.0.0.1:$PORT/api/health"; then
  was_on=1
  # Start does nothing when it is still on, so a stop refused or cut half way ends well too.
  bash "$REMOTE" stop || finish 1
fi

"$PYTHON" "$MEASURE" "$@" &
child=$!
if command -v systemd-inhibit >/dev/null 2>&1; then
  # A computer left alone may go to sleep half way: held awake as long as the measure lives.
  systemd-inhibit --what=sleep:idle --who=Ganjalf "--why=misura dell'archivio" \
    tail --pid="$child" -f /dev/null >/dev/null 2>&1 &
fi
wait "$child"
result=$?
child=""
finish "$result"
