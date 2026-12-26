#!/usr/bin/env bash
# Updates a running Ganjalf Studio to the tip of its branch and starts it again, for an owner
# who is away: a remote-command agent runs it, installed as ~/.local/bin/ganjalf-update.
#
#   ganjalf-update            update; does nothing when there is no new commit
#   ganjalf-update --prova    only look: says what it would stop and why; stops and changes nothing
#
# How it knows which process to stop. Once a model has used Python or the terminal, the server
# makes itself unreadable to the user's other processes (PR_SET_DUMPABLE, so that a chat's program
# cannot read its secrets), and `ss -p` no longer names it. That protection stays. What can still be
# read is enough, and all of it has to agree:
#   - the record Ganjalf writes for the port (studio-<port>-<pid>.pid), with the start of the process
#   - the same start in /proc/<pid>/stat, so a reused PID is not taken for it
#   - its command line, which must be this installation's
#   - the control group (the systemd unit) that owns the listening socket, which must be its own
#
# How it stops it: one SIGTERM, to the server alone. Not `systemctl stop`: that signals the launcher
# too, which passes the signal on, and the second SIGTERM makes the server quit without closing its work.
# It never sends SIGKILL.
#
# Everything is printed on standard output, because the agent shows only that.
# Exit codes: 0 done or nothing to do, 1 refused or failed, 3 started but not confirmed yet.
set -uo pipefail

REPO="${GANJALF_UPDATE_REPO:-$HOME/Ganjalf-Studio}"
BRANCH="${GANJALF_UPDATE_BRANCH:-engineering-studio}"
DATA="${GANJALF_HOME:-$HOME/.ganjalf-studio}"
PORT="${GANJALF_PORT:-8888}"
STOP_SECONDS="${GANJALF_UPDATE_STOP_SECONDS:-180}"
START_SECONDS="${GANJALF_UPDATE_START_SECONDS:-240}"
UNIT_PREFIX="${GANJALF_UPDATE_PREFIX:-ganjalf-update-}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
export GIT_TERMINAL_PROMPT=0 LC_ALL=C.UTF-8

say() { printf '%s\n' "$*"; }
refuse() {
  say "FERMATO: $*"
  say "Nessun processo fermato, nessun file cambiato."
  exit 1
}
git_() { git -C "$REPO" "$@"; }
user_systemd() { systemctl --user --no-pager "$@"; }

# linux:<boot>:<ticks>, as Ganjalf writes it in the fourth line of its record.
identity_of() {
  local stat fields boot
  stat="$(cat "/proc/$1/stat" 2>/dev/null)" || return 1
  [ -n "$stat" ] || return 1
  # The name may hold spaces and parentheses: the fields start after the last one.
  read -r -a fields <<< "${stat##*) }"
  boot="$(cat /proc/sys/kernel/random/boot_id)" || return 1
  printf 'linux:%s:%s\n' "$boot" "${fields[19]}"
}
state_of() {
  local stat
  stat="$(cat "/proc/$1/stat" 2>/dev/null)" || return 1
  stat="${stat##*) }"
  printf '%s\n' "${stat%% *}"
}
cgroup_of() { sed -n 's/^0:://p' "/proc/$1/cgroup" 2>/dev/null; }
listening() { [ -n "$(ss -Hltn "sport = :$PORT" 2>/dev/null)" ]; }

# Whether every socket that listens on the port belongs to control group $1. ss names the group, or
# only its number when the user may not resolve it: the number is the inode of the group's folder.
socket_is_of() {
  local wanted="$1" line told number seen=0
  number="$(stat -c %i "/sys/fs/cgroup$wanted" 2>/dev/null || true)"
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    seen=1
    told="$(sed -n 's/.*cgroup:\([^ ]*\).*/\1/p' <<< "$line")"
    case "$told" in
      "$wanted") ;;
      unreachable:*)
        [ -n "$number" ] && [ "$((16#${told#unreachable:}))" = "$number" ] || return 1
        ;;
      *) return 1 ;;
    esac
  done < <(ss -Hltn --cgroup "sport = :$PORT" 2>/dev/null)
  [ "$seen" = 1 ]
}

# Finds the server on the port. Sets B_PID, B_START, B_GROUP, B_UNIT, B_HOST; or B_WHY, and fails.
B_PID="" B_START="" B_GROUP="" B_UNIT="" B_HOST="" B_WHY=""
find_server() {
  local file pid start recorded arg before="" ours host found=0
  local -a lines args
  B_PID="" B_WHY=""
  for file in "$DATA/studio-$PORT-"*.pid; do
    [ -f "$file" ] || continue
    mapfile -t lines < "$file"
    pid="${lines[0]:-}"
    recorded="${lines[3]:-}"
    [[ "$pid" =~ ^[0-9]+$ ]] && [ "$pid" -gt 1 ] || continue
    start="$(identity_of "$pid")" || continue
    [ "$(state_of "$pid")" != "Z" ] || continue
    if [ "$recorded" != "$start" ]; then
      B_WHY="il file $(basename "$file") parla di un altro processo (PID riusato o file vecchio)"
      continue
    fi
    if [ "$(sed -n 's/^Uid:[[:space:]]*\([0-9]*\).*/\1/p' "/proc/$pid/status")" != "$(id -u)" ]; then
      B_WHY="il PID $pid non e' di questo utente"
      continue
    fi
    mapfile -d '' -t args < "/proc/$pid/cmdline"
    ours=0 host="127.0.0.1" before=""
    for arg in "${args[@]}"; do
      case "$arg" in "$DATA/unsloth_studio/"*) ours=1 ;; esac
      case "$before" in -H | --host) host="$arg" ;; esac
      before="$arg"
    done
    if [ "$ours" != 1 ]; then
      B_WHY="il PID $pid non e' il Ganjalf installato in $DATA"
      continue
    fi
    found=$((found + 1))
    B_PID="$pid" B_START="$start" B_HOST="$host"
  done
  if [ "$found" -gt 1 ]; then
    B_WHY="piu' di un Ganjalf dichiara la porta $PORT: non scelgo"
    B_PID=""
    return 1
  fi
  if [ "$found" = 0 ]; then
    [ -n "$B_WHY" ] || B_WHY="nessun file studio-$PORT-<PID>.pid di un processo vivo in $DATA"
    return 1
  fi
  B_GROUP="$(cgroup_of "$B_PID")"
  if [ -z "$B_GROUP" ] || ! socket_is_of "$B_GROUP"; then
    B_WHY="la porta $PORT non risulta del processo $B_PID: $(ss -Hltn --cgroup "sport = :$PORT" 2>/dev/null | tr -s ' ' | tr '\n' ';')"
    B_PID=""
    return 1
  fi
  # Only a unit an update made is ours to wait for, to read and to close. Any other (the terminal it was
  # started from, a service of the system) has other work in it.
  B_UNIT="$(basename "$B_GROUP")"
  case "$B_UNIT" in "$UNIT_PREFIX"*.service) ;; *) B_UNIT="" ;; esac
  if [ -n "$B_UNIT" ] && [ "$(user_systemd show "$B_UNIT" -p ControlGroup --value 2>/dev/null)" != "$B_GROUP" ]; then
    B_UNIT=""
  fi
  # What was said of older records no longer matters.
  B_WHY=""
}

still_running() { [ "$(identity_of "$B_PID" 2>/dev/null)" = "$B_START" ] && [ "$(state_of "$B_PID")" != "Z" ]; }

tell_unit() {
  local unit="$1"
  user_systemd show "$unit" -p Id -p ActiveState -p SubState -p MainPID -p WorkingDirectory -p KillMode 2>/dev/null |
    sed 's/^/  /'
  user_systemd show "$unit" -p ExecStart --value 2>/dev/null | sed -n 's/.*argv\[\]=\([^;]*\);.*/  ExecStart=\1/p'
}

# The settings the last start was given (GANJALF_..., PATH), NUL-separated, so that the next one has them too.
unit_environment() {
  user_systemd show "$1" -p Environment --value 2>/dev/null |
    python3 -c 'import shlex, sys
for one in shlex.split(sys.stdin.read()):
    if "=" in one:
        sys.stdout.write(one + "\0")' 2>/dev/null
}

active_units() {
  user_systemd list-units --plain --no-legend --state=active,activating,deactivating,reloading \
    "$UNIT_PREFIX*.service" 2>/dev/null | awk '{print $1}'
}

main() {
  local only_look=0 head target dirty other unit deadline now merged=1 state name one
  local -a carried=()
  case "${1:-}" in
    "") ;;
    --prova) only_look=1 ;;
    *) refuse "non conosco l'opzione $1" ;;
  esac
  [ "$(id -u)" != 0 ] || refuse "va eseguito dall'utente che usa Ganjalf, non da root"
  for name in git ss systemctl systemd-run flock python3; do
    command -v "$name" >/dev/null 2>&1 || refuse "manca il programma $name"
  done
  exec 9> "$XDG_RUNTIME_DIR/ganjalf-update.lock" || refuse "non posso creare il file di blocco"
  flock -n 9 || refuse "un altro aggiornamento e' gia' in corso"
  user_systemd show-environment >/dev/null 2>&1 || refuse "systemd --user non risponde"

  git_ rev-parse --git-dir >/dev/null 2>&1 || refuse "$REPO non e' un checkout git"
  name="$(git_ symbolic-ref --quiet --short HEAD || true)"
  [ "$name" = "$BRANCH" ] || refuse "il checkout e' su '${name:-nessun ramo}', non su $BRANCH"
  dirty="$(git_ status --porcelain 2>&1)" || refuse "git status non riesce: $dirty"
  [ -z "$dirty" ] || refuse "ci sono modifiche locali: $(head -n 5 <<< "$dirty" | tr '\n' ';')"
  timeout 120 git -C "$REPO" fetch --quiet origin "+refs/heads/$BRANCH:refs/remotes/origin/$BRANCH" 9>&- 2>&1 ||
    refuse "git fetch non riesce"
  head="$(git_ rev-parse HEAD)"
  target="$(git_ rev-parse "refs/remotes/origin/$BRANCH")"
  if [ "$head" != "$target" ]; then
    git_ merge-base --is-ancestor "$head" "$target" || refuse "$BRANCH non e' un avanzamento diretto di ${head:0:9}"
  fi

  if find_server; then
    say "Backend: PID $B_PID, porta $PORT su $B_HOST, unita' ${B_UNIT:-nessuna di questo script (avviato a mano, in $(basename "$B_GROUP"))}"
    [ -z "$B_UNIT" ] || tell_unit "$B_UNIT"
  else
    say "Backend non identificato: $B_WHY"
  fi
  if [ "$head" = "$target" ]; then
    say "Nessun commit nuovo: resta ${head:0:9}. Non riavvio."
    exit 0
  fi
  [ -n "$B_PID" ] || refuse "non so con certezza quale processo fermare"
  while IFS= read -r other; do
    [ -z "$other" ] || [ "$other" = "$B_UNIT" ] || refuse "e' attiva anche l'unita' $other: non scelgo"
  done < <(active_units)
  [ -f "$REPO/scripts/ganjalf-launch.sh" ] || refuse "manca scripts/ganjalf-launch.sh"
  say "Da ${head:0:9} a ${target:0:9}: $(git_ rev-list --count "$head..$target") commit."
  if [ "$only_look" = 1 ]; then
    say "Solo prova: tutto pronto, non ho fermato ne' cambiato nulla."
    exit 0
  fi
  # This command's own settings first, then those of the last start, which win.
  while IFS= read -r -d '' one; do
    case "$one" in GANJALF_UPDATE_*) ;; GANJALF_*=*) carried+=("--setenv=$one") ;; esac
  done < <(env -0)
  if [ -n "$B_UNIT" ]; then
    while IFS= read -r -d '' one; do carried+=("--setenv=$one"); done < <(unit_environment "$B_UNIT")
  fi

  # Looked at again right before the signal: the PID must still be that same process.
  still_running || refuse "il processo $B_PID e' cambiato mentre controllavo"
  say "Arresto controllato del backend $B_PID (un solo SIGTERM)."
  kill -TERM "$B_PID" || refuse "il segnale non e' stato accettato"
  deadline=$((SECONDS + STOP_SECONDS))
  while still_running; do
    if [ "$SECONDS" -ge "$deadline" ]; then
      say "FERMATO: il backend $B_PID non si e' chiuso in $STOP_SECONDS secondi. Non lo forzo."
      say "Il codice resta ${head:0:9}. Il segnale e' stato mandato: puo' ancora chiudersi da solo."
      exit 1
    fi
    sleep 0.5
  done
  # The server is gone; what is left of its unit (the launcher, a model still unloading) goes with it.
  if [ -n "$B_UNIT" ]; then
    deadline=$((SECONDS + 30))
    while user_systemd is-active --quiet "$B_UNIT" && [ "$SECONDS" -lt "$deadline" ]; do sleep 0.5; done
    if user_systemd is-active --quiet "$B_UNIT"; then
      say "L'unita' $B_UNIT e' ancora attiva senza il suo server: la chiudo."
      user_systemd stop "$B_UNIT" >/dev/null 2>&1 || true
    fi
  fi
  deadline=$((SECONDS + 20))
  while listening && [ "$SECONDS" -lt "$deadline" ]; do sleep 0.5; done
  if listening; then
    say "FERMATO: il backend e' chiuso, ma la porta $PORT e' occupata: $(ss -Hltn --cgroup "sport = :$PORT" | tr -s ' ' | tr '\n' ';')"
    say "Non avvio un secondo Ganjalf su un'altra porta. Il codice resta ${head:0:9}. Ganjalf ora e' SPENTO."
    exit 1
  fi

  if git_ merge --quiet --ff-only "$target" 2>&1; then
    say "Aggiornato da $head a $target"
  else
    merged=0
    say "L'aggiornamento del codice non e' riuscito: riavvio la versione di prima, ${head:0:9}."
  fi

  unit="$UNIT_PREFIX$(date +%s)"
  # KillMode=mixed: turning the computer off tells the launcher only, which tells the server once.
  # Same address as before (a server open to the home network stays open to it), same port or none.
  if ! systemd-run --user --quiet --unit="$unit" --property=KillMode=mixed --working-directory="$REPO" \
    ${carried[@]+"${carried[@]}"} --setenv="GANJALF_HOME=$DATA" \
    --setenv="GANJALF_HOST=$B_HOST" --setenv="GANJALF_PORT=$PORT" \
    /usr/bin/env bash scripts/ganjalf-launch.sh 9>&- 2>&1; then
    say "FERMATO: systemd non ha avviato $unit. Ganjalf ora e' SPENTO, il codice e' $(git_ rev-parse --short=9 HEAD)."
    exit 1
  fi
  say "Avvio richiesto: $unit"
  deadline=$((SECONDS + START_SECONDS))
  while :; do
    if find_server && [ "$B_UNIT" = "$unit.service" ]; then
      now="$(curl -fsS -m 5 "http://127.0.0.1:$PORT/api/health" 2>/dev/null || true)"
      case "$now" in *'"status":"healthy"'* | *'"status": "healthy"'*) break ;; esac
    fi
    state="$(user_systemd show "$unit" -p ActiveState --value 2>/dev/null)"
    if [ "$state" != "active" ] && [ "$state" != "activating" ]; then
      say "FERMATO: $unit si e' chiusa durante l'avvio (stato ${state:-sconosciuto}). Ganjalf ora e' SPENTO. Ultime righe:"
      journalctl --user --no-pager -o cat -n 15 -u "$unit" 2>/dev/null | cut -c1-200
      exit 1
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      say "NON CONFERMATO: $unit e' attiva, ma dopo $START_SECONDS secondi il server non risponde ancora sulla $PORT."
      say "Un'installazione puo' durare di piu': ricontrolla fra qualche minuto."
      exit 3
    fi
    sleep 1
  done
  say "Ripartito: PID $B_PID sulla $PORT, unita' $B_UNIT, codice $(git_ rev-parse --short=9 HEAD), stato healthy."
  [ "$merged" = 1 ] || exit 1
}

# Read whole before anything runs: the file can be replaced while it works.
main "$@"
exit $?
