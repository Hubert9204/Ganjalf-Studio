#!/usr/bin/env bash
# Starts, stops or updates Ganjalf Studio for an owner who is away: a remote-command agent runs it.
# Three separate commands, with no parameters; installed under three names, the name says which:
#
#   ganjalf-start     starts it when it is off; does nothing when it is on
#   ganjalf-stop      lets it close its work and turns it off
#   ganjalf-update    updates it to the tip of its branch and starts it again; needs it on
#   <name> --prova    only look: says what it would do and why; stops, starts and changes nothing
#   scripts/ganjalf-remote.sh start|stop|update [--prova]    the same from the checkout
#
# It never stops a Ganjalf that is at work: the server itself says whether it is (GET /api/local/activity,
# answered only to this computer, with kinds of work and nothing else). No answer counts as work.
#
# How it knows which process is the server. Once a model has used Python or the terminal, the server
# makes itself unreadable to the user's other processes (PR_SET_DUMPABLE, so that a chat's program
# cannot read its secrets), and `ss -p` no longer names it. That protection stays. What can still be
# read is enough, and all of it has to agree:
#   - the record Ganjalf writes for the port (studio-<port>-<pid>.pid), with the start of the process
#   - the same start in /proc/<pid>/stat, so a reused PID is not taken for it
#   - its command line, which must be this installation's
#   - the control group (the systemd unit) that owns the listening socket, which must be its own
#
# How it stops it: one SIGTERM, to the server alone. Not `systemctl stop`: that signals the launcher
# too. It never sends SIGKILL.
#
# How it starts it: the launcher, in a transient unit of the user's systemd, on the same port or not at
# all, with the settings of the last launch. Nothing is enabled at boot.
#
# Everything is printed on standard output, because the agent shows only that.
# Exit codes: 0 done or nothing to do, 1 refused or failed, 3 on but not confirmed.
set -uo pipefail

REPO="${GANJALF_UPDATE_REPO:-$HOME/Ganjalf-Studio}"
# Update follows the branch the checkout is on, if it is one of these.
BRANCHES="${GANJALF_UPDATE_BRANCH:-main engineering-studio}"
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
ask() { curl -fsS --noproxy '*' -m "$1" "http://127.0.0.1:$PORT$2" 2>/dev/null; }
healthy() {
  case "$(ask 5 /api/health || true)" in *'"status":"healthy"'* | *'"status": "healthy"'*) ;; *) return 1 ;; esac
}

# Whether the server is free to be stopped. Sets WORK to what it is doing, in words.
WORK=""
is_idle() {
  local said
  WORK=""
  if ! said="$(ask 20 /api/local/activity)"; then
    WORK="non so se sta lavorando: il server non risponde, o e' una versione che non sa dirlo"
    return 1
  fi
  WORK="$(python3 -c '
import json, sys
WORDS = {"answers": "risposte in corso", "agents": "agenti al lavoro", "programs": "programmi avviati da una chat",
  "gpu": "un lavoro sulla scheda video", "media": "immagini o video in corso", "loading": "un modello in caricamento",
  "downloads": "scaricamenti", "indexing": "documenti da leggere", "research": "una ricerca",
  "scheduled": "un compito pianificato", "exports": "una conversione", "installing": "una installazione"}
said = json.loads(sys.argv[1])
work = said["work"]
if said["busy"] is not bool(work) or not all(isinstance(one, str) for one in work):
    raise ValueError
print(", ".join(WORDS.get(one, "altro (" + one[:40] + ")") for one in work))' "$said" 2>/dev/null)" || {
    WORK="non so se sta lavorando: risposta non leggibile"
    return 1
  }
  [ -z "$WORK" ]
}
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

# Whether a record is of a live server of this installation. Sets R_PID, R_START, R_HOST; or B_WHY where the
# record is of something else that is alive.
R_PID="" R_START="" R_HOST=""
is_our_record() {
  local file="$1" pid start arg before="" ours=0
  local -a lines args
  [ -f "$file" ] || return 1
  mapfile -t lines < "$file"
  pid="${lines[0]:-}"
  [[ "$pid" =~ ^[0-9]+$ ]] && [ "$pid" -gt 1 ] || return 1
  start="$(identity_of "$pid")" || return 1
  [ "$(state_of "$pid")" != "Z" ] || return 1
  if [ "${lines[3]:-}" != "$start" ]; then
    B_WHY="il file $(basename "$file") parla di un altro processo (PID riusato o file vecchio)"
    return 1
  fi
  if [ "$(sed -n 's/^Uid:[[:space:]]*\([0-9]*\).*/\1/p' "/proc/$pid/status")" != "$(id -u)" ]; then
    B_WHY="il PID $pid non e' di questo utente"
    return 1
  fi
  mapfile -d '' -t args < "/proc/$pid/cmdline"
  R_HOST="127.0.0.1"
  for arg in "${args[@]}"; do
    case "$arg" in "$DATA/unsloth_studio/"*) ours=1 ;; esac
    case "$before" in -H | --host) R_HOST="$arg" ;; esac
    before="$arg"
  done
  if [ "$ours" != 1 ]; then
    B_WHY="il PID $pid non e' il Ganjalf installato in $DATA"
    return 1
  fi
  R_PID="$pid" R_START="$start"
}

# Finds the server on the port. Sets B_PID, B_START, B_GROUP, B_UNIT, B_HOST; or B_WHY, and fails.
B_PID="" B_START="" B_GROUP="" B_UNIT="" B_HOST="" B_WHY=""
find_server() {
  local file found=0
  B_PID="" B_WHY=""
  for file in "$DATA/studio-$PORT-"*.pid; do
    is_our_record "$file" || continue
    found=$((found + 1))
    B_PID="$R_PID" B_START="$R_START" B_HOST="$R_HOST"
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

# The settings of the last launch, as the launcher left them: GANJALF_... names only, NUL-separated.
last_launch() {
  local file="$DATA/last-launch.env" line
  [ -f "$file" ] && [ ! -L "$file" ] && [ -O "$file" ] || return 0
  while IFS= read -r line; do
    case "${line%%=*}" in
      GANJALF_UPDATE_* | GANJALF_HOME | GANJALF_PORT | GANJALF_PORT_ONLY) ;;
      GANJALF_*) [[ "$line" =~ ^[A-Z0-9_]+= ]] && printf '%s\0' "$line" ;;
    esac
  done < "$file"
}

launch() { # $1 the address, or nothing for that of the last launch; the rest are more --setenv
  local host="$1" unit state deadline
  shift
  unit="$UNIT_PREFIX$(date +%s)"
  # KillMode=mixed: turning the computer off tells the launcher only, which tells the server once.
  # GANJALF_PORT_ONLY: a port taken in the meantime is a failure, never a second Ganjalf on the next one.
  if ! systemd-run --user --quiet --unit="$unit" --property=KillMode=mixed --working-directory="$REPO" \
    "$@" --setenv="GANJALF_HOME=$DATA" ${host:+"--setenv=GANJALF_HOST=$host"} --setenv="GANJALF_PORT=$PORT" \
    --setenv=GANJALF_PORT_ONLY=1 --setenv=GANJALF_NO_BROWSER=1 \
    /usr/bin/env bash scripts/ganjalf-launch.sh 9>&- 2>&1; then
    say "FERMATO: systemd non ha avviato $unit. Ganjalf ora e' SPENTO, il codice e' $(git_ rev-parse --short=9 HEAD)."
    return 1
  fi
  say "Avvio richiesto: $unit"
  deadline=$((SECONDS + START_SECONDS))
  while :; do
    if find_server && [ "$B_UNIT" = "$unit.service" ] && healthy; then break; fi
    state="$(user_systemd show "$unit" -p ActiveState --value 2>/dev/null)"
    if [ "$state" != "active" ] && [ "$state" != "activating" ]; then
      say "FERMATO: $unit si e' chiusa durante l'avvio (stato ${state:-sconosciuto}). Ganjalf ora e' SPENTO. Ultime righe:"
      journalctl --user --no-pager -o cat -n 15 -u "$unit" 2>/dev/null | cut -c1-200
      return 1
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      say "NON CONFERMATO: $unit e' attiva, ma dopo $START_SECONDS secondi il server non risponde ancora sulla $PORT."
      say "Un'installazione puo' durare di piu': ricontrolla fra qualche minuto."
      return 3
    fi
    sleep 1
  done
  say "Acceso: PID $B_PID sulla $PORT ($B_HOST), unita' $B_UNIT, codice $(git_ rev-parse --short=9 HEAD), stato healthy."
}

# Stops the server found. Returns 1, having said why, when it is not off or its port is not free.
stop_server() {
  local deadline
  # Looked at again right before the signal: the PID must still be that same process, and still idle.
  still_running || refuse "il processo $B_PID e' cambiato mentre controllavo"
  is_idle || refuse "Ganjalf sta lavorando: $WORK"
  say "Arresto controllato del backend $B_PID (un solo SIGTERM)."
  kill -TERM "$B_PID" || refuse "il segnale non e' stato accettato"
  deadline=$((SECONDS + STOP_SECONDS))
  while still_running; do
    if [ "$SECONDS" -ge "$deadline" ]; then
      say "FERMATO: il backend $B_PID non si e' chiuso in $STOP_SECONDS secondi. Non lo forzo."
      say "Il codice resta $(git_ rev-parse --short=9 HEAD). Il segnale e' stato mandato: puo' ancora chiudersi da solo."
      return 1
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
    say "Il codice resta $(git_ rev-parse --short=9 HEAD). Ganjalf ora e' SPENTO."
    return 1
  fi
}

tell_server() {
  say "Backend: PID $B_PID, porta $PORT su $B_HOST, unita' ${B_UNIT:-nessuna di questo script (avviato a mano, in $(basename "$B_GROUP"))}"
  [ -z "$B_UNIT" ] || tell_unit "$B_UNIT"
}

# The port is taken by something that is not certainly this Ganjalf: nobody's business but the owner's.
port_is_free() { ! listening || refuse "la porta $PORT e' occupata e non so con certezza da chi: $B_WHY"; }

# Another of these units at work is a Ganjalf that starts or stops: not a moment to decide.
no_other_unit() {
  local other
  while IFS= read -r other; do
    [ -z "$other" ] || [ "$other" = "$B_UNIT" ] || refuse "e' attiva anche l'unita' $other: non scelgo"
  done < <(active_units)
}

# Off on this port, and on elsewhere: a launch by hand while this port was taken.
no_other_port() {
  local file
  for file in "$DATA/studio-"*-*.pid; do
    ! is_our_record "$file" || refuse "un Ganjalf e' acceso su un'altra porta ($(basename "$file")): questo comando segue solo la $PORT"
  done
}

do_start() {
  local one
  local -a carried=()
  if find_server; then
    tell_server
    if healthy; then
      say "Ganjalf e' gia' acceso: non ne avvio un altro."
      return 0
    fi
    say "Ganjalf e' acceso ma non risponde ancora: non ne avvio un altro. Ricontrolla fra qualche minuto."
    return 3
  fi
  port_is_free
  B_UNIT=""
  no_other_unit
  no_other_port
  [ -x "$DATA/unsloth_studio/bin/unsloth" ] || refuse "Ganjalf non risulta installato in $DATA"
  while IFS= read -r -d '' one; do carried+=("--setenv=$one"); done < <(last_launch)
  say "Ganjalf e' spento, la porta $PORT e' libera, il codice e' $(git_ rev-parse --short=9 HEAD)."
  if [ "$ONLY_LOOK" = 1 ]; then
    say "Solo prova: tutto pronto, non ho avviato nulla."
    return 0
  fi
  launch "" ${carried[@]+"${carried[@]}"}
}

do_stop() {
  if ! find_server; then
    port_is_free
    B_UNIT=""
    no_other_unit
    no_other_port
    say "Ganjalf e' gia' spento."
    return 0
  fi
  tell_server
  no_other_unit
  is_idle || refuse "Ganjalf sta lavorando: $WORK"
  if [ "$ONLY_LOOK" = 1 ]; then
    say "Solo prova: nessun lavoro in corso, tutto pronto, non ho fermato nulla."
    return 0
  fi
  stop_server || return 1
  say "Ganjalf ora e' SPENTO. Non riparte da solo: per accenderlo c'e' ganjalf-start."
}

do_update() {
  local head target dirty merged=1 name one host
  local -a carried=()
  name="$(git_ symbolic-ref --quiet --short HEAD || true)"
  case " $BRANCHES " in
    *" ${name:-nessuno} "*) ;;
    *) refuse "il checkout e' su '${name:-nessun ramo}', che non e' fra quelli da seguire: $BRANCHES" ;;
  esac
  dirty="$(git_ status --porcelain 2>&1)" || refuse "git status non riesce: $dirty"
  [ -z "$dirty" ] || refuse "ci sono modifiche locali: $(head -n 5 <<< "$dirty" | tr '\n' ';')"
  timeout 120 git -C "$REPO" fetch --quiet origin "+refs/heads/$name:refs/remotes/origin/$name" 9>&- 2>&1 ||
    refuse "git fetch non riesce"
  head="$(git_ rev-parse HEAD)"
  target="$(git_ rev-parse "refs/remotes/origin/$name")"
  if [ "$head" != "$target" ]; then
    git_ merge-base --is-ancestor "$head" "$target" || refuse "$name non e' un avanzamento diretto di ${head:0:9}"
  fi

  if find_server; then tell_server; else say "Backend non identificato: $B_WHY"; fi
  if [ "$head" = "$target" ]; then
    say "Nessun commit nuovo: resta ${head:0:9}. Non riavvio."
    return 0
  fi
  [ -n "$B_PID" ] || refuse "non so con certezza quale processo fermare (se Ganjalf e' spento, prima ganjalf-start)"
  no_other_unit
  is_idle || refuse "Ganjalf sta lavorando: $WORK"
  say "Da ${head:0:9} a ${target:0:9}, ramo $name: $(git_ rev-list --count "$head..$target") commit."
  if [ "$ONLY_LOOK" = 1 ]; then
    say "Solo prova: tutto pronto, non ho fermato ne' cambiato nulla."
    return 0
  fi
  while IFS= read -r -d '' one; do carried+=("--setenv=$one"); done < <(last_launch)
  if [ -n "$B_UNIT" ]; then
    while IFS= read -r -d '' one; do carried+=("--setenv=$one"); done < <(unit_environment "$B_UNIT")
  fi
  # Same address as before: a server open to the home network stays open to it.
  host="$B_HOST"
  stop_server || return 1
  if git_ merge --quiet --ff-only "$target" 2>&1; then
    say "Aggiornato da $head a $target"
  else
    merged=0
    say "L'aggiornamento del codice non e' riuscito: riavvio la versione di prima, ${head:0:9}."
  fi
  launch "$host" ${carried[@]+"${carried[@]}"} || return $?
  [ "$merged" = 1 ]
}

ONLY_LOOK=0
main() {
  local what name
  case "${0##*/}" in
    ganjalf-start) what=start ;;
    ganjalf-stop) what=stop ;;
    ganjalf-update) what=update ;;
    *)
      what="${1:-}"
      [ $# = 0 ] || shift
      ;;
  esac
  case "${1:-}" in
    "") ;;
    --prova) ONLY_LOOK=1 ;;
    *) refuse "non conosco l'opzione $1" ;;
  esac
  [ $# -le 1 ] || refuse "troppi parametri"
  case "$what" in start | stop | update) ;; *) refuse "le operazioni sono start, stop e update" ;; esac
  [ "$(id -u)" != 0 ] || refuse "va eseguito dall'utente che usa Ganjalf, non da root"
  for name in git ss systemctl systemd-run flock python3 curl; do
    command -v "$name" >/dev/null 2>&1 || refuse "manca il programma $name"
  done
  exec 9> "$XDG_RUNTIME_DIR/ganjalf-update.lock" || refuse "non posso creare il file di blocco"
  flock -n 9 || refuse "un altro comando di Ganjalf e' gia' in corso"
  user_systemd show-environment >/dev/null 2>&1 || refuse "systemd --user non risponde"
  git_ rev-parse --git-dir >/dev/null 2>&1 || refuse "$REPO non e' un checkout git"
  [ -f "$REPO/scripts/ganjalf-launch.sh" ] || refuse "manca scripts/ganjalf-launch.sh"
  "do_$what"
}

# Read whole before anything runs: the file can be replaced while it works.
main "$@"
exit $?
