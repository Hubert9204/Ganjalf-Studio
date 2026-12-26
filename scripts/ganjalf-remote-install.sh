#!/usr/bin/env bash
# Installs the remote commands of scripts/ganjalf-remote.sh for the owner who runs it, and offers the new
# ones to TRIGGERcmd. Run by hand, once; it starts, stops and updates nothing.
#
#   scripts/ganjalf-remote-install.sh
#
# - ~/.local/bin/ganjalf-start, ganjalf-stop, ganjalf-update: the same file under three names
# - ~/.TRIGGERcmdData/commands.json: "Ganjalf Start" and "Ganjalf Stop" are added beside "Ganjalf Update", with
#   its settings and never with parameters. No other command is touched, and none is added where there is no
#   "Ganjalf Update".
# What was there is kept beside, as <name>.prima-<time>.
set -euo pipefail

SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ganjalf-remote.sh"
BIN="$HOME/.local/bin"
COMMANDS="$HOME/.TRIGGERcmdData/commands.json"
WHEN="$(date +%Y%m%d-%H%M%S)"

[ "$(id -u)" != 0 ] || { echo "Va eseguito dall'utente che usa Ganjalf, non da root." >&2; exit 1; }
bash -n "$SOURCE"
mkdir -p "$BIN"
for name in ganjalf-start ganjalf-stop ganjalf-update; do
  if [ -e "$BIN/$name" ] && ! cmp -s "$SOURCE" "$BIN/$name"; then
    cp -p "$BIN/$name" "$BIN/$name.prima-$WHEN"
  fi
  install -m 755 "$SOURCE" "$BIN/$name.nuovo"
  mv -f "$BIN/$name.nuovo" "$BIN/$name"
done
echo "Installati ganjalf-start, ganjalf-stop e ganjalf-update in $BIN."

if [ ! -f "$COMMANDS" ]; then
  echo "Non trovo $COMMANDS: in TRIGGERcmd vanno aggiunti a mano, senza parametri:"
  echo "  Ganjalf Start   $BIN/ganjalf-start"
  echo "  Ganjalf Stop    $BIN/ganjalf-stop"
  exit 1
fi
python3 - "$COMMANDS" "$BIN" "$WHEN" <<'PYEOF'
import json, os, shutil, sys

path, folder, when = sys.argv[1:]
path = os.path.realpath(path)
with open(path, encoding = "utf-8") as handle:
    commands = json.load(handle)
if not isinstance(commands, list) or not all(isinstance(one, dict) for one in commands):
    sys.exit("commands.json non e' un elenco di comandi: non lo tocco.")
update = [one for one in commands if one.get("trigger") == "Ganjalf Update"]
if len(update) != 1:
    sys.exit(f"In TRIGGERcmd ci sono {len(update)} comandi 'Ganjalf Update' invece di uno: non aggiungo nulla.")
if "ganjalf-update" not in str(update[0].get("command")):
    sys.exit("'Ganjalf Update' non esegue ganjalf-update: non aggiungo nulla.")
added = []
for trigger, name in (("Ganjalf Start", "ganjalf-start"), ("Ganjalf Stop", "ganjalf-stop")):
    if any(one.get("trigger") == trigger for one in commands):
        continue
    # Its ground and whether it sends back what it prints; no voice, no parameters, nothing for assistants.
    new = {k: v for k, v in update[0].items() if k in ("ground", "returnOutput", "icon")}
    new.update(trigger = trigger, command = os.path.join(folder, name), voice = "", voiceReply = "")
    new.update(allowParams = "false", mcpToolDescription = "")
    commands.insert(commands.index(update[0]), new)
    added.append(trigger)
if not added:
    print("In TRIGGERcmd c'erano gia' tutti e tre: non ho cambiato nulla.")
    sys.exit()
shutil.copy2(path, f"{path}.prima-{when}")
with open(path + ".nuovo", "w", encoding = "utf-8") as handle:
    json.dump(commands, handle, ensure_ascii = False, indent = 2)
shutil.copymode(path, path + ".nuovo")
os.replace(path + ".nuovo", path)
print("Aggiunti a TRIGGERcmd, senza parametri: " + ", ".join(added) + ".")
PYEOF
"$BIN/ganjalf-start" --prova
