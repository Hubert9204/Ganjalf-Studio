# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the ``build_firmware`` tool. Compiles a program for an Arduino board with PlatformIO, in the sandbox and
offline, and says how much of the board it fills.

It never loads anything on a board: there is no such action here, the sandbox sees no serial port, and the project
file is written by Ganjalf, so that no option of it can ask for one or start another program.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional

from . import firmware_install, programs
from .programs import EngineeringError

AREA = "firmware"
SECONDS = 240
# The boards people have. PlatformIO's platform knows many more: any of its AVR ones is accepted by name.
BOARDS = {
    "uno": "Arduino Uno",
    "nanoatmega328new": "Arduino Nano",
    "nanoatmega328": "Arduino Nano, old bootloader",
    "megaatmega2560": "Arduino Mega 2560",
    "leonardo": "Arduino Leonardo",
    "micro": "Arduino Micro",
    "pro8MHzatmega328": "Arduino Pro Mini, 3.3 V",
    "pro16MHzatmega328": "Arduino Pro Mini, 5 V",
}
_BOARD = re.compile(r"^[A-Za-z0-9_]{2,40}$")
_FILE = re.compile(
    r"^(?:(?:src|include|lib/[A-Za-z0-9_-]+(?:/src)?)/)?[A-Za-z0-9_][\w-]*\.(?:ino|c|cpp|cc|h|hpp|S)$"
)
_ERROR = re.compile(
    r"^(?:.*?/)?((?:src|include|lib)/\S+?:\d+(?::\d+)?): ((?:fatal )?error: .+)$", re.M
)
_WARNING = re.compile(r"^(?:.*?/)?((?:src|include|lib)/\S+?:\d+(?::\d+)?): (warning: .+)$", re.M)
_UNUSED = re.compile(
    r"'(?:[^']*?[\s*&])?([\w:]+)(?:\([^']*\))?' (?:defined|declared|set) (?:\S+ )?but (?:never|not) (?:used|referenced)"
    r"|unused variable '(\w+)'"
)
_LINKER = re.compile(
    r"^.*(undefined reference to .+|multiple definition of .+|region .+ overflowed .+)$", re.M
)
_USED = re.compile(r"^(RAM|Flash):.*\(used (\d+) bytes from (\d+) bytes\)", re.M)

_HAS_CORE = re.compile(r"^\s*#\s*include\s*[<\"]Arduino\.h[>\"]", re.M)

TOOL = {
    "type": "function",
    "function": {
        "name": "build_firmware",
        "description": (
            "Compile a program for an Arduino board (AVR: Uno, Nano, Mega, Leonardo, Micro, Pro Mini) and say "
            "whether it compiles, the errors with their line, and how much memory it takes. It never loads it on a "
            "board: the user does that. Libraries that come with Arduino: Wire, SPI, EEPROM, SoftwareSerial, HID; "
            "any other has to be written in lib/<name>/. Files stay in firmware/<name>/; to change one, call "
            "again with only that file. Compiled does not mean that it works: say what was not tried."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "a short name; files go to firmware/<name>/",
                },
                "board": {
                    "type": "string",
                    "description": "; ".join(f"{k}: {v}" for k, v in BOARDS.items()),
                },
                "files": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": (
                        "file name and its text: src/main.cpp (starts with #include <Arduino.h>) or main.ino, "
                        "include/pins.h, lib/<name>/<name>.cpp. Leave out to build the saved ones"
                    ),
                },
            },
            "required": ["name", "board"],
        },
    },
}


def available() -> bool:
    return firmware_install.installed() is not None


def _board(given: Any) -> tuple[str, dict]:
    """The board's name and what PlatformIO knows of it."""
    name = str(given or "").strip()
    known = {k.lower(): k for k in BOARDS}
    name = known.get(name.lower(), name)
    if not _BOARD.match(name):
        raise EngineeringError(f"board is one of: {', '.join(BOARDS)}")
    path = Path(firmware_install.folder(), "platforms", "atmelavr", "boards", f"{name}.json")
    try:
        found = json.loads(path.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        raise EngineeringError(
            f"no board {name}: there are {', '.join(BOARDS)} and the other AVR boards of PlatformIO; "
            "ESP32, ESP8266, STM32 and Raspberry Pi Pico cannot be built here yet"
        ) from None
    if "arduino" not in found.get("frameworks", []):
        raise EngineeringError(f"{name} has no Arduino core")
    return name, found


def _where(name: str) -> str:
    return name if "/" in name else f"src/{name}"


def _put(directory: Path, name: str, text: str) -> None:
    *folders, last = name.split("/")
    place = directory
    for part in folders:
        place = programs.subfolder(place, part)
    programs.write(place / last, text)


def _sources(directory: Path, given: Any) -> list[str]:
    if given is not None:
        if not isinstance(given, dict) or len(given) > 60:
            raise EngineeringError("files is an object: a file name and its text, at most 60")
        for name, text in given.items():
            if not _FILE.match(str(name)) or not isinstance(text, str) or len(text) > 1_000_000:
                raise EngineeringError(
                    f"{str(name)[:60]!r}: a name such as src/main.cpp, include/pins.h or lib/motor/motor.cpp, "
                    "and its text"
                )
            if _where(name) == "src/main.cpp" and not _HAS_CORE.search(text):
                # A sketch does without it, a .cpp does not: left out, "A0 was not declared", and the
                # program was written all over again.
                text = f"#include <Arduino.h>\n{text}"
            _put(directory, _where(name), text)
    order = directory / "files.txt"
    names = [*(programs.read_text(order) or "").splitlines(), *map(_where, given or {})]
    names = [n for n in dict.fromkeys(names) if _FILE.match(n)]
    # main.cpp written after main.ino is the same program again: both would define setup().
    new = set(map(_where, given or {}))
    if "src/main.cpp" in new and "src/main.ino" not in new:
        names = [n for n in names if n != "src/main.ino"]
        if (directory / "src").is_dir():
            programs.remove(directory / "src", "main.ino")
    elif "src/main.ino" in new and "src/main.cpp" not in new:
        names = [n for n in names if n != "src/main.cpp"]
        if (directory / "src").is_dir():
            programs.remove(directory / "src", "main.cpp")
    names = [n for n in names if programs.read_text(directory / n) is not None]
    if not any(n.startswith("src/") for n in names):
        raise EngineeringError(
            "there is no program of this name yet: give files, with src/main.cpp"
        )
    programs.write(order, "\n".join(names) + "\n")
    return names


def _saved(directory: Path, place: str, build: Path) -> Optional[str]:
    """The program ready to load, out of PlatformIO's hidden folder."""
    try:
        with programs.read(build / "firmware.hex") as handle:
            text = handle.read(4_000_000)
    except OSError:
        return None
    programs.write(directory / "firmware.hex", text)
    return place + "firmware.hex"


def _told(pattern: re.Pattern, said: str, most: int) -> list[str]:
    return list(dict.fromkeys(f"{at}: {what}" for at, what in pattern.findall(said)))[:most]


def _names_unused(warnings: list[str]) -> list[str]:
    return list(dict.fromkeys(a or b for a, b in _UNUSED.findall("\n".join(warnings))))


def simulate(
    arguments: dict,
    workdir: str,
    cancel_event = None,
) -> dict:
    """One build. Named like the other tools' own, which service.tool calls."""
    if not available():
        reason = firmware_install.supported()
        raise EngineeringError(
            reason
            or "PlatformIO is not installed: the owner of this computer can install it from the menu of any project, "
            "Creative Studio, Applications (about 60 MB to download)"
        )
    workdir = os.path.realpath(workdir)
    board, known = _board(arguments.get("board"))
    directory = programs.folder(workdir, AREA, arguments.get("name"), "the program")
    names = _sources(directory, arguments.get("files"))
    programs.write(
        directory / "platformio.ini",
        f"[env:{board}]\nplatform = atmelavr\nboard = {board}\nframework = arduino\n"
        "build_src_flags = -Wall -Wextra -Wunused-const-variable\n",
    )
    programs.remove(directory, "firmware.hex")
    top = os.path.realpath(firmware_install.folder())
    state = programs.subfolder(directory, ".pio-state")
    code, said = programs.run(
        firmware_install.command(top, str(state), "run", "-d", str(directory), "-e", board),
        workdir,
        app = "engineering",
        read_only = (top,),
        seconds = SECONDS,
        cancel_event = cancel_event,
    )
    said = said.replace(str(directory) + os.sep, "")
    place = f"{AREA}/{directory.name}/"
    answer: dict = {
        "ok": False,
        "compiled": code == 0,
        "board": f"{BOARDS.get(board) or known.get('name', board)} ({known['build']['mcu']})",
    }
    if code != 0:
        errors = _told(_ERROR, said, 12) or list(dict.fromkeys(_LINKER.findall(said)))[:12]
        answer["errors"] = errors or [l for l in said.splitlines() if l.strip()][-12:]
        answer["files"] = [place + n for n in names]
        answer["next"] = "It does not compile: correct the first error, then build it again."
        return answer
    for what, used, size in _USED.findall(said):
        answer[what.lower()] = {
            "used_bytes": int(used),
            "of_bytes": int(size),
            "percent": round(100 * int(used) / int(size), 1),
        }
    warnings = _told(_WARNING, said, 12)
    if warnings:
        answer["warnings"] = warnings
    ready = _saved(directory, place, directory / ".pio" / "build" / board)
    answer["ok"] = ready is not None
    answer["files"] = [place + n for n in [*names, "platformio.ini"]] + ([ready] if ready else [])
    answer["next"] = (
        "It compiles. Nothing was loaded on a board and nothing was tried: say so, and say what to check by hand "
        "(wiring, voltages, currents of the pins, timing). To load it the user opens the folder with PlatformIO or "
        "the Arduino IDE. Before giving it to the user, follow it with numbers from power-on: the value of every "
        "variable at the first passes of loop(), then when each wait should be over, until the output has gone on "
        "and off again. A time kept from 0 looks as if it had just happened; a time set again at every pass while "
        "it is waited for never passes, and nothing ever starts."
    )
    if answer.get("ram", {}).get("percent", 0) > 75:
        answer["next"] += " The memory for variables is nearly full: the board may restart or hang."
    # A threshold declared and never read was then told to the user as a protection of the program.
    unused = _names_unused(warnings)[:6]
    if unused:
        answer["next"] = (
            f"Never used: {', '.join(unused)}. What they were for is not in the program: write it and build again, or "
            "take them out; do not tell the user that the program does it. " + answer["next"]
        )
    return answer
