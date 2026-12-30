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
import sys
from pathlib import Path
from typing import Any, Optional

from . import firmware_install, firmware_run, programs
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
            "again with only that file. The compiled program is then run on a simulated board, first with every "
            "input at its ends, then with your tests: write one for each thing the device has to do, with the "
            "second at which it must happen, from power-on. What is expected comes from what the user asked, never "
            "from the program. Tests are kept, and run again at every build."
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
                "tests": {
                    "type": "array",
                    "description": (
                        'e.g. [{"name": "dry soil: the pump runs 5 s after the first minute", "seconds": 90, '
                        '"inputs": [{"pin": "A0", "value": 800}, {"pin": "D2", "value": "LOW", "at_s": 70}], '
                        '"expect": [{"pin": "D7", "is": "LOW", "from_s": 0, "to_s": 59}, '
                        '{"pin": "D7", "is": "HIGH", "at_s": 62}]}]. An input keeps its value until the next one. '
                        'A sensor with a protocol of its own: {"function": "readTemperature", "type": "float", '
                        '"value": 31.5}, the name of the function that reads it. Typed on the serial line: '
                        '{"serial": "on\\n", "at_s": 3}. Also expected: is "PWM", or {"serial_has": "OK"}'
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "seconds": {"type": "number"},
                            "inputs": {"type": "array", "items": {"type": "object"}},
                            "expect": {"type": "array", "items": {"type": "object"}},
                        },
                        "required": ["name", "seconds", "expect"],
                    },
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


# --- running it ---------------------------------------------------------------------------------------

_MOST_TESTS = 20
_PIN = re.compile(r"^(?:(?P<analog>A)|D|GPIO|pin\s*)?\s*(?P<number>\d{1,2})$", re.IGNORECASE)
_LEVELS = {"HIGH": 1, "LOW": 0, "ON": 1, "OFF": 0, "TRUE": 1, "FALSE": 0, "PRESSED": 0}


def _pin(given: Any, analog: int) -> int:
    match = _PIN.match(str(given).strip())
    if not match:
        raise EngineeringError(f"pin {given!r}: write D7, or A0 for an analog input")
    return int(match["number"]) + (analog if match["analog"] else 0)


def _moment(given: Any, what: str) -> int:
    try:
        seconds = float(given)
    except (TypeError, ValueError):
        raise EngineeringError(f"{what} is a number of seconds from power-on") from None
    if not 0 <= seconds <= 90_000:
        raise EngineeringError(f"{what} is between 0 and 90000 seconds")
    return int(seconds * firmware_run.SECOND)


def _value(given: Any) -> float:
    if isinstance(given, str) and given.strip().upper() in _LEVELS:
        return _LEVELS[given.strip().upper()]
    try:
        return float(given)
    except (TypeError, ValueError):
        raise EngineeringError(
            f"value {given!r}: HIGH or LOW, a number from 0 to 1023 for an analog input"
        ) from None


def _listed(given: Any, what: str) -> list[dict]:
    if given is None:
        return []
    if (
        not isinstance(given, list)
        or len(given) > 60
        or not all(isinstance(g, dict) for g in given)
    ):
        raise EngineeringError(f"{what} is a list of at most 60 objects")
    return given


def read_tests(given: Any, analog: int) -> list[dict]:
    """The tests as firmware_run takes them. What is wrong in one is said with its name."""
    if len(_listed(given, "tests")) > _MOST_TESTS:
        raise EngineeringError(f"at most {_MOST_TESTS} tests")
    return [_read_test(one, analog) for one in given]


def _read_test(one: dict, analog: int) -> dict:
    name = str(one.get("name") or "test")[:160]
    test: dict = {
        "name": name,
        "seconds": _moment(one.get("seconds", 10), "seconds") / firmware_run.SECOND,
    }
    inputs: dict[int, list] = {}
    functions: dict[str, dict] = {}
    serial: list = []
    for step in _listed(one.get("inputs"), f"inputs of {name!r}"):
        at = _moment(step.get("at_s", 0), "at_s")
        if "serial" in step:
            serial.append([at, str(step["serial"])[:2000]])
        elif "function" in step:
            called = re.sub(r"^.*(?:::|\.)|\(.*$", "", str(step["function"]).strip())
            kind = {
                "float": "float",
                "double": "float",
                "long": "long",
                "unsigned long": "long",
            }.get(str(step.get("type", "")).strip(), "int")
            if "type" not in step and isinstance(step.get("value"), float):
                kind = "float"
            found = functions.setdefault(called, {"function": called, "type": kind, "steps": []})
            found["steps"].append([at, _value(step.get("value"))])
        elif "pin" in step:
            inputs.setdefault(_pin(step["pin"], analog), []).append([at, _value(step.get("value"))])
        else:
            raise EngineeringError(f"an input of {name!r} has a pin, a function or a serial text")
    expect = [_read_expected(what, name, analog) for what in _listed(one.get("expect"), "expect")]
    if not expect:
        raise EngineeringError(f"{name!r} expects nothing: say which pin is HIGH or LOW, and when")
    late = max(max(e.get("at", 0), e.get("to", 0)) for e in expect) / firmware_run.SECOND
    test["seconds"] = max(test["seconds"], late + 0.01)
    return {
        **test,
        "inputs": inputs,
        "functions": list(functions.values()),
        "serial": serial,
        "expect": expect,
    }


def _read_expected(what: dict, name: str, analog: int) -> dict:
    if "serial_has" in what:
        text = str(what["serial_has"])[:300]
        return {"serial_has": text, "told": f"the serial line has {text!r}"}
    if "pin" not in what or not ("at_s" in what or ("from_s" in what and "to_s" in what)):
        raise EngineeringError(
            f"in {name!r} each thing expected has a pin, what it is, and at_s or both from_s and to_s"
        )
    level = str(what.get("is", "")).strip().upper()
    level = {"1": "HIGH", "0": "LOW", "TRUE": "HIGH", "FALSE": "LOW", "OFF": "LOW"}.get(
        level, level
    )
    if level not in ("HIGH", "LOW", "PWM", "ON") and not level.startswith("PWM "):
        raise EngineeringError(f"in {name!r}, is: HIGH, LOW, PWM, or ON for either of HIGH and PWM")
    told = f"{str(what['pin']).upper()} {level}"
    found = {"pin": _pin(what["pin"], analog), "is": level}
    if "at_s" in what:
        found["at"] = _moment(what["at_s"], "at_s")
        return {**found, "told": f"{told} at {what['at_s']} s"}
    found["from"], found["to"] = _moment(what["from_s"], "from_s"), _moment(what["to_s"], "to_s")
    if found["to"] < found["from"]:
        raise EngineeringError(f"in {name!r}, to_s comes before from_s")
    return {**found, "told": f"{told} from {what['from_s']} to {what['to_s']} s"}


def _tests_of(directory: Path, given: Any, analog: int) -> list[dict]:
    """The ones given now, which are kept, or the kept ones."""
    if given is not None:
        tests = read_tests(given, analog)
        programs.write(directory / "tests.json", json.dumps(given, ensure_ascii = False, indent = 1))
        return tests
    try:
        return read_tests(json.loads(programs.read_text(directory / "tests.json") or "[]"), analog)
    except (ValueError, EngineeringError):
        return []


def _run_it(
    directory: Path, board: str, chip: str, tests: list, workdir: str, cancel_event
) -> dict:
    """The same sources, built again with every function at its place, run on the simulated board."""
    if chip not in firmware_run.CHIPS:
        return {"not_run": f"the {chip} cannot be simulated here"}
    programs.write(
        directory / ".check.ini",
        f"[env:check]\nplatform = atmelavr\nboard = {board}\nframework = arduino\n"
        "build_unflags = -flto -fuse-linker-plugin\nbuild_flags = -fno-lto\n",
    )
    top = os.path.realpath(firmware_install.folder())
    state = programs.subfolder(directory, ".pio-state")
    told = ("run", "-d", str(directory), "-c", str(directory / ".check.ini"), "-e", "check")
    code, said = programs.run(
        firmware_install.command(top, str(state), *told),
        workdir,
        app = "engineering",
        read_only = (top,),
        seconds = SECONDS,
        cancel_event = cancel_event,
    )
    built = directory / ".pio" / "build" / "check" / "firmware.elf"
    if code != 0:
        return {"not_run": f"the build to simulate did not succeed: {said.strip()[-200:]}"}
    request = {"elf": str(built), "chip": chip, "tests": tests}
    programs.write(directory / ".check.json", json.dumps(request))
    here = os.path.dirname(os.path.realpath(firmware_run.__file__))
    code, said = programs.run(
        [
            sys.executable,
            "-I",
            os.path.join(here, "firmware_run.py"),
            str(directory / ".check.json"),
        ],
        workdir,
        app = "engineering",
        read_only = (here,),
        seconds = SECONDS,
        cancel_event = cancel_event,
    )
    try:
        return json.loads(said.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"not_run": f"the simulation did not finish: {said.strip()[-200:]}"}


def _proved(answer: dict, ran: dict) -> str:
    """Puts in the answer what the runs showed, each thing by its name, and says what to do next."""
    checked = answer["checked"] = {"compiled": True, "on_a_real_board": False}
    if "tries" not in ran:
        checked["simulated"] = False
        answer["not_run"] = ran.get("not_run") or ran.get("error") or "it was not simulated"
        return "It compiles, and it was not run: say so. "
    tries, tests = ran["tries"], ran.get("tests") or []
    checked["simulated"] = (
        f"{len(tries['tries'])} runs of {tries['seconds']} s, without the real parts"
    )
    passed = sum(test["passed"] for test in tests)
    unseen = []
    for pin in tries["drives"]:
        seen = (ran.get("seen") or {}).get(pin, [])
        unseen += [f"{pin} {name}" for name, on in (("on", True), ("off", False)) if on not in seen]
    checked["does_what_was_asked"] = bool(tests) and passed == len(tests) and not unseen
    if tests:
        checked["tests"] = f"{passed} of {len(tests)} passed"
        answer["tests"] = tests
        if unseen:
            checked["not_shown_by_a_test"] = unseen
    answer["runs"] = {**tries, "tries": tries["tries"][:10]}
    if "not_simulated" in ran:
        answer["not_simulated"] = ran["not_simulated"]
    said = "".join(f"{note}. " for note in tries["notes"])
    if passed < len(tests):
        answer["ok"] = False
        return (
            f"{said}{len(tests) - passed} of {len(tests)} tests fail: find the cause in the program, change it and "
            "build again. Change a test only where it asks for something the user did not. "
        )
    if not tests:
        return (
            f"{said}It compiles and runs, and nobody has checked that it does what the user asked: call again with "
            "tests, one for each thing the device has to do, with the numbers of the request, the first minutes "
            "after power-on and both sides of each threshold included. "
        )
    if unseen:
        return f"{said}The tests pass, and none shows {', '.join(unseen)}: add one. "
    return f"{said}The program does what the tests ask, on a simulated board. "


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
    chip = known["build"]["mcu"]
    analog = firmware_run.CHIPS.get(chip, {}).get("analog", 14)
    names = _sources(directory, arguments.get("files"))
    tests = _tests_of(directory, arguments.get("tests"), analog)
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
    if tests:
        answer["files"].append(place + "tests.json")
    ran = _run_it(directory, board, chip, tests, workdir, cancel_event) if ready else {}
    if "tries" in ran:  # for check_wiring
        used = {key: ran["tries"][key] for key in ("reads", "drives", "i2c")}
        programs.write(directory / "pins.json", json.dumps(used))
    answer["next"] = _proved(answer, ran) + (
        "Nothing was loaded on a board: tell the user apart what compiled, what was simulated and what only the real "
        "device can show (wiring, voltages, currents, sensors, motors). To load it the user opens the folder with "
        "PlatformIO or the Arduino IDE."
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
