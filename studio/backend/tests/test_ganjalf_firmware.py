# SPDX-License-Identifier: AGPL-3.0-only
"""A program for a board is compiled and never loaded. With GANJALF_TEST_PIO_HOME (an apps folder that holds
platformio/<version>/) the real compiler runs, in the real sandbox."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from core.creative.apps import install as apps_install
from core.engineering import firmware, firmware_install, firmware_run, programs, service

BLINK = """#include <Arduino.h>
void setup() { pinMode(LED_BUILTIN, OUTPUT); }
void loop() { digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN)); delay(500); }
"""
PUMP = """#include <Arduino.h>
unsigned long last = 0;
bool on = false;
void setup() { pinMode(7, OUTPUT); }
void loop() {
  if (on) {
    if (millis() - last > 5000) { on = false; digitalWrite(7, LOW); last = millis(); }
  } else if (analogRead(A0) > 600) {
    if (millis() - last > 60000UL) { on = true; digitalWrite(7, HIGH); last = millis(); }
    last = millis();  // again
  }
}
"""
BUILT = """Linking .pio/build/uno/firmware.elf
RAM:   [=         ]   9.0% (used 184 bytes from 2048 bytes)
Flash: [=         ]   6.1% (used 1956 bytes from 32256 bytes)
"""

# What the simulated board shows of a program that moves its only output.
RAN = {
    "tries": {
        "reads": [], "drives": ["D13"], "seconds": 600.0, "notes": [], "i2c": [], "floating": [],
        "tries": [{"inputs": "nothing connected", "outputs": {"D13": ["HIGH at 0.000 s"]}}],
    }
}  # fmt: skip


@pytest.fixture
def kit(monkeypatch, tmp_path):
    """PlatformIO as if installed, and a compiler that says what the test wants."""
    monkeypatch.setenv("GANJALF_APPS_HOME", str(tmp_path / "apps"))
    monkeypatch.setattr(firmware_install, "supported", lambda: None)
    boards = Path(firmware_install.folder(), "platforms", "atmelavr", "boards")
    boards.mkdir(parents = True)
    for name, frameworks in {"uno": ["arduino"], "bare": ["simba"]}.items():
        (boards / f"{name}.json").write_text(
            json.dumps({"name": name, "frameworks": frameworks, "build": {"mcu": "atmega328p"}})
        )
    chat = tmp_path / "chat"
    chat.mkdir()
    ran: list[list[str]] = []

    def go(
        said = BUILT,
        code = 0,
        hexed = ":00000001FF\n",
        shown = RAN,
        second = (0, ""),
        **arguments,
    ):
        def run(argv, workdir, **options):
            if argv[-2].endswith("firmware_run.py"):
                return 0, json.dumps(shown)
            if "-c" in argv[3:]:  # the second build, the one to be run here
                return second
            ran.append(argv)
            assert options["read_only"] == (os.path.realpath(firmware_install.folder()),)
            build = Path(argv[argv.index("-d") + 1], ".pio", "build", "uno")
            build.mkdir(parents = True, exist_ok = True)
            if code == 0 and hexed:
                (build / "firmware.hex").write_text(hexed)
            return code, said

        monkeypatch.setattr(programs, "run", run)
        given = {"name": "led", "board": "uno", "files": {"src/main.cpp": BLINK}, **arguments}
        return programs.guarded(lambda: firmware.simulate(given, str(chat)))

    def installed():
        Path(firmware_install.folder(), apps_install.MANIFEST).write_text(
            json.dumps(firmware_install._identity())
        )

    installed()
    return SimpleNamespace(go = go, chat = chat, ran = ran)


def test_a_build_says_how_full_the_board_is_and_that_nothing_was_loaded(kit):
    said = kit.go()
    assert said["ok"] and said["flash"] == {"used_bytes": 1956, "of_bytes": 32256, "percent": 6.1}
    assert said["files"][-1] == "firmware/led/firmware.hex"
    assert (kit.chat / said["files"][-1]).read_text() == ":00000001FF\n"
    assert "Nothing was loaded on a board" in said["next"]
    full = kit.go(said = BUILT.replace("used 184 bytes", "used 1800 bytes"))
    assert "nearly full" in full["next"]


def _test(**more):
    return {"name": "t", "seconds": 5, "expect": [{"pin": 13, "is": "HIGH", "at_s": 1}], **more}


def test_what_compiled_what_ran_and_what_was_shown_are_said_apart(kit):
    said = kit.go()
    assert said["ok"] and said["checked"] == {
        "compiled": True,
        "on_a_real_board": False,
        "simulated": "1 runs of 600.0 s, without the real parts",
        "does_what_was_asked": False,
    }
    assert "nobody has checked that it does what the user asked" in said["next"]
    passed = {"test": "t", "passed": True, "simulated_s": 5, "outputs": {}}
    half = kit.go(tests = [_test()], shown = {**RAN, "tests": [passed], "seen": {"D13": [True]}})
    assert half["checked"]["not_shown_by_a_test"] == ["D13 off"]
    assert half["ok"] and not half["checked"]["does_what_was_asked"]
    whole = kit.go(
        tests = [_test()], shown = {**RAN, "tests": [passed], "seen": {"D13": [False, True]}}
    )
    assert whole["checked"]["does_what_was_asked"] and "firmware/led/tests.json" in whole["files"]
    failed = {
        **passed,
        "passed": False,
        "failed": [{"expected": "D13 HIGH at 1 s", "found": "LOW"}],
    }
    wrong = kit.go(tests = [_test()], shown = {**RAN, "tests": [failed]})
    assert not wrong["ok"] and "1 of 1 tests fail" in wrong["next"]
    never = {"tries": {**RAN["tries"], "notes": ["NEVER MOVES: D13 is always LOW"]}}
    assert kit.go(tests = [], shown = never)["next"].startswith("NEVER MOVES")


@pytest.mark.parametrize(
    "shown, second",
    [({"error": "no"}, (0, "")), (RAN, (1, "no space left")), ([], (0, ""))],
)
def test_a_program_that_was_not_run_is_not_said_to_work(kit, shown, second):
    said = kit.go(shown = shown if shown else {}, second = second)
    assert said["checked"]["simulated"] is False and "does_what_was_asked" not in said["checked"]
    assert said["next"].startswith("It compiles, and it was not run: say so.")


@pytest.mark.parametrize(
    "wrong, said",
    [
        ({"expect": []}, "expects nothing"),
        ({"expect": [{"pin": "D13", "is": "HIGH"}]}, "at_s or both"),
        ({"expect": [{"pin": "D13", "is": "bright", "at_s": 1}]}, "is: HIGH, LOW"),
        ({"expect": [{"pin": "the pump", "is": "HIGH", "at_s": 1}]}, "write D7"),
        ({"inputs": [{"value": 3}]}, "has a pin, a function or a serial text"),
        ({"inputs": [{"pin": "A0", "value": "wet"}]}, "0 to 1023"),
        ({"seconds": 1e9}, "between 0 and"),
        ({"inputs": "A0"}, "list of at most"),
    ],
)
def test_a_test_that_cannot_be_read_says_why(kit, wrong, said):
    assert said in kit.go(tests = [_test(**wrong)])["error"]


def test_the_tests_as_the_simulator_takes_them():
    (one,) = firmware.read_tests(
        [
            _test(
                seconds = 1,
                inputs = [
                    {"pin": "A1", "value": 700, "at_s": 2},
                    {"pin": "D2", "value": "low"},
                    {"function": "dht.readTemperature()", "value": 21.5},
                    {"serial": "on\n", "at_s": 3},
                ],
                expect = [{"pin": "d9", "is": "pwm", "from_s": 1, "to_s": 8}, {"serial_has": "OK"}],
            )
        ],
        54,
    )
    assert one["inputs"] == {55: [[2_000_000, 700.0]], 2: [[0, 0]]}
    assert one["functions"] == [
        {"function": "readTemperature", "type": "float", "steps": [[0, 21.5]]}
    ]
    assert one["serial"] == [[3_000_000, "on\n"]] and one["seconds"] > 8
    assert one["expect"][0] == {
        "pin": 9, "is": "PWM", "from": 1_000_000, "to": 8_000_000, "told": "D9 PWM from 1 to 8 s",
    }  # fmt: skip


def test_nothing_asks_for_a_board_or_for_another_program(kit):
    """PlatformIO's project file can start scripts and upload: it is written here, from the board alone."""
    kit.go()
    kit.go(files = {"src/main.cpp": BLINK}, board = "uno\nextra_scripts = x.py")
    (argv,) = kit.ran
    assert "upload" not in " ".join(argv) and argv[-1] == "uno"
    assert "upload" not in json.dumps(firmware.TOOL["function"]["parameters"])
    ini = (kit.chat / "firmware/led/platformio.ini").read_text()
    assert ini.splitlines() == [
        "[env:uno]",
        "platform = atmelavr",
        "board = uno",
        "framework = arduino",
        "build_src_flags = -Wall -Wextra -Wunused-const-variable",
    ]
    for name in (
        "platformio.ini",
        "../main.cpp",
        "src/../../a.cpp",
        "lib/x/library.json",
        "a.py",
        "src/a b.cpp",
    ):
        assert "a name such as" in kit.go(files = {name: "x"})["error"]


@pytest.mark.parametrize(
    "text, first",
    [
        ("void setup() {}\nvoid loop() {}\n", "#include <Arduino.h>"),
        ("// Pump\n#include <Arduino.h>\nvoid setup() {}\n", "// Pump"),
        ('#include "Arduino.h"\nvoid setup() {}\n', '#include "Arduino.h"'),
    ],
)
def test_a_program_written_like_a_sketch_has_the_core_it_needs(kit, text, first):
    """Seen live: main.cpp without its first line, "A0 was not declared", and all of it written again."""
    kit.go(files = {"main.cpp": text})
    written = (kit.chat / "firmware/led/src/main.cpp").read_text()
    assert written.splitlines()[0] == first and written.count("Arduino.h") == 1
    kit.go(files = {"main.ino": text})
    assert (kit.chat / "firmware/led/src/main.ino").read_text() == text


def test_the_errors_come_with_their_line(kit):
    said = kit.go(
        code = 1,
        said = (
            "Compiling .pio/build/uno/src/main.cpp.o\nsrc/main.cpp: In function 'void loop()':\n"
            "src/main.cpp:3:69: error: 'dely' was not declared in this scope\n"
            "src/main.cpp:3:69: error: 'dely' was not declared in this scope\n*** Error 1\n"
        ),
    )
    assert not said["ok"] and said["errors"] == [
        "src/main.cpp:3:69: error: 'dely' was not declared in this scope"
    ]
    linked = kit.go(code = 1, said = "main.cpp:(.text+0x2): undefined reference to `mai()'\n")
    assert linked["errors"] == ["undefined reference to `mai()'"]
    assert kit.go(code = 1, said = "Traceback\nOSError: no\n")["errors"] == ["Traceback", "OSError: no"]
    warned = kit.go(
        said = "src/main.cpp:2:5: warning: unused variable 'a' [-Wunused-variable]\n" + BUILT
    )
    assert warned["ok"] and warned["warnings"][0].startswith("src/main.cpp:2:5: warning")


def test_what_is_never_used_is_said_by_name(kit):
    """An irrigator declared a threshold, never read it, and was described as having the protection."""
    said = kit.go(
        said = (
            "src/main.cpp:11:11: warning: 'SOIL_WET' defined but not used [-Wunused-const-variable=]\n"
            "src/main.cpp:20:7: warning: unused variable 'raw' [-Wunused-variable]\n"
            "src/main.cpp:30:13: warning: 'void beep()' defined but not used [-Wunused-function]\n"
            "src/main.cpp:40:9: warning: comparison of integer expressions of different signedness: 'int' and 'unsigned int' [-Wsign-compare]\n"
            + BUILT
        )
    )
    assert said["ok"] and len(said["warnings"]) == 4
    assert said["next"].startswith("Never used: SOIL_WET, raw, beep. ")
    assert "do not tell the user that the program does it" in said["next"]
    assert "Never used" not in kit.go()["next"]


def test_a_build_that_leaves_no_program_is_not_a_success(kit):
    kit.go()
    said = kit.go(hexed = "")
    # The one of the build before is not shown as this one's.
    Path(kit.chat, "firmware/led/.pio/build/uno/firmware.hex").unlink()
    said = kit.go(hexed = "")
    assert not said["ok"] and not (kit.chat / "firmware/led/firmware.hex").exists()


def test_a_sketch_and_a_program_do_not_stay_together(kit):
    kit.go(files = {"main.ino": BLINK, "include/pins.h": "#define P 1\n"})
    said = kit.go(files = {"main.cpp": BLINK})
    assert said["files"][:2] == ["firmware/led/include/pins.h", "firmware/led/src/main.cpp"]
    assert not (kit.chat / "firmware/led/src/main.ino").exists()
    assert kit.go(files = None)["ok"]
    assert "no program of this name" in kit.go(name = "other", files = None)["error"]
    assert "no program of this name" in kit.go(name = "h", files = {"include/a.h": ""})["error"]


@pytest.mark.parametrize(
    "board, said",
    [("esp32dev", "ESP32"), ("bare", "no Arduino core"), ("../uno", "board is one of")],
)
def test_the_boards_there_are(kit, board, said):
    assert said in kit.go(board = board)["error"]
    assert kit.go(board = "UNO")["ok"]


def test_a_linked_folder_is_not_written(kit, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (kit.chat / "firmware" / "led").mkdir(parents = True)
    (kit.chat / "firmware" / "led" / "src").symlink_to(outside, target_is_directory = True)
    assert "linked" in kit.go()["error"] and not list(outside.iterdir())


def test_without_platformio_it_says_who_can_install_it(monkeypatch, tmp_path):
    monkeypatch.setenv("GANJALF_APPS_HOME", str(tmp_path))
    monkeypatch.setattr(firmware_install, "supported", lambda: None)
    said = service.tool("build_firmware", {"name": "a", "board": "uno"}, str(tmp_path))
    assert said.startswith("Error") and "owner of this computer can install it" in said


@pytest.mark.parametrize(
    "text, offered",
    [
        ("mi scrivi un programma per arduino che accende un led?", True),
        ("un firmware per ATmega328 che legge un sensore", True),
        ("ho un ESP32, mi fai un termometro?", True),
        ("quale scheda video mi consigli?", False),
        ("scrivi una lettera al condominio", False),
    ],
)
def test_when_it_is_offered(tmp_path, text, offered):
    names = [
        t["function"]["name"] for t in service.offered(lambda about: about(text), str(tmp_path))
    ]
    assert ("build_firmware" in names) is offered


def test_it_builds_without_asking():
    from core.inference.tools import is_high_risk_tool_call
    assert not is_high_risk_tool_call("build_firmware", {"name": "a", "board": "uno"})


def test_the_install_keeps_nothing_of_a_failed_one(monkeypatch, tmp_path):
    monkeypatch.setenv("GANJALF_APPS_HOME", str(tmp_path))
    monkeypatch.setattr(firmware_install, "supported", lambda: None)
    argv: list[list[str]] = []

    def pip(command, **_options):
        argv.append(command)
        return SimpleNamespace(returncode = 0, stdout = "")

    def packages(work):
        Path(work, "platforms", "atmelavr").mkdir(parents = True)

    with pytest.raises(apps_install.InstallError, match = "no compiler"):
        firmware_install.install(pip, lambda work: None)
    assert firmware_install.installed() is None and not os.listdir(tmp_path / "platformio")
    assert firmware_install.install(pip, packages)["version"] == firmware_install.VERSION
    assert firmware_install.installed() and "--require-hashes" in argv[0]
    assert argv[0][-1].endswith("firmware.lock.txt")
    # Installed already: nothing is fetched again.
    argv.clear()
    firmware_install.install(pip, packages)
    assert argv == []


def test_every_package_is_pinned_with_its_hash():
    lines = firmware_install.LOCK.read_text(encoding = "utf-8").splitlines()
    pinned = [l for l in lines if "==" in l and not l.startswith("#")]
    assert f"platformio=={firmware_install.VERSION} \\" in pinned
    assert all(l.endswith("\\") for l in pinned)
    assert all("@" in one for one in (firmware_install.PLATFORM, *firmware_install.TOOLS))


class _Seen(firmware_run.Board):
    """A board that has already run: only what its pins did."""

    def __init__(self, *events):
        self.events, self.cycles = list(events), []


@pytest.mark.parametrize("asked", [{"from": 0, "to": 9_000_000}, {"at": 0}])
def test_the_microseconds_between_pin_mode_and_digital_write_fail_no_test(asked):
    """pinMode(8, OUTPUT) and then digitalWrite(8, HIGH): the pin is low for four microseconds, and no relay moves."""
    kept_off = {"pin": 8, "is": "HIGH", **asked}
    assert firmware_run._judge(_Seen((0, 8, 0), (4, 8, 1)), kept_off) is None
    # a relay that stays on for a tenth of a second at power-on is a defect, and so is one that is never let go
    assert firmware_run._judge(_Seen((0, 8, 0), (100_000, 8, 1)), kept_off)
    assert firmware_run._judge(_Seen((0, 8, 0)), kept_off)
    # later on, even a short change counts
    late = _Seen((0, 8, 1), (5_000_000, 8, 0), (5_000_004, 8, 1))
    assert bool(firmware_run._judge(late, kept_off)) is ("to" in asked)


@pytest.mark.skipif(not os.environ.get("GANJALF_TEST_PIO_HOME"), reason = "no real PlatformIO here")
def test_the_real_program_runs_on_the_simulated_board(monkeypatch, tmp_path):
    """The pump whose pause started again at every passage of loop(): it compiled, and never watered."""
    monkeypatch.setenv("GANJALF_APPS_HOME", os.environ["GANJALF_TEST_PIO_HOME"])
    dry = {
        "name": "dry: it waters 5 s after the first minute",
        "seconds": 80,
        "inputs": [{"pin": "A0", "value": 800}],
        "expect": [
            {"pin": "D7", "is": "LOW", "from_s": 0, "to_s": 59},
            {"pin": "D7", "is": "HIGH", "at_s": 62},
            {"pin": "D7", "is": "LOW", "at_s": 70},
        ],
    }
    given = {"name": "pump", "board": "uno", "files": {"src/main.cpp": PUMP}, "tests": [dry]}
    wrong = firmware.simulate(given, str(tmp_path))
    assert wrong["compiled"] and not wrong["ok"]
    assert wrong["tests"][0]["failed"][0]["found"] == "at 62.000 s it is LOW"
    assert "NEVER MOVES" in wrong["next"] and "D7 is always LOW" in wrong["next"]
    mended = PUMP.replace("last = millis();  // again", "")
    right = firmware.simulate(
        {**given, "files": {"src/main.cpp": mended}, "tests": None}, str(tmp_path)
    )
    assert right["ok"] and right["checked"]["tests"] == "1 of 1 passed"  # the kept one
    assert right["checked"]["does_what_was_asked"] and right["checked"]["on_a_real_board"] is False


WINDOW = """#include <Arduino.h>
unsigned long since = 0;
void setup() { pinMode(2, INPUT_PULLUP); pinMode(9, OUTPUT); }
void loop() {
  if (digitalRead(2) == LOW) since = millis();
  digitalWrite(9, millis() - since >= 600000UL && millis() % 1000 < 500);
}
"""


@pytest.mark.skipif(not os.environ.get("GANJALF_TEST_PIO_HOME"), reason = "no real PlatformIO here")
def test_what_a_test_saw_moving_is_not_said_to_never_move(monkeypatch, tmp_path):
    """A light after ten minutes: five tests passed, and beside them "NEVER MOVES: the program does not work"."""
    monkeypatch.setenv("GANJALF_APPS_HOME", os.environ["GANJALF_TEST_PIO_HOME"])
    test = {
        "name": "open for more than ten minutes: it blinks",
        "seconds": 700,
        "inputs": [{"pin": "D2", "value": "LOW"}, {"pin": "D2", "value": "HIGH", "at_s": 5}],
        "expect": [
            {"pin": "D9", "is": "LOW", "from_s": 0, "to_s": 604},
            {"pin": "D9", "is": "HIGH", "at_s": 606.2},
        ],
    }
    given = {"name": "w", "board": "uno", "files": {"src/main.cpp": WINDOW}, "tests": [test]}
    right = firmware.simulate(given, str(tmp_path))
    # Looked at every thirty seconds, always in the dark half of the second, it never lit.
    assert right["checked"]["tests"] == "1 of 1 passed"
    assert right["tests"][0]["outputs"]["D9"][1].startswith("HIGH at 605.0")
    assert "NEVER MOVES" not in right["next"] and "depends on its inputs" not in right["next"]
    # The one no test saw at work is still told, and so is the first where it is not tested.
    both = WINDOW.replace("pinMode(9", "pinMode(8, OUTPUT); pinMode(9")
    told = firmware.simulate({**given, "files": {"src/main.cpp": both}}, str(tmp_path))["next"]
    assert "D8 is always LOW" in told and "D9 is always" not in told
    test["seconds"], test["expect"] = 60, [{"pin": "D9", "is": "LOW", "at_s": 50}]
    later = {"src/main.cpp": WINDOW.replace("600000UL", "900000UL")}
    told = firmware.simulate({**given, "name": "short", "files": later}, str(tmp_path))["next"]
    assert "D9 is always LOW" in told


@pytest.mark.skipif(not os.environ.get("GANJALF_TEST_PIO_HOME"), reason = "no real PlatformIO here")
def test_the_real_compiler(monkeypatch, tmp_path):
    monkeypatch.setenv("GANJALF_APPS_HOME", os.environ["GANJALF_TEST_PIO_HOME"])

    def build(source, name = "led"):
        files = {"src/main.cpp": source}
        return firmware.simulate({"name": name, "board": "uno", "files": files}, str(tmp_path))

    right = build(BLINK)
    assert right["ok"] and 500 < right["flash"]["used_bytes"] < 3000
    wrong = build(BLINK.replace("delay", "dely"))
    assert (
        not wrong["ok"] and "src/main.cpp:3" in wrong["errors"][0] and "dely" in wrong["errors"][0]
    )
    # The sandbox shows no serial port, whatever is plugged in.
    code, said = programs.run(
        ["/bin/sh", "-c", "ls /dev"], str(tmp_path), app = "engineering", seconds = 20
    )
    assert (
        code == 0
        and "tty" in said
        and "ttyUSB" not in said
        and "ttyACM" not in said
        and "ttyS" not in said
    )
