# SPDX-License-Identifier: AGPL-3.0-only
"""A program for a board is compiled and never loaded. With GANJALF_TEST_PIO_HOME (an apps folder that holds
platformio/<version>/) the real compiler runs, in the real sandbox."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from core.creative.apps import install as apps_install
from core.engineering import firmware, firmware_install, programs, service

BLINK = """#include <Arduino.h>
void setup() { pinMode(LED_BUILTIN, OUTPUT); }
void loop() { digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN)); delay(500); }
"""
BUILT = """Linking .pio/build/uno/firmware.elf
RAM:   [=         ]   9.0% (used 184 bytes from 2048 bytes)
Flash: [=         ]   6.1% (used 1956 bytes from 32256 bytes)
"""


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
        **arguments,
    ):
        def run(argv, workdir, **options):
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
