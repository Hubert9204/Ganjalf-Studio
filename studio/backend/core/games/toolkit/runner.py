# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: everything that touches a game project, run inside the OS sandbox.

The kit folder is read-only here, the project is the only writable place and there is no network. One
job comes in as JSON on stdin; the answer goes out after a mark on stdout.

    python runner.py <kit folder>
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
KIT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
MARK = "@@GANJALF-GAMES@@"
REPORT = "@@GANJALF-GAME@@"
# What the engine prints that says nothing about the game.
NOISE = re.compile(
    r"leaked at exit|xkbcommon|xkbcomp|Fontconfig|ALSA|audio driver|XDG_RUNTIME_DIR|libdecor|"
    r"Physics interpolation|RID allocations|Pages in use|resources still in use|XKEYBOARD|"
    r"ObjectDB instances|could not resolve keysym|Errors from xkb|XRandR|screen refresh rate",
    re.I,
)


# Folders of an open world that come from here; the rest of the project is the game's own.
KIT_PARTS = ("kit", "shaders")


class Stop(Exception):
    """The job cannot go on; the message is for whoever asked."""


def say(**answer) -> None:
    print(MARK + json.dumps(answer, ensure_ascii = False), flush = True)


# ---------------------------------------------------------------- the engine


class Screen:
    """A screen nobody sees, and a renderer on the processor: the graphics card stays free."""

    def __enter__(self) -> dict:
        read, write = os.pipe()
        env = KIT / "env"
        self.proc = subprocess.Popen(
            [
                str(env / "bin" / "Xvfb"),
                "-displayfd",
                str(write),
                "-screen",
                "0",
                "1920x1200x24",
                "-nolisten",
                "tcp",
            ],
            pass_fds = (write,),
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
        )
        os.close(write)
        with os.fdopen(read, encoding = "utf-8") as pipe:
            number = pipe.readline().strip()
        if not number:
            raise Stop("the private screen did not start")
        icd = next((env / "share" / "vulkan" / "icd.d").glob("lvp*"))
        return {
            "DISPLAY": f":{number}",
            "VK_DRIVER_FILES": str(icd),
            "VK_ICD_FILENAMES": str(icd),
            "LD_LIBRARY_PATH": str(env / "lib"),
            "FONTCONFIG_FILE": str(env / "etc" / "fonts" / "fonts.conf"),
        }

    def __exit__(self, *_exc) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def godot(
    args: list[str],
    seconds: int,
    extra: "dict | None" = None,
) -> tuple[int, str]:
    proc = subprocess.Popen(
        [str(KIT / "godot" / "godot"), *args],
        stdin = subprocess.DEVNULL,
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        env = {**os.environ, **(extra or {})},
        start_new_session = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
    )
    try:
        out, _ = proc.communicate(timeout = seconds)
        return proc.returncode, out
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        return 124, out


def errors(out: str) -> list[str]:
    """The engine's complaints, each once, with the script line they come from."""
    lines = re.sub(r"\x1b\[[0-9;]*m", "", out).splitlines()
    found: dict[str, int] = {}
    for i, line in enumerate(lines):
        head = re.match(
            r"\s*(SCRIPT ERROR|USER ERROR|USER SCRIPT ERROR|SHADER ERROR|ERROR|USER WARNING):\s*(.*)",
            line,
        )
        if not head or NOISE.search(line):
            continue
        words, where = head.group(2).strip(), ""
        for after in lines[i + 1 : i + 6]:
            if re.match(r"\s*(SCRIPT ERROR|ERROR|WARNING|USER)", after):
                break
            spot = re.search(r"(res://[^\s:()]+):(\d+)", after)
            if spot:
                where = f" ({spot.group(1).removeprefix('res://')}:{spot.group(2)})"
                break
        if NOISE.search(words):
            continue
        key = (words + where)[:400]
        found[key] = found.get(key, 0) + 1
    return [k if n == 1 else f"{k} [{n} times]" for k, n in found.items()][:25]


# ---------------------------------------------------------------- the project


def library() -> dict:
    return json.loads((KIT / "library.json").read_text(encoding = "utf-8"))


def digest(*parts: bytes) -> str:
    made = hashlib.sha256()
    for part in parts:
        made.update(part)
    return made.hexdigest()


def is_open_world(game: Path) -> bool:
    return (game / "world.json").is_file()


def project(path: str) -> Path:
    game = Path(path)
    if not (game / "project.godot").is_file():
        raise Stop(f"there is no game in {game.name}: make it first with action new")
    return game


def new(job: dict) -> dict:
    game = Path(job["game"])
    if game.exists() and any(game.iterdir()):
        raise Stop(f"{game.name} already has files in it: pick another name, or work on that game")
    source = HERE.parent / "template" / job["kind"]
    shutil.copytree(source, game, dirs_exist_ok = True, copy_function = shutil.copyfile)
    for base, folders, _files in os.walk(game):
        for folder in folders:
            os.chmod(os.path.join(base, folder), 0o755)
    os.chmod(game, 0o755)
    title = str(job.get("title") or game.name)
    settings = game / "project.godot"
    quoted = json.dumps(title, ensure_ascii = False)
    settings.write_text(
        settings.read_text(encoding = "utf-8").replace('"New game"', quoted), encoding = "utf-8"
    )
    if job["kind"] == "open_world":
        (game / ".ganjalf").mkdir(exist_ok = True)
        marks = {
            f"{part}/{p.name}": digest(p.read_bytes())
            for part in KIT_PARTS
            for p in sorted((game / part).glob("*"))
        }
    else:
        marks = {}
        (game / ".ganjalf").mkdir(exist_ok = True)
    # Files that are there to be rewritten: edit_file may replace them whole (core/games/samples.py).
    marks["samples"] = {
        name: digest((game / name).read_bytes())
        for name in ("game.json", "world.json", "game/game.gd", "main.gd", "main.tscn")
        if (game / name).is_file()
    }
    (game / ".ganjalf" / "kit.json").write_text(json.dumps(marks), encoding = "utf-8")
    (game / ".gitignore").write_text(".godot/\n.ganjalf/\nbuild/\npictures/\n", encoding = "utf-8")
    return {"files": sorted(str(p.relative_to(game)) for p in game.rglob("*") if p.is_file())}


def refresh_kit(game: Path) -> list[str]:
    """Brings a game made earlier the kit's corrections, file by file, leaving alone every file that
    somebody changed: only one still as it was copied is replaced. Returns what was replaced."""
    note = game / ".ganjalf" / "kit.json"
    known = json.loads(note.read_text(encoding = "utf-8")) if note.is_file() else None
    if known is None:
        return []
    source = HERE.parent / "template" / "open_world"
    replaced = []
    for part in KIT_PARTS:
        for fresh in sorted((source / part).glob("*")):
            name = f"{part}/{fresh.name}"
            data, target = fresh.read_bytes(), game / name
            if target.is_file() and digest(target.read_bytes()) != known.get(name):
                continue  # somebody's own version
            if not target.is_file() and name in known:
                continue  # taken away on purpose
            if known.get(name) != digest(data):
                target.write_bytes(data)
                replaced.append(name)
            known[name] = digest(data)
    if replaced:
        note.write_text(json.dumps(known), encoding = "utf-8")
    return replaced


def copy_new(source: Path, target: Path) -> None:
    if target.is_file() and target.stat().st_size == source.stat().st_size:
        if target.read_bytes() == source.read_bytes():
            return
    target.parent.mkdir(parents = True, exist_ok = True)
    shutil.copyfile(source, target)


def bring_models(game: Path, index: dict, wanted: set[str]) -> None:
    """The library models the game names, copied in with their pictures, and where each one is."""
    listed = {}
    for name in sorted(wanted):
        entry = index["models"].get(name)
        if entry is None:
            continue
        source = KIT / entry["file"]
        target = game / "assets" / "library" / f"{name}{source.suffix}"
        copy_new(source, target)
        if source.suffix == ".gltf":
            document = json.loads(source.read_text(encoding = "utf-8"))
            for part in [*document.get("buffers", ()), *document.get("images", ())]:
                uri = part.get("uri", "")
                if uri and not uri.startswith("data:") and "/" not in uri:
                    copy_new(source.parent / uri, target.parent / uri)
        listed[name] = {
            "path": f"res://{target.relative_to(game).as_posix()}",
            "scale": entry["scale"],
        }
    text = json.dumps(listed, indent = 1)
    note = game / "assets" / "library.json"
    if not listed and not note.parent.is_dir():
        return
    if not note.is_file() or note.read_text(encoding = "utf-8") != text:
        note.write_text(text, encoding = "utf-8")


def bring_ground(game: Path, photos: "Path | None") -> None:
    ground = game / "assets" / "ground"
    if photos is not None:
        import textures
        textures.main(ground, 1024, photos)
        return
    for picture in (KIT / "ground").glob("*.png"):
        if not (ground / picture.name).is_file():
            copy_new(picture, ground / picture.name)


def build(job: dict) -> dict:
    """The world from world.json, the models both files name, and the engine's import."""
    game = project(job["game"])
    report: dict = {}
    if not is_open_world(game):
        index = library()
        bring_models(
            game, index, {n for n in named_models(game) | asked(job) if n in index["models"]}
        )
    else:
        import validate
        import worldgen

        if fixed := refresh_kit(game):
            report["kit_updated"] = fixed
        index = library()
        check = validate.Check(game, index)
        problems = check.run()
        if problems:
            return {"ok": False, "problems": problems[:25]}
        state = game / ".ganjalf"
        state.mkdir(exist_ok = True)
        own = (
            b"".join(
                str(p.stat().st_mtime_ns).encode()
                for p in sorted((game / "assets").rglob("*.glb"))
                if "library" not in p.parts
            )
            if (game / "assets").is_dir()
            else b""
        )
        stamp = digest((game / "world.json").read_bytes(), (HERE / "worldgen.py").read_bytes(), own)
        note = state / "world.json"
        last = json.loads(note.read_text(encoding = "utf-8")) if note.is_file() else {}
        if last.get("stamp") != stamp or not (game / "world" / "layout.json").is_file():
            try:
                made = worldgen.build(game, index)
            except worldgen.WorldError as exc:
                return {"ok": False, "problems": [f"world.json: {exc}"]}
            note.write_text(json.dumps({"stamp": stamp, "world": made}), encoding = "utf-8")
            report["world"] = made  # only when it is a new one: the rest of the time it is noise
        layout = json.loads((game / "world" / "layout.json").read_text(encoding = "utf-8"))
        wanted = (
            check.used
            | {p["asset"] for p in layout["props"]}
            | {k["asset"] for k in layout["plant_kinds"]}
        )
        wanted |= {n for n in script_models(game) | asked(job) if n in index["models"]}
        bring_models(game, index, wanted | {"dungeon/chest", "pouch"})
        bring_ground(game, None)
        if not (game / "addons" / "terrain_3d").is_dir():
            shutil.copytree(
                KIT / "addons" / "terrain_3d",
                game / "addons" / "terrain_3d",
                copy_function = shutil.copyfile,
            )
            for base, _folders, _files in os.walk(game / "addons"):
                os.chmod(base, 0o755)
    code, out = godot(["--headless", "--path", str(game), "--import"], 540)
    # Classes of the scripts are known to the engine only after the first import.
    if "Could not find type" in out or "not declared in the current scope" in out:
        code, out = godot(["--headless", "--path", str(game), "--import"], 540)
    found = errors(out)
    if code == 124:
        found.insert(0, "the import took more than nine minutes")
    report.update(ok = not found, errors = found)
    return report


def bring(job: dict) -> dict:
    """Downloaded files, already checked, put where the game uses them."""
    game = project(job["game"])
    for source, target in job["files"]:
        place = (game / target).resolve()
        if not place.is_relative_to(game.resolve()):
            raise Stop(f"{target} is outside the game")
        copy_new(Path(source), place)
    if job.get("credit"):
        note = game / "CREDITS.md"
        text = note.read_text(encoding = "utf-8") if note.is_file() else "# Credits\n\n"
        if job["credit"] not in text:
            note.write_text(text + job["credit"] + "\n", encoding = "utf-8")
    if job.get("ground"):
        bring_ground(game, game / ".ganjalf" / "photos")
    return {"files": [t for _, t in job["files"] if not t.startswith(".ganjalf")]}


def asked(job: dict) -> set[str]:
    """Library models a step wants to see."""
    return {
        str(s["asset"]) for s in job.get("steps") or () if s.get("do") == "model" and s.get("asset")
    }


def named_models(game: Path) -> set[str]:
    """Library models a blank project loads, by the path they get: res://assets/library/<name>.glb."""
    names: set[str] = set()
    for path in [*game.rglob("*.gd"), *game.rglob("*.tscn")]:
        text = path.read_text(encoding = "utf-8", errors = "replace")
        names |= set(re.findall(r"assets/library/([\w./-]+?)\.(?:glb|gltf)", text))
    return names


def script_models(game: Path) -> set[str]:
    """Library names written in the game's own scripts, so Game.world.put("tent", ...) works."""
    names: set[str] = set()
    for script in (game / "game").rglob("*.gd") if (game / "game").is_dir() else ():
        names |= set(
            re.findall(r'"([\w./-]{2,80})"', script.read_text(encoding = "utf-8", errors = "replace"))
        )
    return names


def hidden_from_engine(folder: Path) -> Path:
    """A folder of the project the engine must not import."""
    folder.mkdir(parents = True, exist_ok = True)
    (folder / ".gdignore").touch()
    return folder


def probe(job: dict) -> dict:
    """Plays the game's steps; draws only when a step asks for a picture."""
    built = build(job)
    if not built["ok"]:
        return built
    game = project(job["game"])
    out = hidden_from_engine(game / "pictures")
    steps = job.get("steps") or [{"do": "wait", "seconds": 2}]
    where = game / "assets" / "library.json"
    paths = json.loads(where.read_text(encoding = "utf-8")) if where.is_file() else {}
    steps = [
        {**s, "asset": paths[s["asset"]]["path"]}
        if s.get("do") == "model" and s.get("asset") in paths
        else s
        for s in steps
    ]
    order = game / ".ganjalf" / "probe.json"
    order.parent.mkdir(exist_ok = True)
    order.write_text(
        json.dumps(
            {"out": str(out), "size": job.get("size") or [1280, 720], "steps": steps},
            ensure_ascii = False,
        ),
        encoding = "utf-8",
    )
    args = ["--path", str(game), "--audio-driver", "Dummy", "--fixed-fps", "60"]
    tail = ["--", f"--probe={order}"]
    began = time.monotonic()
    if any(s.get("do") in ("shot", "model") for s in steps):
        for picture in out.glob("*.png"):  # last time's: they would look like today's
            picture.unlink()
        with Screen() as screen:
            code, text = godot([*args, *tail], int(job.get("seconds") or 900), screen)
    else:
        code, text = godot(["--headless", *args, *tail], int(job.get("seconds") or 300))
    found = errors(text)
    report = None
    for line in text.splitlines():
        if line.startswith(REPORT):
            report = json.loads(line[len(REPORT) :])
    if report is None:
        found.insert(
            0,
            "the game did not finish the steps in time"
            if code == 124
            else f"the game stopped before finishing the steps (exit {code})",
        )
        return {"ok": False, "errors": found, "world": built.get("world")}
    pictures = [
        str(p) for s in steps if s.get("name") and (p := out / f"{s['name']}.png").is_file()
    ]
    answer = {
        "ok": not found and report.pop("ok", True),
        "errors": found,
        "seconds": round(time.monotonic() - began),
        "pictures": pictures,
        "played": report,
        "world": built.get("world"),
    }
    if len(pictures) > 1:
        answer["sheet"] = sheet(pictures, out / "sheet.png")
    return answer


def sheet(pictures: list[str], target: Path) -> str:
    """Several pictures on one, so looking at them costs one look."""
    from PIL import Image, ImageDraw

    first = [Image.open(p).convert("RGB") for p in pictures[:6]]
    wide = 960 if len(first) <= 4 else 720
    high = round(wide * first[0].height / first[0].width)
    page = Image.new("RGB", (wide * 2, high * ((len(first) + 1) // 2)))
    draw = ImageDraw.Draw(page)
    for i, (picture, path) in enumerate(zip(first, pictures)):
        x, y = i % 2 * wide, i // 2 * high
        page.paste(picture.resize((wide, high), Image.LANCZOS), (x, y))
        draw.text(
            (x + 12, y + 8),
            Path(path).stem,
            fill = "white",
            stroke_width = 3,
            stroke_fill = "black",
            font_size = 24,
        )
    page.save(target)
    return str(target)


def model(job: dict) -> dict:
    """Runs a Blender script that uses the kit, writes its .glb and photographs it in the engine."""
    game = project(job["game"])
    name = job["name"]
    script = game / "assets" / "models" / "src" / f"{name}.py"
    target = game / "assets" / "models" / f"{name}.glb"
    if not script.is_file():
        raise Stop(f"there is no script assets/models/src/{name}.py: give the code")
    (game / "assets" / "models" / "src" / ".gdignore").touch()
    code = (
        "import sys, json, runpy\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import kit\n"
        "kit.clear()\n"
        "space = runpy.run_path(sys.argv[2], init_globals = {'kit': kit, 'bpy': kit.bpy})\n"
        "print('@@MODEL@@' + json.dumps(kit.export(sys.argv[3], space.get('model'))))\n"
    )
    temporary = game / ".ganjalf" / f"{name}.glb"
    temporary.parent.mkdir(exist_ok = True)
    try:
        done = subprocess.run(
            [sys.executable, "-c", code, str(HERE), str(script), str(temporary)],
            env = {**os.environ, "PYTHONIOENCODING": "utf-8"},
            stdin = subprocess.DEVNULL,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 420,
        )
    except subprocess.TimeoutExpired:
        raise Stop("the model took more than seven minutes: use fewer or simpler parts") from None
    made = next(
        (line[9:] for line in done.stdout.splitlines() if line.startswith("@@MODEL@@")), None
    )
    if made is None or not temporary.is_file():
        trace = [line for line in done.stdout.splitlines() if line.strip() and "INFO" not in line]
        return {"ok": False, "errors": ["\n".join(trace[-14:])[-1800:]]}
    about = json.loads(made)
    if about["triangles"] == 0:
        return {"ok": False, "errors": ["the script made nothing: no mesh was left in the scene"]}
    os.replace(temporary, target)
    step = {"do": "model", "name": f"model-{name}", "asset": f"assets/models/{name}.glb"}
    if about["animations"]:
        step["animation"] = (
            job.get("animation") or about["animations"][min(1, len(about["animations"]) - 1)]
        )
    seen = probe({**job, "steps": [step]})
    return {**seen, "model": f"assets/models/{name}.glb", "about": about}


PRESET = """[preset.{i}]

name="{name}"
platform="{platform}"
runnable=true
export_filter="all_resources"
include_filter="*.json,*.bin"
exclude_filter="build/*,pictures/*,.ganjalf/*,assets/models/src/*"
export_path=""

[preset.{i}.options]

custom_template/release="{template}"
binary_format/embed_pck=false
binary_format/architecture="x86_64"
texture_format/s3tc_bptc=true
{more}
"""


def export(job: dict) -> dict:
    """The finished game, ready to start with a double click: a folder and a zip for each system."""
    built = build(job)
    if not built["ok"]:
        return built
    game = project(job["game"])
    slug = re.sub(r"[^\w-]+", "-", str(job.get("title") or game.name)).strip("-") or "game"
    systems = {
        "linux": ("Linux", "linux_release.x86_64", f"{slug}.x86_64", ""),
        "windows": (
            "Windows Desktop",
            "windows_release_x86_64.exe",
            f"{slug}.exe",
            "codesign/enable=false\napplication/modify_resources=false",
        ),
    }
    wanted = [s for s in job["systems"] if s in systems]
    (game / "export_presets.cfg").write_text(
        "\n".join(
            PRESET.format(
                i = i,
                name = s,
                platform = systems[s][0],
                template = KIT / "templates" / systems[s][1],
                more = systems[s][3],
            )
            for i, s in enumerate(wanted)
        ),
        encoding = "utf-8",
    )
    found, files = [], []
    hidden_from_engine(game / "build")
    for system in wanted:
        folder = game / "build" / system
        shutil.rmtree(folder, ignore_errors = True)
        folder.mkdir(parents = True)
        program = folder / systems[system][2]
        code, out = godot(
            ["--headless", "--path", str(game), "--export-release", system, str(program)], 900
        )
        if not program.is_file():
            found += errors(out) or [f"{system}: nothing was exported (exit {code})"]
            continue
        program.chmod(0o755)
        packed = game / "build" / f"{slug}-{system}.zip"
        zip_folder(folder, packed, slug)
        files.append(
            {
                "system": system,
                "program": str(program),
                "zip": str(packed),
                "size_mb": round(packed.stat().st_size / 1e6),
            }
        )
    if "linux" in wanted and not found:
        # The exported program itself must start, not only the project.
        code, out = godot_exported(game / "build" / "linux" / systems["linux"][2])
        if code != 0:
            found.append(
                f"the exported Linux game does not start (exit {code}): {' '.join(errors(out)[:3])}"
            )
    return {"ok": not found, "errors": found, "files": files}


def godot_exported(program: Path) -> tuple[int, str]:
    done = subprocess.run(
        [str(program), "--headless", "--quit-after", "90"],
        stdin = subprocess.DEVNULL,
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 120,
    )
    bad = [e for e in errors(done.stdout) if "res://" in e or "SCRIPT" in e or "missing" in e]
    return (done.returncode or (1 if bad else 0)), done.stdout


def zip_folder(folder: Path, target: Path, top: str) -> None:
    import zipfile
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel = 6) as made:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                entry = zipfile.ZipInfo.from_file(
                    path, f"{top}/{path.relative_to(folder).as_posix()}"
                )
                entry.compress_type = zipfile.ZIP_DEFLATED
                with open(path, "rb") as handle, made.open(entry, "w") as out:
                    shutil.copyfileobj(handle, out)


JOBS = {
    "new": new,
    "bring": bring,
    "build": build,
    "probe": probe,
    "model": model,
    "export": export,
}

if __name__ == "__main__":
    task = json.loads(sys.stdin.read())
    try:
        say(**{"ok": True, **JOBS[task["do"]](task)})
    except Stop as stop:
        say(ok = False, errors = [str(stop)])
