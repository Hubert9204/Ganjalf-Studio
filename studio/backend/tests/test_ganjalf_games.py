# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games (core/games/): the tool, its pinned install, the project checks and the sample game.

Tests that start Godot and Blender run only where the kit is installed: GANJALF_TEST_GAMEKIT names the
folder given as GANJALF_APPS_HOME at install.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import re
import struct
import sys
import zipfile
from pathlib import Path

import pytest

from core.creative.apps.contract import CapabilityError
from core.games import guide, install, polyhaven, service

TEMPLATE = Path(install.__file__).parent / "template"
OPEN_WORLD = TEMPLATE / "open_world"
KIT = os.environ.get("GANJALF_TEST_GAMEKIT")
needs_kit = pytest.mark.skipif(not KIT, reason = "the game kit is not installed here")


def toolkit(name: str):
    """A toolkit script as a module: they are run by path, not imported by the backend."""
    spec = importlib.util.spec_from_file_location(f"games_{name}", install.TOOLKIT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sample_library() -> dict:
    """Every model name the sample game, the layouts and the plants use."""
    words = (OPEN_WORLD / "game.json").read_text(encoding = "utf-8")
    words += (install.TOOLKIT / "worldgen.py").read_text(encoding = "utf-8")
    names = set(re.findall(r'"([A-Za-z_]+/[A-Za-z0-9_]+|[a-z][A-Za-z_]+)"', words))
    names |= {"dungeon/chest"} | {
        f"halloween/{n}" for n in ("grave_A", "grave_B", "gravestone", "gravemarker_A")
    }
    # The dungeon's pieces are named without their pack there.
    names |= {f"dungeon/{n}" for n in names if "/" not in n}
    return {"packs": {}, "models": {n: {"scale": 1, "size": [1, 1, 1]} for n in names}}


# ---------------------------------------------------------------- when it is offered


@pytest.mark.parametrize(
    "asked",
    [
        "crea un gioco open world",
        "vorrei dei giochi 3D",
        "fammi un videogioco di pirati",
        "Make a 3D game with dragons",
        "un gdr fantasy",
        "progetto Godot",
        # The ways people really say it, and the other languages of the interface.
        "ciao! vorrei un giochino per mio nipote, si gioca con la tastiera",
        "un minigioco con una lumaca",
        "mi fai due giochetti per il telefono?",
        "ein kleines Weltraumspiel, bitte",
        "quiero un videojuego de carreras",
        "un jueguito para mi hija",
        "un petit jeu de plateforme",
        "um joguinho de corrida",
        "een spelletje voor mijn zoon",
        "zrób mi małą grę",
        "chci jednoduchou hru",
        "bana bir oyun yap",
        "сделай игру про космос",
        "зроби гру про космос",
        "我想做一個遊戲",
        "간단한 게임 만들어줘",
        "أريد لعبة سباق",
        "एक गेम बनाओ",
    ],
)
def test_a_chat_about_a_game_gets_the_tool(asked, tmp_path):
    assert service.pertinent(asked, str(tmp_path))


@pytest.mark.parametrize(
    "asked",
    [
        "zum Beispiel eine Liste sortieren",
        "monta il video a 30 fps",
        "which platform does this script need?",
        "il gioiello di mia nonna",
        "a gray background",
        "please check the spelling",
    ],
)
def test_words_that_only_look_like_a_game_do_not(asked, tmp_path):
    assert not service.pertinent(asked, str(tmp_path))


def test_other_chats_do_not_get_it_but_a_folder_with_a_game_does(tmp_path):
    assert not service.pertinent("scrivi una funzione che ordina una lista", str(tmp_path))
    (tmp_path / "isola").mkdir()
    (tmp_path / "isola" / "project.godot").write_text("", encoding = "utf-8")
    assert service.pertinent("sistema il bug", str(tmp_path))


def test_the_prompt_says_games_are_not_python_scripts():
    backend = Path(install.__file__).parents[2]
    source = (backend / "routes/inference_parts/chat_prompting.py").read_text(encoding = "utf-8")
    assert '"game_studio" in tool_names' in source and "not with a Python or HTML script" in source


def test_without_the_kit_the_answer_says_where_to_install_it(tmp_path, monkeypatch):
    monkeypatch.setenv("GANJALF_APPS_HOME", str(tmp_path / "apps"))
    monkeypatch.setattr(install, "supported", lambda: None)
    said = service.tool({"action": "new", "title": "Isola"}, str(tmp_path))
    assert said.startswith("Error") and "Creative Studio, Applications" in said
    # The guides are readable before that, so the agent can plan.
    assert "world.json" in service.tool({"action": "guide", "topic": "world"}, str(tmp_path))


def test_every_guide_topic_exists_and_names_only_real_actions():
    actions = service.TOOL["function"]["parameters"]["properties"]["action"]["enum"]
    for topic, text in guide.TOPICS.items():
        assert len(text) > 500, topic
        for named in re.findall(r"\baction (\w+)", text):
            assert named in actions, (topic, named)


# ---------------------------------------------------------------- arguments


def test_steps_are_checked_before_the_engine_starts():
    steps = service._steps(
        [{"at": "Borgo"}, {"do": "hold", "keys": "forward", "seconds": 900}], pictures = True
    )
    assert steps[0]["do"] == "shot" and steps[0]["name"]
    assert steps[1]["keys"] == ["forward"] and steps[1]["seconds"] == 60
    with pytest.raises(CapabilityError, match = "no pictures"):
        service._steps([{"do": "shot"}], pictures = False)
    with pytest.raises(CapabilityError, match = "needs key"):
        service._steps([{"do": "press"}], pictures = True)
    with pytest.raises(CapabilityError, match = "at most 8 pictures"):
        service._steps([{"do": "shot"}] * 9, pictures = True)


def test_a_picture_name_cannot_leave_its_folder():
    step = service._steps([{"do": "shot", "name": "../../etc/passwd"}], pictures = True)[0]
    assert "/" not in step["name"] and ".." not in step["name"]


def test_a_game_folder_that_is_a_link_is_refused(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "project.godot").write_text("", encoding = "utf-8")
    work = tmp_path / "work"
    work.mkdir()
    try:
        (work / "isola").symlink_to(outside, target_is_directory = True)
    except OSError:
        pytest.skip("no links here")
    with pytest.raises(CapabilityError):
        service._game({"game": "isola"}, str(work))


# ---------------------------------------------------------------- the install


def test_a_game_made_with_an_older_name_is_still_found(tmp_path):
    """ "Valdane---Cronache" could not be checked nor exported again once hyphens were joined."""
    old = tmp_path / "Valdane---Cronache"
    for game in (old, tmp_path / "aldoria"):
        game.mkdir()
        (game / "project.godot").write_text("", encoding = "utf-8")
    for name in ("Valdane---Cronache", "Valdane-Cronache", "valdane---cronache/"):
        assert service._game({"game": name}, str(tmp_path)) == old
    with pytest.raises(CapabilityError, match = "there is no game in Valdane; there is"):
        service._game({"game": "Valdane"}, str(tmp_path))


def test_every_piece_is_pinned():
    lengths = {"sha256": 64, "sha512": 128}
    for url, algorithm, digest in install.FILES.values():
        assert url.startswith("https://") and re.fullmatch(
            rf"[0-9a-f]{{{lengths[algorithm]}}}", digest
        )
    for _repo, commit, digest in install.PACKS.values():
        assert re.fullmatch(r"[0-9a-f]{40}", commit) and re.fullmatch(r"[0-9a-f]{64}", digest)
    lock = (install.TOOLKIT / "env-linux-64.lock").read_text(encoding = "utf-8").split("@EXPLICIT")[1]
    lines = lock.split()
    assert len(lines) > 50
    for line in lines:
        assert re.fullmatch(
            r"https://conda\.anaconda\.org/conda-forge/(linux-64|noarch)/\S+#sha256:[0-9a-f]{64}",
            line,
        ), line


def test_a_wrong_file_is_not_installed(tmp_path, monkeypatch):
    class Answer(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(
        install.urllib.request, "urlopen", lambda *_a, **_k: Answer(b"something else")
    )
    with pytest.raises(install.InstallError, match = "not the pinned file"):
        install._fetch("https://example.org/x.zip", tmp_path / "x.zip", "sha256", "0" * 64)
    assert not (tmp_path / "x.zip").exists()


def test_an_install_that_stops_leaves_nothing_behind(tmp_path, monkeypatch):
    monkeypatch.setenv("GANJALF_APPS_HOME", str(tmp_path))
    monkeypatch.setattr(install, "supported", lambda: None)
    monkeypatch.setattr(install.shutil, "disk_usage", lambda _p: type("D", (), {"free": 1 << 40})())

    def first(top, _work):
        (top / "a").write_text("x", encoding = "utf-8")

    def second(_top, _work):
        raise install.InstallError("the download stopped")

    monkeypatch.setattr(install, "_STEPS", (first, second))
    with pytest.raises(install.InstallError, match = "the download stopped"):
        install.install()
    assert install.installed() is None and not Path(install.folder()).exists()
    assert install.progress() == {}
    monkeypatch.setattr(install, "_STEPS", (first,))
    assert install.install()["version"] == install.VERSION
    assert install.installed() is not None


def test_new_models_of_ours_do_not_ask_for_the_downloads_again(tmp_path, monkeypatch):
    monkeypatch.setenv("GANJALF_APPS_HOME", str(tmp_path))
    monkeypatch.setattr(install, "supported", lambda: None)
    monkeypatch.setattr(install.shutil, "disk_usage", lambda _p: type("D", (), {"free": 1 << 40})())
    ran: list[str] = []
    monkeypatch.setattr(install, "_make", lambda _top, _work: ran.append("make"))
    monkeypatch.setattr(install, "_STEPS", (lambda _t, _w: ran.append("download"),))
    install.install()
    before = install._identity()
    monkeypatch.setattr(install, "_identity", lambda: {**before, "made": "new"})
    assert install.installed() is None and install.refreshable()
    install.install()
    assert ran == ["download", "make"] and install.installed()["made"] == "new"
    monkeypatch.setattr(install, "_identity", lambda: {**before, "pins": "new"})
    assert not install.refreshable()
    install.install()
    assert ran[-1] == "download"


def test_only_the_needed_templates_are_taken_from_the_remote_zip(tmp_path, monkeypatch):
    import hashlib

    made = io.BytesIO()
    wanted = {
        "linux_release.x86_64": b"linux" * 500,
        "windows_release_x86_64.exe": b"windows" * 500,
    }
    with zipfile.ZipFile(made, "w", zipfile.ZIP_DEFLATED) as packed:
        packed.writestr("templates/other", os.urandom(90_000))
        for name, data in wanted.items():
            packed.writestr(f"templates/{name}", data)
    remote, read = made.getvalue(), []

    def part(_url, start, end):
        read.append(end - start + 1)
        return remote[max(start, 0) : end + 1], len(remote)

    monkeypatch.setattr(install, "_range", part)
    monkeypatch.setattr(
        install, "TEMPLATES", {n: hashlib.sha256(d).hexdigest() for n, d in wanted.items()}
    )
    install._templates(tmp_path / "templates")
    assert {p.name: p.read_bytes() for p in (tmp_path / "templates").iterdir()} == wanted
    assert sum(read) < len(remote)
    monkeypatch.setattr(install, "TEMPLATES", {"linux_release.x86_64": "0" * 64})
    with pytest.raises(install.InstallError, match = "not the pinned one"):
        install._templates(tmp_path / "again")


def test_the_install_route_starts_it_and_the_list_shows_how_far_it_is(monkeypatch):
    from core.creative.apps import registry

    monkeypatch.setattr(install, "supported", lambda: None)
    monkeypatch.setattr(install, "progress", lambda: {"stage": "Blender", "step": 4, "steps": 7})
    entry = registry.game_kit()
    assert entry["installing"] == {"stage": "Blender", "step": 4, "steps": 7}
    assert entry["installable"] is False and entry["installed"] is False


# ---------------------------------------------------------------- Poly Haven


def fake_haven(
    monkeypatch,
    tmp_path,
    listed: dict,
    data: bytes = b"picture",
) -> list[str]:
    monkeypatch.setenv("GANJALF_APPS_HOME", str(tmp_path / "apps"))
    catalogue = {
        "forest_floor": {
            "name": "Forest Floor",
            "type": 1,
            "tags": ["moss"],
            "categories": [],
            "authors": {"Rob": "All"},
            "download_count": 9,
        },
        "old_barrel": {
            "name": "Old Barrel",
            "type": 2,
            "tags": ["wood"],
            "categories": [],
            "authors": {},
            "download_count": 5,
        },
    }
    asked: list[str] = []

    class Answer(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def urlopen(request, timeout = None):
        asked.append(request.full_url)
        assert "Ganjalf" in request.get_header("User-agent")
        if request.full_url.endswith("/assets"):
            return Answer(json.dumps(catalogue).encode())
        if "/files/" in request.full_url:
            return Answer(json.dumps(listed).encode())
        return Answer(data)

    monkeypatch.setattr(polyhaven.urllib.request, "urlopen", urlopen)
    return asked


def test_a_texture_is_checked_and_becomes_the_ground(tmp_path, monkeypatch):
    import hashlib

    md5 = hashlib.md5(b"picture").hexdigest()
    entry = lambda n: {
        "1k": {"jpg": {"url": f"https://dl.polyhaven.org/{n}.jpg", "md5": md5, "size": 7}}
    }
    fake_haven(
        monkeypatch, tmp_path, {"Diffuse": entry("d"), "nor_gl": entry("n"), "Rough": entry("r")}
    )
    assert polyhaven.find("moss forest")[0]["id"] == "forest_floor"
    got = polyhaven.bring("forest_floor", "grass")
    assert [t for _, t in got["files"]] == [
        ".ganjalf/photos/grass_diff.jpg",
        ".ganjalf/photos/grass_nor_gl.jpg",
        ".ganjalf/photos/grass_rough.jpg",
    ]
    assert "Powered by Poly Haven" in got["credit"] and "Rob" in got["credit"]


def test_poly_haven_cannot_point_elsewhere_or_out_of_the_folder(tmp_path, monkeypatch):
    import hashlib

    md5 = hashlib.md5(b"picture").hexdigest()
    bad = {"Diffuse": {"1k": {"jpg": {"url": "https://evil.example/d.jpg", "md5": md5, "size": 7}}}}
    fake_haven(monkeypatch, tmp_path, bad)
    with pytest.raises(CapabilityError, match = "not its own server"):
        polyhaven.bring("forest_floor")
    ok = {"url": "https://dl.polyhaven.org/x.gltf", "md5": md5, "size": 7}
    fake_haven(
        monkeypatch, tmp_path, {"gltf": {"1k": {"gltf": {**ok, "include": {"../../x": ok}}}}}
    )
    with pytest.raises(CapabilityError, match = "outside its folder"):
        polyhaven.bring("old_barrel")
    damaged = {"Diffuse": {"1k": {"jpg": {**ok, "md5": "0" * 32}}}}
    fake_haven(monkeypatch, tmp_path, damaged)
    with pytest.raises(CapabilityError, match = "did not arrive whole"):
        polyhaven.bring("forest_floor")


# ---------------------------------------------------------------- the project's files


def make_game(tmp_path: Path, **changes) -> Path:
    game = tmp_path / "isola"
    game.mkdir()
    for name in ("game.json", "world.json"):
        data = json.loads((OPEN_WORLD / name).read_text(encoding = "utf-8"))
        for path, value in changes.get(name.split(".")[0], {}).items():
            spot = data
            *way, last = path.split("/")
            for key in way:
                spot = spot[int(key)] if isinstance(spot, list) else spot[key]
            spot[int(last) if isinstance(spot, list) else last] = value
        (game / name).write_text(json.dumps(data, ensure_ascii = False), encoding = "utf-8")
    return game


def test_the_sample_game_is_right(tmp_path):
    check = toolkit("validate").Check(make_game(tmp_path), sample_library())
    assert check.run() == []
    assert "adventurers/Knight" in check.used


@pytest.mark.parametrize(
    "path, value, expected",
    [
        ("creatures/wolf/model", "wulf", "did you mean wolf"),
        ("spawns/0/place", "Colle", 'no place in world.json called "Colle"'),
        ("spawns/0/creature", "skeletron", "did you mean skeleton"),
        ("quests/vento/steps/1/target", "drago", 'no creature "drago"'),
        ("quests/vento/giver", "aida", "did you mean ada"),
        ("ending/after", "fine", 'no quest "fine"'),
        ("characters/ada/offset", [1], "offset is [x, z]"),
        ("items", ["spada"], "items must be an object of objects"),
    ],
)
def test_a_mistake_is_named_with_what_was_probably_meant(tmp_path, path, value, expected):
    problems = (
        toolkit("validate").Check(make_game(tmp_path, game = {path: value}), sample_library()).run()
    )
    assert any(expected in p for p in problems), problems


def test_a_hand_can_hold_a_model_of_the_library(tmp_path):
    """Asked for a girl with a sword, the game had a knight: no woman of the kit carries one."""
    given = {"player/hold": ["adventurers/sword_2handed"], "items/sword/hold": ["dungeon/torch"]}
    library = sample_library()
    for name in ("adventurers/sword_2handed", "dungeon/torch"):
        library["models"].setdefault(name, {"size": [1, 1, 1], "file": f"{name}.glb"})
    check = toolkit("validate").Check(make_game(tmp_path, game = given), library)
    assert check.run() == []
    assert {"adventurers/sword_2handed", "dungeon/torch"} <= check.used  # brought into the game
    wrong = tmp_path / "other"
    wrong.mkdir()
    game = make_game(wrong, game = {"player/hold": ["adventurers/swrd"]})
    assert any("player.hold" in p for p in toolkit("validate").Check(game, library).run())


def test_the_engines_complaints_become_one_line_each_with_the_place():
    runner = toolkit("runner")
    out = (
        "ERROR: 4 RID allocations of type 'X' were leaked at exit.\n"
        "SCRIPT ERROR: Invalid call. Nonexistent function 'x'.\n"
        "          at: ready (res://game/game.gd:4)\n" * 2 + "WARNING: something mild\n"
    )
    assert runner.errors(out) == [
        "Invalid call. Nonexistent function 'x'. (game/game.gd:4) [2 times]"
    ]


def test_a_new_project_never_covers_files_that_are_there(tmp_path):
    runner = toolkit("runner")
    made = runner.new({"game": str(tmp_path / "isola"), "kind": "open_world", "title": 'La "Rosa"'})
    assert {"project.godot", "game.json", "world.json", "game/game.gd"} <= set(made["files"])
    assert 'config/name="La \\"Rosa\\""' in (tmp_path / "isola" / "project.godot").read_text(
        encoding = "utf-8"
    )
    with pytest.raises(runner.Stop, match = "already has files"):
        runner.new({"game": str(tmp_path / "isola"), "kind": "blank"})


def test_a_game_made_earlier_gets_the_kits_corrections_but_keeps_its_own_changes(
    tmp_path, monkeypatch
):
    runner = toolkit("runner")
    game = tmp_path / "isola"
    runner.new({"game": str(game), "kind": "open_world"})
    assert runner.refresh_kit(game) == []
    # A later Ganjalf: another template, with two corrected files.
    later = tmp_path / "later" / "template" / "open_world"
    import shutil

    shutil.copytree(OPEN_WORLD, later)
    for name in ("kit/actor.gd", "kit/hud.gd"):
        with open(later / name, "a", encoding = "utf-8") as handle:
            handle.write("# corrected\n")
    with open(game / "kit/hud.gd", "a", encoding = "utf-8") as handle:
        handle.write("# the agent's own\n")
    monkeypatch.setattr(runner, "HERE", tmp_path / "later" / "toolkit")
    assert runner.refresh_kit(game) == ["kit/actor.gd"]
    assert "# corrected" in (game / "kit/actor.gd").read_text(encoding = "utf-8")
    assert "# corrected" not in (game / "kit/hud.gd").read_text(encoding = "utf-8")
    assert runner.refresh_kit(game) == []


def test_a_sample_can_be_rewritten_whole_and_a_refused_text_is_kept(tmp_path):
    from core.inference import tools

    runner = toolkit("runner")
    runner.new({"game": str(tmp_path / "isola"), "kind": "open_world"})
    target = str(tmp_path / "isola" / "game.json")
    mine = json.dumps({"title": "x" * 3000})
    assert "Error" not in tools._edit_file_create(target, mine, "game.json", "\n", str(tmp_path))
    assert Path(target).read_text(encoding = "utf-8") == mine
    # Now it is the author's own: refused, but the ten minutes of writing are not thrown away.
    other = json.dumps({"title": "y" * 3000})
    said = tools._edit_file_create(target, other, "game.json", "\n", str(tmp_path))
    assert said.startswith("Error") and Path(target).read_text(encoding = "utf-8") == mine
    source, destination = re.search(r"mv (\S+) (\S+)$", said).groups()
    assert (tmp_path / source).read_text(encoding = "utf-8") == other
    assert destination == "isola/game.json"


def test_a_downloaded_file_cannot_be_put_outside_the_game(tmp_path):
    runner = toolkit("runner")
    game = tmp_path / "isola"
    runner.new({"game": str(game), "kind": "blank"})
    (tmp_path / "x.jpg").write_bytes(b"x")
    with pytest.raises(runner.Stop, match = "outside the game"):
        runner.bring({"game": str(game), "files": [[str(tmp_path / "x.jpg"), "../x2.jpg"]]})
    runner.bring(
        {
            "game": str(game),
            "files": [[str(tmp_path / "x.jpg"), "assets/x.jpg"]],
            "credit": "- X, CC0",
        }
    )
    assert "- X, CC0" in (game / "CREDITS.md").read_text(encoding = "utf-8")


# ---------------------------------------------------------------- the land


@pytest.fixture(scope = "module")
def worldgen():
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("PIL")
    return toolkit("worldgen")


def test_a_world_is_the_same_every_time_and_its_places_are_dry_and_joined(tmp_path, worldgen):
    import hashlib

    game = make_game(tmp_path, world = {"size_km": 1, "terrain/mountains": 60})
    first = worldgen.build(game, sample_library())
    names = [
        p["name"] for p in json.loads((game / "world.json").read_text(encoding = "utf-8"))["places"]
    ]
    assert [p["name"] for p in first["places"]] == names
    assert all(p["height"] >= 2 for p in first["places"])
    assert first["plants"] > 500 and first["props"] > 80 and first["roads_m"] > 200
    size = (game / "world" / "height.bin").stat().st_size
    assert size == 1024 * 1024 * 4 == (game / "world" / "control.bin").stat().st_size
    plants = (game / "world" / "plants.bin").read_bytes()
    assert len(plants) == first["plants"] * struct.calcsize("<5f")
    before = hashlib.sha256(plants).hexdigest()
    assert worldgen.build(game, sample_library()) == first
    assert hashlib.sha256((game / "world" / "plants.bin").read_bytes()).hexdigest() == before


@pytest.mark.parametrize("seed", [3, 11, 21, 40])
def test_a_place_on_a_hilltop_is_above_what_surrounds_it(tmp_path, worldgen, seed):
    """Asked for by a user: "una in cima alla collina"."""
    import numpy as np

    game = make_game(
        tmp_path,
        world = {
            "size_km": 1.5,
            "seed": seed,
            "terrain/hills": 60,
            "places/1/near": "hilltop",
            "places/1/kind": "custom",
        },
    )
    built = worldgen.build(game, sample_library())
    name = json.loads((game / "world.json").read_text(encoding = "utf-8"))["places"][1]["name"]
    hill = next(p for p in built["places"] if p["name"] == name)
    n = built.get("size") or 1024
    height = np.frombuffer((game / "world" / "height.bin").read_bytes(), "<f4").reshape(n, n)
    spacing = 1500 / (n - 1)
    row, col = (int((hill["at"][k] + 750) / spacing) for k in (1, 0))
    ring = [
        height[
            min(max(int(row + 130 / spacing * math.sin(a)), 0), n - 1),
            min(max(int(col + 130 / spacing * math.cos(a)), 0), n - 1),
        ]
        for a in np.linspace(0, 2 * math.pi, 24, endpoint = False)
    ]
    assert hill["height"] > float(np.median(ring)) + 6
    assert sum(hill["height"] > h for h in ring) >= 18


@pytest.mark.parametrize(
    "path, value, expected",
    [
        ("size_km", 50, "size_km must be a number from 0.5 to 8"),
        ("places/0/kind", "city", "kind must be one of"),
        ("places/1/near", "Atlantide", "near is"),
        ("places/0/props", [{"asset": "nave", "at": [0, 0]}], 'no model "nave"'),
        ("start", "Atlantide", 'no place called "Atlantide"'),
        ("roads", [["Borgo Vento", "Nulla"]], "not a pair of place names"),
    ],
)
def test_an_impossible_world_says_why(tmp_path, worldgen, path, value, expected):
    game = make_game(
        tmp_path, world = {"size_km": 1, path: value} if path != "size_km" else {path: value}
    )
    with pytest.raises(worldgen.WorldError, match = re.escape(expected)):
        worldgen.build(game, sample_library())


# ---------------------------------------------------------------- the real engine


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.setenv("GANJALF_APPS_HOME", KIT or "")
    work = tmp_path / "work"
    work.mkdir()
    return str(work)


def answer(workdir: str, **arguments) -> dict:
    said = service.tool(arguments, workdir)
    return json.loads(said.removeprefix("Error: "))


@needs_kit
def test_the_sample_quest_can_be_played_in_the_sandbox(workdir):
    assert answer(workdir, action = "new", title = "Isola")["ok"]
    played = answer(
        workdir,
        action = "check",
        steps = [
            {"do": "call", "code": 'Game.start_quest("vento")'},
            {"do": "goto", "at": "Colle dei Morti"},
            {"do": "wait", "seconds": 1},
            *[{"do": "call", "code": 'Game._advance("kill", "skeleton", 1)'}] * 3,
            {"do": "call", "code": 'Game.give("crystal")'},
            {"do": "call", "code": "Game.quests"},
        ],
    )
    assert played["ok"], played
    assert played["played"]["quests"]["vento"]["step"] == 3
    assert played["played"]["player"]["place"] == "Colle dei Morti"


@needs_kit
def test_a_conversation_is_played_line_by_line_and_test_code_may_wait(workdir):
    """Seen on a real run: a model pressed the key by guess and called get_tree(), which was not there."""
    assert answer(workdir, action = "new", title = "Isola")["ok"]
    played = answer(
        workdir,
        action = "check",
        steps = [
            {"do": "talk", "to": "ada", "choice": 0},
            {"do": "call", "code": 'return Game.quest_active("vento")'},
            {"do": "call", "code": "await get_tree().process_frame\nreturn get_tree().paused"},
            {"do": "talk", "to": "nessuno"},
        ],
    )
    assert played["ok"], played
    notes = "\n".join(played["played"].get("notes") or played.get("notes") or [])
    assert "Sei arrivato dal mare" in notes and "> Ci penso io" in notes
    assert "= true" in notes and "= false" in notes
    assert "nobody is called nessuno" in notes
    assert "needs to" in service.tool(
        {"action": "check", "game": "Isola", "steps": [{"do": "talk"}]}, workdir
    )


@needs_kit
def test_a_companion_follows_warns_fights_and_is_saved(workdir):
    """Asked for by a user: "un cagnolino che la segue sempre e abbaia quando c'e' un nemico"."""
    assert answer(workdir, action = "new", title = "Isola")["ok"]
    path = Path(workdir, "Isola", "game.json")
    data = json.loads(path.read_text(encoding = "utf-8"))
    data["creatures"]["puppy"] = {
        "name": "Birba",
        "model": "wolf",
        "scale": 0.6,
        "speed": 5,
        "damage": 30,
    }
    data["companions"] = ["gatto"]
    path.write_text(json.dumps(data), encoding = "utf-8")
    assert any('no creature "gatto"' in p for p in answer(workdir, action = "check")["problems"])
    data["companions"] = ["puppy"]
    path.write_text(json.dumps(data), encoding = "utf-8")
    rules = Path(workdir, "Isola", "game", "game.gd")
    rules.write_text(
        "extends Node\nvar heard := 0\nfunc warned(_friend: Actor, _foe: Actor) -> void:\n\theard += 1\n",
        encoding = "utf-8",
    )
    far = "return Game.friends.puppy.global_position.distance_to(Game.player.global_position) < 6.0"
    played = answer(
        workdir,
        action = "check",
        steps = [
            {"do": "start"},
            {"do": "wait", "seconds": 1},
            {"do": "call", "code": far},
            {"do": "goto", "at": "Rovine Antiche"},
            {"do": "wait", "seconds": 1},
            {"do": "call", "code": far},
            {"do": "hold", "keys": ["forward"], "seconds": 4},
            {"do": "call", "code": far},
            {
                "do": "call",
                "code": "Game.friends.puppy.damage(500, Vector3.ZERO)\nreturn Game.friends.puppy.alive",
            },
            {
                "do": "call",
                "code": 'Game.flag("x", 1)\nvar foe := Game.spawn("skeleton", Game.player.global_position + Vector3(5, 0, 0))\nfoe.set_meta("mine", true)',
            },
            {"do": "wait", "seconds": 8},
            {"do": "call", "code": 'return "heard %s" % (Game.rules.heard > 0)'},
            {
                "do": "call",
                "code": 'return "left %d" % get_tree().get_nodes_in_group("creatures").filter(func(a: Actor) -> bool: return a.has_meta("mine") and a.health >= a.most_health).size()',
            },
            {
                "do": "call",
                "code": 'Game.save_game()\nGame.part_from("puppy")\nreturn Game.friends.size()',
            },
            {"do": "call", "code": "Game.load_game()\nreturn Game.friends.keys()"},
        ],
    )
    assert played["ok"], played
    notes = "\n".join(played["played"].get("notes") or played.get("notes") or [])
    assert notes.count("< 6.0 = true") == 3 and "alive = true" in notes, notes
    assert "= heard true" in notes and "= left 0" in notes, notes
    assert "size() = 0" in notes and '["puppy"]' in notes, notes


@needs_kit
def test_a_script_mistake_comes_back_with_file_and_line(workdir):
    answer(workdir, action = "new", title = "Isola")
    rules = Path(workdir, "Isola", "game", "game.gd")
    rules.write_text('extends Node\nfunc ready() -> void:\n\tvar x: int = "a"\n', encoding = "utf-8")
    found = answer(workdir, action = "check")
    assert found["ok"] is False and any("(game/game.gd:3)" in e for e in found["errors"])


@needs_kit
def test_a_blender_model_is_made_and_photographed(workdir):
    answer(workdir, action = "new", game = "prova", kind = "blank")
    made = answer(
        workdir,
        action = "model",
        name = "cassa",
        code = 'model = [kit.box((1, 1, 1), (0, 0, 0), "#aa7744")]',
    )
    assert made["ok"], made
    assert made["about"]["size_m"] == {"wide": 1.0, "tall": 1.0, "deep": 1.0}
    assert Path(workdir, made["pictures"][0]).stat().st_size > 5000


@needs_kit
def test_a_dungeon_a_shop_and_a_spell_work(workdir):
    answer(workdir, action = "new", title = "Isola")
    played = answer(
        workdir,
        action = "check",
        steps = [
            {"do": "goto", "at": "Cripta del Vento"},
            {"do": "wait", "seconds": 1},
            {"do": "call", "code": 'Game.give("coin", 70)'},
            {"do": "call", "code": 'Game.open_shop("bruno")'},
            {"do": "call", "code": "Game.hud._choose(1)"},
            {"do": "call", "code": "Game.hud._choose(2)"},
            {"do": "wait", "seconds": 0.3},
            {"do": "call", "code": 'Game.player.wield("wand")'},
            {"do": "press", "key": "attack"},
        ],
    )
    assert played["ok"], played
    assert played["played"]["player"]["place"] == "Cripta del Vento"
    assert played["played"]["items"]["wand"] == 1 and played["played"]["items"]["coin"] == 10


@needs_kit
def test_the_role_playing_calls_work(workdir):
    answer(workdir, action = "new", title = "Isola")
    data = Path(workdir, "Isola", "game.json")
    game = json.loads(data.read_text(encoding = "utf-8"))
    game["player"]["targeting"] = True
    game["creatures"]["skeleton"].update(level = 12, health = 5000)
    data.write_text(json.dumps(game), encoding = "utf-8")
    Path(workdir, "Isola", "game", "game.gd").write_text(
        "extends Node\n"
        "func started() -> void:\n"
        '\tGame.hud.add_bar("mp", Color.BLUE, func() -> float: return 0.5)\n'
        '\tGame.hud.set_hotbar([{"name": "Fuoco", "use": func() -> void: Game.flag("fired", true)}])\n'
        "\tGame.player.glow(Color.BLUE, 2.0)\n"
        "func strike(_amount: float, _foe: Actor) -> float:\n\treturn 100.0\n"
        "func hurt(_amount: float, _from: Vector3) -> float:\n\treturn 0.0\n"
        "func forge() -> void:\n"
        '\tvar c := Game.hud.window("Fucina")\n\tGame.hud.row(c, "Incanta", func() -> void: pass)\n'
        "\tGame.hud.resume()\n",  # a slip models make: it must not close what was just filled
        encoding = "utf-8",
    )
    played = answer(
        workdir,
        action = "check",
        steps = [
            {"do": "goto", "at": "Colle dei Morti"},
            {"do": "wait", "seconds": 1},
            {"do": "press", "key": "target"},
            {"do": "call", "code": "Game.player.target.damage(1.0, Game.player.global_position)"},
            {"do": "call", "code": "Game.player.target.health"},
            {"do": "press", "key": "attack"},
            {"do": "wait", "seconds": 6},
            {"do": "call", "code": "return Game.player.target.health < 4900"},
            {"do": "call", "code": "Game.rules.forge()"},
            {"do": "wait", "seconds": 0.2},
            {"do": "call", "code": "Game.hud._open"},
            {"do": "call", "code": "Game.hud.resume()"},
            {"do": "wait", "seconds": 0.2},
            {"do": "call", "code": 'Game.hud._open + "closed"'},
        ],
    )
    assert played["ok"], played
    notes = [str(n) for n in played["played"]["notes"]]
    assert any("health = 4900" in n for n in notes), played
    # One press of attack walks up to the target and goes on striking.
    assert any("< 4900 = true" in n for n in notes), played
    assert "Game.hud._open = window" in notes, played
    assert 'Game.hud._open + "closed" = closed' in notes, played
    assert played["played"]["player"]["health"] == 100


@needs_kit
def test_a_land_without_grass_starts(workdir):
    answer(workdir, action = "new", title = "Isola")
    world = Path(workdir, "Isola", "world.json")
    data = json.loads(world.read_text(encoding = "utf-8"))
    data["nature"] = {
        "forest": 0,
        "grass": False,
        "species": [{"assets": ["cactus_a"], "where": "anywhere"}],
    }
    world.write_text(json.dumps(data), encoding = "utf-8")
    played = answer(workdir, action = "check")
    assert played["ok"], played


@needs_kit
def test_the_exported_program_is_there_for_both_systems(workdir):
    answer(workdir, action = "new", game = "prova", kind = "blank")
    made = answer(workdir, action = "export")
    assert made["ok"], made
    assert {f["system"] for f in made["files"]} == {"linux", "windows"}
    assert all(Path(workdir, f["zip"]).is_file() for f in made["files"])
    # The finished program was started in a window, not only the project.
    from PIL import Image

    with Image.open(Path(workdir, made["exported_program"])) as seen:
        assert seen.size == (960, 540)
        assert len(seen.convert("RGB").getcolors(960 * 540)) > 8


@needs_kit
def test_an_exported_program_that_breaks_when_it_starts_is_told(workdir):
    answer(workdir, action = "new", game = "prova", kind = "blank")
    main = Path(workdir, "prova", "main.gd")
    code = main.read_text(encoding = "utf-8")
    # Only the finished program has this feature: the project itself starts well.
    broken = 'func _ready() -> void:\n\tif OS.has_feature("template"):\n\t\tOS.crash("x")\n'
    main.write_text(code.replace("func _ready() -> void:\n", broken), encoding = "utf-8")
    made = answer(workdir, action = "export", systems = ["linux"])
    assert not made["ok"] and "does not start" in " ".join(made["errors"]), made


def test_a_reward_that_is_no_item_needs_a_rule_that_pays_it(tmp_path):
    game = make_game(tmp_path)
    data = json.loads((game / "game.json").read_text(encoding = "utf-8"))
    data["quests"] = {
        "q": {
            "name": "Q",
            "auto": True,
            "steps": [{"kind": "custom", "text": "t"}],
            "reward": {"xp": 9},
        }
    }
    (game / "game.json").write_text(json.dumps(data), encoding = "utf-8")

    def told():
        check = toolkit("validate").Check(game, sample_library())
        check.run()
        return [p for p in check.problems if "xp" in p]

    assert told()
    (game / "game").mkdir(exist_ok = True)
    (game / "game" / "game.gd").write_text(
        'extends Node\nfunc reward(id: String, n: int) -> bool:\n\treturn id == "xp"\n',
        encoding = "utf-8",
    )
    assert not told()


def test_the_monsters_and_things_of_the_guide_are_made_by_the_kit():
    made = set(
        re.findall(
            r'^    "(\w+)":', (install.TOOLKIT / "nature.py").read_text(encoding = "utf-8"), re.M
        )
    )
    for name in (
        "spider",
        "slime",
        "dragon",
        "dragon_frost",
        "pouch",
        "scroll",
        "crystals_violet",
        "herb",
    ):
        assert name in made and name in guide.GAME


@pytest.mark.parametrize("query", ["female", "girl with a sword", "a lady"])
def test_a_woman_is_found_by_who_asks_for_a_girl(tmp_path, monkeypatch, query):
    """Asked for a girl with a sword, the library had two women and the search named none."""
    from core.games import service

    one = {"size": [1, 1.7, 1], "file": "x.glb"}
    names = ("people/villager_woman", "people/villager_man", "adventurers/knight", "town/mansion")
    index = {"packs": {}, "models": dict.fromkeys(names, one)}
    monkeypatch.setattr(service, "library", lambda: index)
    found = service._find({"query": query}, str(tmp_path))["found"]
    assert found and found[0]["asset"] == "people/villager_woman"


@pytest.mark.parametrize("query", ["girl", "girl with a sword", "young woman long red hair"])
def test_a_painted_girl_is_found_though_her_name_does_not_say_so(tmp_path, monkeypatch, query):
    """The painted heroine is called Rogue: seen live, a game for a child got the knight three times."""
    from core.games import service

    one = {"size": [1, 1.7, 1], "file": "x.glb"}
    names = (
        "adventurers/Rogue",
        "adventurers/Knight",
        "adventurers/sword_1handed",
        "dungeon/sword",
    )
    monkeypatch.setattr(
        service, "library", lambda: {"packs": {}, "models": dict.fromkeys(names, one)}
    )
    found = service._find({"query": query}, str(tmp_path))["found"]
    assert found[0]["asset"] == "adventurers/Rogue" and "red hair" in found[0]["looks"]
