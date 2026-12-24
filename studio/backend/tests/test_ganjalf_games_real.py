# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: the realistic style, its pack, surfaces, people and firearms.

Tests that start Godot and Blender run only where the kit is installed (GANJALF_TEST_GAMEKIT), as in
test_ganjalf_games.py; those with people need the realistic pack there as well.
"""

import email.message
import hashlib
import io
import json
import struct
import urllib.error
from pathlib import Path

import pytest
from core.games import guide, install, polyhaven, real, service
from .test_ganjalf_games import KIT, answer, needs_kit, sample_library, toolkit

PACK = Path(KIT or "/nowhere", "gamekit-real", real.VERSION, "library.json").is_file()
needs_pack = pytest.mark.skipif(not PACK, reason = "the realistic pack is not installed here")


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.setenv("GANJALF_APPS_HOME", KIT)
    return str(tmp_path)


# ---------------------------------------------------------------- the pack


@pytest.mark.parametrize("source", real.SOURCES)
def test_every_downloaded_file_is_pinned(source):
    for name, (size, digest) in real.files(source).items():
        assert not name.startswith("/") and ".." not in name.split("/")
        assert size > 0 and len(digest) == 64
    assert "/main/" not in real.SOURCES[source] and "/master/" not in real.SOURCES[source]


class Answers:
    """A server that gives one answer after another."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(
        self,
        request,
        timeout = None,
    ):
        self.asked.append(request.full_url)
        now = self.answers.pop(0)
        if isinstance(now, Exception):
            raise now
        return io.BytesIO(now)


def busy(code: int, **headers) -> urllib.error.HTTPError:
    said = email.message.Message()
    for name, value in headers.items():
        said[name.replace("_", "-")] = value
    return urllib.error.HTTPError("https://x", code, "busy", said, None)


def test_a_busy_server_is_asked_again_and_a_missing_file_is_not(monkeypatch):
    waited = []
    monkeypatch.setattr(real.time, "sleep", waited.append)
    server = Answers(busy(429, Retry_After = "9"), busy(503), TimeoutError(), b"file")
    monkeypatch.setattr(real.urllib.request, "urlopen", server)
    assert real._get("https://x/a", 100) == b"file"
    assert waited == [9, 6, 15]
    monkeypatch.setattr(real.urllib.request, "urlopen", Answers(busy(404)))
    with pytest.raises(urllib.error.HTTPError):
        real._get("https://x/b", 100)


def test_a_second_try_downloads_only_what_is_missing(tmp_path, monkeypatch):
    texts = {"a.bin": b"first", "b/c.bin": b"second"}
    pins = {n: (len(t), hashlib.sha256(t).hexdigest()) for n, t in texts.items()}
    monkeypatch.setattr(real, "SOURCES", {"scifi": "https://x/"})
    monkeypatch.setattr(real, "files", lambda source: pins)
    (tmp_path / "scifi").mkdir()
    (tmp_path / "scifi" / "a.bin").write_bytes(b"first")
    server = Answers(b"second")
    monkeypatch.setattr(real.urllib.request, "urlopen", server)
    real._download(tmp_path)
    assert server.asked == ["https://x/b/c.bin"]
    assert (tmp_path / "scifi" / "b" / "c.bin").read_bytes() == b"second"
    # Another file than the pinned one is never kept.
    (tmp_path / "scifi" / "a.bin").write_bytes(b"other")
    monkeypatch.setattr(real.urllib.request, "urlopen", Answers(b"third"))
    with pytest.raises(real.InstallError, match = "not the pinned file"):
        real._download(tmp_path)
    assert (tmp_path / "scifi" / "a.bin").read_bytes() == b"other"


# ---------------------------------------------------------------- checks before the engine


def problems(tmp_path, world: dict, game: dict) -> str:
    (tmp_path / "world.json").write_text(json.dumps(world), encoding = "utf-8")
    (tmp_path / "game.json").write_text(json.dumps(game), encoding = "utf-8")
    return "\n".join(toolkit("validate").Check(tmp_path, sample_library()).run())


def test_a_model_of_the_missing_pack_says_what_to_install(tmp_path):
    found = problems(tmp_path, {}, {"player": {"model": "people/soldier"}})
    assert "Giochi: modelli realistici" in found and "Did you mean" not in found


def test_style_and_firearms_are_checked(tmp_path):
    items = {
        "a": {"kind": "weapon", "gun": {"ammo": "bulets"}},
        "b": {"kind": "thing", "gun": {}},
        "c": {"kind": "weapon", "gun": True},
        "bullets": {},
    }
    found = problems(tmp_path, {"style": "photo"}, {"items": items})
    assert 'style is "painted" or "realistic"' in found
    assert 'items.a.gun.ammo: there is no item "bulets"' in found
    assert "items.b:" in found and "items.c:" in found


def test_the_guide_names_only_surfaces_and_people_that_exist():
    source = {
        n: (install.TOOLKIT / f"{n}.py").read_text(encoding = "utf-8")
        for n in ("materials", "wardrobe", "nature")
    }
    named = guide.MODELS.split("Names: ")[1].split("; or a texture")[0].split()
    assert len(named) == 26
    for name in named:
        assert f"def {name}(n: int)" in source["materials"], name
    for name in (
        "knight",
        "rogue_hooded",
        "villager_woman",
        "undead",
        "soldier_woman",
        "operative_red",
        "civilian_man",
    ):
        assert f'"{name}": (' in source["wardrobe"] and name in guide.STYLE
    for name in (
        "gun_rifle",
        "gun_shotgun",
        "gun_sniper",
        "gun_pistol",
        "gun_launcher",
        "gun_blaster",
        "ammo_box",
        "medikit",
    ):
        assert f'"{name}":' in source["nature"] and name in guide.SHOOTER


# ---------------------------------------------------------------- downloaded textures and pictures


def test_a_downloaded_texture_becomes_a_surface(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    runner = toolkit("runner")
    folder = tmp_path / "assets" / "textures" / "rusty"
    folder.mkdir(parents = True)
    for short, tone in (
        ("diff", (120, 60, 30)),
        ("nor_gl", (128, 128, 255)),
        ("rough", (200, 200, 200)),
    ):
        Image.new("RGB", (8, 8), tone).save(folder / f"rusty_{short}.jpg")
    images = [{"uri": f"../surfaces/rusty_{k}.jpg"} for k in ("albedo", "normal", "orm")]
    text = json.dumps(
        {"images": [*images, {"uri": "../surfaces/gone_albedo.jpg"}, {"uri": "../../etc/passwd"}]}
    ).encode()
    text += b" " * (-len(text) % 4)
    model = tmp_path / "x.glb"
    model.write_bytes(
        b"glTF"
        + struct.pack("<II", 2, 20 + len(text))
        + struct.pack("<I", len(text))
        + b"JSON"
        + text
    )
    assert runner.bring_surfaces(tmp_path, model) == ["gone (albedo)"]
    made = {p.name for p in (tmp_path / "assets" / "surfaces").iterdir()}
    assert made == {"rusty_albedo.jpg", "rusty_normal.jpg", "rusty_orm.jpg"}
    with Image.open(tmp_path / "assets" / "surfaces" / "rusty_orm.jpg") as picture:
        shade, rough, metal = picture.getpixel((4, 4))
    assert shade > 250 and abs(rough - 200) < 4 and metal < 5


def test_a_picture_of_what_poly_haven_has(tmp_path, monkeypatch):
    Image = pytest.importorskip("PIL.Image")

    def thumb(request, timeout = None):
        assert request.full_url.split("/")[2] in polyhaven.THUMBS
        data = io.BytesIO()
        Image.new("RGB", (64, 64), "red").save(data, "PNG")
        return io.BytesIO(data.getvalue())

    monkeypatch.setattr(polyhaven.urllib.request, "urlopen", thumb)
    listed = {
        n: {"thumbnail_url": f"https://cdn.polyhaven.com/asset_img/{n}.png?width=9"}
        for n in ("rock_a", "rock_b")
    }
    listed["elsewhere"] = {"thumbnail_url": "https://example.com/x.png"}
    monkeypatch.setattr(polyhaven, "assets", lambda: listed)
    made = polyhaven.picture(["rock_a", "elsewhere", "rock_b"], tmp_path / "found.png")
    with Image.open(made) as sheet:
        assert sheet.width > 128


# ---------------------------------------------------------------- the engine


@needs_kit
def test_find_shows_what_it_found(workdir):
    found = answer(workdir, action = "find", query = "house", show = True)
    assert found["ok"] and Path(workdir, found["picture"]).stat().st_size > 20000


@needs_kit
def test_a_model_with_real_surfaces_keeps_its_picture(workdir):
    answer(workdir, action = "new", game = "prova", kind = "blank")
    code = 'kit.realistic()\nmodel = [kit.join([kit.box((1, 1, 1), (0, 0, 0), "#aa7744", mat = kit.photo("rust")), kit.beam((0, 0, 1), (0, 0, 2), 0.1, "#6a472c")])]'
    made = answer(workdir, action = "model", game = "prova", name = "cassa", code = code)
    assert made["ok"], made
    assert sorted(made["about"]["surfaces"]) == ["rust", "wood_fine"]
    assert (Path(workdir) / "prova/assets/surfaces/rust_albedo.jpg").is_file()
    other = answer(
        workdir,
        action = "model",
        game = "prova",
        name = "altra",
        code = 'model = [kit.ball(1, (0, 0, 1), "#446688")]',
    )
    assert other["ok"] and Path(workdir, made["pictures"][0]).is_file()


@needs_pack
def test_a_realistic_world_changes_its_models_and_names_their_makers(workdir):
    answer(workdir, action = "new", title = "Isola")
    game = Path(workdir, "Isola")
    world = json.loads((game / "world.json").read_text(encoding = "utf-8"))
    (game / "world.json").write_text(
        json.dumps({**world, "style": "realistic", "size_km": 1}), encoding = "utf-8"
    )
    played = answer(workdir, action = "check", steps = [{"do": "wait", "seconds": 1}])
    assert played["ok"], played
    listed = json.loads((game / "assets/library.json").read_text(encoding = "utf-8"))
    assert listed["adventurers/Knight"]["path"] == "res://assets/library/people/knight.glb"
    assert (game / "assets/surfaces/skin_knight_albedo.jpg").is_file()
    assert (game / "assets/surfaces/plaster_normal.jpg").is_file()
    assert "MakeHuman" in (game / "CREDITS.md").read_text(encoding = "utf-8")
    # And back: the painted ones return.
    (game / "world.json").write_text(json.dumps({**world, "size_km": 1}), encoding = "utf-8")
    assert answer(workdir, action = "check")["ok"]
    listed = json.loads((game / "assets/library.json").read_text(encoding = "utf-8"))
    assert "adventurers/Knight" in listed["adventurers/Knight"]["path"]


@needs_kit
@pytest.mark.parametrize("camera", ["first", "third"])
def test_a_firearm_fires_reloads_and_hits_the_head(workdir, camera):
    answer(workdir, action = "new", title = "Isola")
    path = Path(workdir, "Isola", "game.json")
    game = json.loads(path.read_text(encoding = "utf-8"))
    game["items"] |= {
        "rifle": {"name": "Fucile", "model": "gun_rifle", "kind": "weapon", "damage": 10, "gun": {"rate": 10, "magazine": 5, "ammo": "bullets", "reload": 0.5, "spread": 0, "recoil": 0, "auto": True}},
        "bullets": {"name": "Colpi", "model": "ammo_box"},
    }  # fmt: skip
    game["player"] |= {"camera": camera, "weapon": "rifle", "items": {"rifle": 1, "bullets": 7}}
    path.write_text(json.dumps(game), encoding = "utf-8")
    aim = (
        'var foe := Game.spawn("skeleton", Game.player.global_position + Game.player.facing() * 8.0)\n'
        "foe.health = 500.0\nfoe.hold(60.0)\nawait Game.get_tree().create_timer(0.5).timeout\n"
        'var bones := foe._look.find_child("Skeleton3D", true, false) as Skeleton3D\n'
        'var head := bones.global_transform * bones.get_bone_global_pose(bones.find_bone("head")).origin + Vector3(0, 0.1, 0)\n'
        "Game.player.camera.look_at(head)\n"
        "Game.player.gun._hit(Game.player.camera.global_position, -Game.player.camera.global_basis.z, "
        "head, 10.0, {})\nreturn 500.0 - foe.health"
    )
    played = answer(
        workdir,
        action = "check",
        steps = [
            {"do": "wait", "seconds": 0.6},
            {"do": "hold", "keys": ["attack"], "seconds": 0.25},
            {"do": "call", "code": "Game.player.gun.left()"},
            {"do": "press", "key": "reload"},
            {"do": "wait", "seconds": 1},
            {"do": "call", "code": '[Game.player.gun.left(), Game.count("bullets")]'},
            {"do": "call", "code": aim},
        ],
    )
    assert played["ok"], played
    left, after, hurt = [note.rsplit(" = ", 1)[1] for note in played["played"]["notes"]]
    assert 1 <= int(left) <= 3
    assert json.loads(after) == [5, 7 - (5 - int(left))]
    assert float(hurt) >= 18  # twice, on the head


@needs_kit
def test_the_view_behind_the_title_ends_when_the_game_starts(workdir):
    answer(workdir, action = "new", title = "Isola")
    code = "[Game.get_viewport().get_camera_3d() == Game.player.camera, Game._outlook == null]"
    played = answer(workdir, action = "check", steps = [{"do": "call", "code": code}])
    assert played["ok"], played
    assert played["played"]["notes"][0].endswith("= [true, true]")
