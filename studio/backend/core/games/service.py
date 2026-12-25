# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the ``game_studio`` tool. The agent writes a game's data, scripts and models; Ganjalf
builds, plays, photographs and exports it with Godot and Blender in the sandbox (no network, no
graphics card, only the chat's own folder writable)."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from core.creative.apps import install as apps_install
from core.creative.apps import launch, locks, paths
from core.creative.apps.contract import CapabilityError

from . import guide, install, polyhaven, real, review

logger = logging.getLogger(__name__)

RUNNER = install.TOOLKIT / "runner.py"
_MARK = "@@GANJALF-GAMES@@"
_MAX_CODE = 200_000
_MAX_STEPS = 60
KINDS = ("open_world", "blank")
SYSTEMS = ("linux", "windows")
GROUNDS = ("grass", "forest", "dirt", "rock", "sand", "snow")
NOT_INSTALLED = (
    "the game tools (Godot and Blender) are not installed yet. Tell the user to install them once: "
    'Creative Studio, Applications, "Games (Godot + Blender)", about 900 MB. Until then do not '
    "replace the game with a Python script unless the user prefers that"
)

# How people ask for a game, in the languages of the interface. Ganjalf: "vorrei un giochino per mio
# nipote" did not match, the tool was not even offered, and the answer was a web page. With the little
# words too (giochino, jueguito, Spielchen), and compounds (minigioco, videojuego, Weltraumspiel).
_ABOUT = re.compile(
    r"(video|mini)?[ -]?gio(c(o|a|are|ate|abile|ator[ei])|ch(i|in[oi]|ett[oi]))\b|"
    r"\b(video|mini)?[ -]?games?\b|\bgaming\b|\bgodot\b|\bopen[ -]?world\b|\b(gdr|(mmo)?rpg)\b|"
    r"\b(platform(er|ing)|sparatutto|shooters?|metroidvania|rogue-?li[kt]es?|arcade)\b|"
    r"(video|mini)?jueg(o|uito)s?\b|\b(mini-?)?jeux?\b|\bjouable\b|"
    r"(?<!bei)spiel(e|en|s|chen)?\b|\b(video|mini)?jog(o|uinho)s?\b|"
    r"\bspel(letje|letjes|et|en)?\b|\bgr(a|ę|y|ze|ą)\b|\bhr(a|u|y|ou)\b|\boyun(u|lar)?\b|"
    r"\bигр(а|ы|у|е|ой|ушк[аиу])\b|\bгр(а|и|у|ою)\b|\b(permainan|gim)\b|trò chơi|"
    r"ゲーム|遊戲|游戏|게임|เกม|गेम|खेल|لعبة|ألعاب|بازی|משחק",
    re.I,
)

TOOL = {
    "type": "function",
    "function": {
        "name": "game_studio",
        "description": (
            "Make a real video game with the Godot 4 engine: large 3D open worlds with terrain, "
            "forests, villages, animated characters, creatures, combat, quests, day and night, "
            "sound and menus, or any other game from an empty project. Use it whenever the user "
            "asks for a game, instead of writing a Python or HTML script, unless they ask for one. "
            "Actions: 'guide' first, with topic start, then style, world, game, rules, models, test (shooter for firearms). "
            "'new' (game, kind, title) makes the project folder. 'find' (query) searches a thousand ready "
            "models, animations and photographed textures; 'add' (id) brings one from Poly Haven. "
            "'model' (game, name, code) makes a model with a Blender script. Write the project's "
            "files with edit_file. 'check' (game, steps) builds and plays it and reports errors; "
            "'look' (game, steps) also takes pictures to open with view_image; 'review' (game) has someone else "
            "compare the game with everything the user asked, point by point; 'export' (game) makes the "
            "finished program for Linux and Windows, after that same review."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        *("guide", "new", "find", "add", "model", "check", "look", "review"),
                        "export",
                    ],
                },
                "topic": {"type": "string", "enum": list(guide.TOPICS), "description": "guide"},
                "game": {
                    "type": "string",
                    "description": "the game's folder, e.g. isola-del-vento",
                },
                "kind": {"type": "string", "enum": list(KINDS), "description": "new"},
                "title": {"type": "string", "description": "new, export: the game's title"},
                "query": {"type": "string", "description": "find: what to look for, in English"},
                "source": {
                    "type": "string",
                    "enum": ["library", "polyhaven"],
                    "description": "find: ready models, stylised and realistic, or photographed CC0 material",
                },
                "show": {
                    "type": "boolean",
                    "description": "find: also a picture of the first 12, to choose with your own eyes",
                },
                "id": {"type": "string", "description": "add: the Poly Haven id"},
                "ground": {
                    "type": "string",
                    "enum": list(GROUNDS),
                    "description": "add: use the texture as this ground of the open world",
                },
                "name": {"type": "string", "description": "model: a short name"},
                "code": {
                    "type": "string",
                    "description": "model: the Blender script; leave out to run the saved one again",
                },
                "steps": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "check, look: what to do and photograph (guide, topic test)",
                },
                "anyway": {
                    "type": "string",
                    "description": (
                        "export: why what the review found missing stays so (the user wants it that way, "
                        "or it cannot be done). The user must be told"
                    ),
                },
                "systems": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(SYSTEMS)},
                    "description": "export: default both",
                },
            },
            "required": ["action"],
        },
    },
}


def pertinent(text: str, workdir: str) -> bool:
    """Whether the work is a game: what is asked says so, or the folder holds one."""
    if _ABOUT.search(text[-4000:]):
        return True
    try:
        with os.scandir(workdir) as entries:
            return any(
                e.name == "project.godot"
                or (
                    e.is_dir(follow_symlinks = False)
                    and os.path.isfile(os.path.join(e.path, "project.godot"))
                )
                for e in entries
            )
    except OSError:
        return False


def offered(text: str, workdir: str) -> bool:
    return install.supported() is None and pertinent(text, workdir)


# ---------------------------------------------------------------- running


def _run(
    job: dict,
    workdir: str,
    seconds: int,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    """One job in the sandbox. Stops with the user's stop button."""
    more = real.folder() if real.installed() else ""
    launched = launch.start(
        [install.python(), "-I", str(RUNNER), install.folder(), *([more] if more else [])],
        workdir,
        app = install.APP,
        read_only = tuple(
            [install.folder(), str(install.TOOLKIT.parent)]
            + ([more] if more else [])
            + ([str(polyhaven.cache())] if polyhaven.cache().is_dir() else [])
        ),
        gpu = False,
        timeout = seconds,
        offline = True,
    )
    answer: list[tuple[bytes, bytes]] = []

    def talk() -> None:
        answer.append(launched.proc.communicate(json.dumps(job).encode("utf-8")))

    worker = threading.Thread(target = talk, daemon = True)
    worker.start()
    until = time.monotonic() + seconds
    try:
        while worker.is_alive():
            worker.join(0.3)
            if cancel_event is not None and cancel_event.is_set():
                raise CapabilityError("stopped")
            if time.monotonic() > until:
                raise CapabilityError(
                    f"this took more than {seconds // 60} minutes: fewer pictures or steps, or a "
                    "smaller world"
                )
    finally:
        launched.close()
        worker.join(10)
    out, err = answer[0] if answer else (b"", b"")
    text = out.decode("utf-8", "replace")
    if _MARK not in text:
        detail = err.decode("utf-8", "replace").strip()[-600:]
        raise CapabilityError(f"the game tools stopped (exit {launched.proc.returncode}): {detail}")
    return json.loads(text.rsplit(_MARK, 1)[1].strip())


def _slug(name: Any) -> str:
    return re.sub(r"\W+", "-", str(name or "").strip().rstrip("/").rsplit("/", 1)[-1]).strip("-")[
        :60
    ]


def _game(
    arguments: dict,
    workdir: str,
    *,
    exists: bool = True,
) -> Path:
    wanted = str(arguments.get("game") or "")
    slug = _slug(wanted if wanted != "." else "")
    if not slug:
        found = _games(workdir)
        if exists and len(found) == 1:
            slug = found[0]
        else:
            raise CapabilityError(
                "game is needed: the folder's name"
                + (f" ({', '.join(found)})" if found else "; make one with action new")
            )
    if exists and slug not in (found := _games(workdir)):
        # A folder can have another name than _slug would give it: "Valdane---Cronache", made before
        # hyphens were joined, could not be opened by its own name.
        same = [name for name in found if _slug(name).casefold() == slug.casefold()]
        slug = same[0] if len(same) == 1 else slug
    game = Path(paths.resolve(workdir, slug, write = True, app = install.APP))
    if game != Path(workdir, slug):
        raise CapabilityError(f"{slug} is linked")
    if exists and not (game / "project.godot").is_file():
        found = _games(workdir)
        raise CapabilityError(
            f"there is no game in {slug}"
            + (f"; there is {', '.join(found)}" if found else ": make it with action new")
        )
    return game


def _games(workdir: str) -> list[str]:
    return sorted(p.parent.name for p in Path(workdir).glob("*/project.godot"))


def _steps(value: Any, *, pictures: bool) -> list[dict]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise CapabilityError("steps must be a list of objects") from None
    if not isinstance(value, list) or not all(isinstance(s, dict) for s in value):
        raise CapabilityError("steps must be a list of objects")
    if len(value) > _MAX_STEPS:
        raise CapabilityError(f"at most {_MAX_STEPS} steps at a time")
    made, names = [], set()
    for number, step in enumerate(value, 1):
        step = dict(step)
        if not isinstance(step.get("do"), str):
            if "at" in step or "view" in step:
                step["do"] = "shot"
            else:
                raise CapabilityError(f'step {number} has no "do" (guide, topic test)')
        if step["do"] in ("shot", "model"):
            if not pictures:
                raise CapabilityError("check takes no pictures: use action look")
            name = _slug(step.get("name")) or f"shot-{number}"
            while name in names:
                name += "-2"
            names.add(name)
            step["name"] = name
        needs = {
            "hold": "keys",
            "press": "key",
            "call": "code",
            "goto": "at",
            "talk": "to",
            "model": "asset",
            "screen": "what",
            "click": "at",
        }
        if step["do"] in needs and not step.get(needs[step["do"]]):
            raise CapabilityError(f"step {number} ({step['do']}) needs {needs[step['do']]}")
        if step["do"] == "hold" and isinstance(step["keys"], str):
            step["keys"] = [step["keys"]]
        if "seconds" in step:
            try:
                step["seconds"] = min(max(float(step["seconds"]), 0.05), 60.0)
            except (TypeError, ValueError):
                raise CapabilityError(f"step {number}: seconds is a number") from None
        made.append(step)
    if sum(s["do"] in ("shot", "model") for s in made) > 8:
        raise CapabilityError("at most 8 pictures at a time")
    return made


def _first_pictures(game: Path) -> list[dict]:
    """What to photograph when nobody says: the player's first view and the first places."""
    steps: list[dict] = [{"do": "shot", "name": "start", "view": "player"}]
    try:
        world = json.loads((game / "world.json").read_text(encoding = "utf-8"))
        places = [p for p in world.get("places") or [] if isinstance(p, dict) and p.get("name")]
    except (OSError, ValueError, AttributeError):
        return steps
    for place in places[:3]:
        far = float(place.get("radius") or 26) * 1.7
        steps.append(
            {
                "do": "shot",
                "name": _slug(place["name"]),
                "at": place["name"],
                "from": round(far),
                "up": round(far * 0.4),
                "turn": 35,
            }
        )
    return steps


# ---------------------------------------------------------------- the actions


# Who is looked for, as the models are named: "girl with sword" and "female" found nobody, with two women
# in the library.
_CALLED = {
    **dict.fromkeys(("female", "girl", "lady", "heroine", "women", "daughter", "mother"), "woman"),
    **dict.fromkeys(("male", "boy", "guy", "men", "father"), "man"),
}

# What the painted people look like, seen in their pictures: their names do not tell. A game asked for with
# a girl got the knight twice, while the girl stood in the library as "Rogue".
_LOOKS = {
    "adventurers/Rogue": "girl or young woman, long red hair, green tunic and cape",
    "adventurers/Rogue_Hooded": "woman or man, face in the shade of a green hood, green cape",
    "adventurers/Mage": "wizard or witch, black hair, wide violet hat, violet cape",
    "adventurers/Barbarian": "man with a grey beard, bear skin on his head and back",
    "adventurers/Knight": "knight, steel helmet that hides the hair, red cape",
}


def _find(
    arguments: dict,
    workdir: str,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    # An open world names models; a blank project loads them by path.
    blank = any(not (Path(workdir) / g / "world.json").is_file() for g in _games(workdir))
    query = str(arguments.get("query") or "").strip()
    if not query:
        raise CapabilityError("find needs a query, in English: 'chest', 'tree', 'bed', 'spaceship'")
    shown = Path(workdir, ".ganjalf", "games", "found.png")
    if arguments.get("source") == "polyhaven":
        found = polyhaven.find(query)
        picture = (
            {"picture": polyhaven.picture([f["id"] for f in found[:12]], shown)}
            if found and arguments.get("show")
            else {}
        )
        return {
            "ok": True,
            "found": found,
            **_seen(picture, workdir),
            "next": "Bring one with action add and its id."
            if found
            else "Nothing: try other words.",
        }
    index = library()
    words = [_CALLED.get(w, w) for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 1]
    scored = []
    for name, one in index["models"].items():
        low = name.lower().replace("_", " ")
        # Somebody is asked for before what they carry: "girl with a sword".
        score = sum(
            (3 if w in ("woman", "man") else 2)
            if re.search(rf"\b{re.escape(w)}", low)
            else (w in low)
            for w in words
        )
        moves = [a for a in one.get("animations", ()) if any(w in a.lower() for w in words)]
        score += 1 if moves else 0
        looks = _LOOKS.get(name, "")
        score += sum(3 for w in words if re.search(rf"\b{re.escape(w)}\b", looks))
        if score:
            entry: dict[str, Any] = {"asset": name, "size_m": one["size"]}
            if blank:
                entry["load"] = f"res://assets/library/{name}{os.path.splitext(one['file'])[1]}"
            if looks:
                entry["looks"] = looks
            if one.get("holds"):
                entry["holds"] = one["holds"]
            if one.get("animations"):
                entry["animations"] = moves or f"{len(one['animations'])} of them"
            scored.append((score, name, entry))
    scored.sort(key = lambda s: (-s[0], len(s[1]), s[1]))
    if not scored:
        return {
            "ok": True,
            "found": [],
            "packs": index["packs"],
            "next": "Nothing: try a simpler word, make it with action model, or look in source polyhaven.",
        }
    answer = {"ok": True, "found": [e for _, _, e in scored[:24]], "more": max(len(scored) - 24, 0)}
    if arguments.get("show"):
        done = _run(
            {
                "do": "gallery",
                "names": [name for _, name, _ in scored[:12]],
                "out": str(shown),
                "place": str(Path(workdir, ".ganjalf", "games", "gallery")),
            },
            workdir,
            300,
            cancel_event,
        )
        answer.update(_seen({"picture": str(shown)} if done.get("ok") else {}, workdir))
    return answer


def library() -> dict:
    """The kit's models, and those of the packs installed on top of it."""
    index = json.loads(Path(install.folder(), "library.json").read_text(encoding = "utf-8"))
    if real.installed():
        more = json.loads(Path(real.folder(), "library.json").read_text(encoding = "utf-8"))
        index["packs"].update(more["packs"])
        index["models"].update(more["models"])
    return index


def _seen(found: dict, workdir: str) -> dict:
    if not found.get("picture"):
        return {}
    return {
        "picture": _relative(workdir, found["picture"]),
        "look": "Open the picture with view_image and take what fits the game's style; if nothing does, "
        "make your own with action model.",
    }


def _relative(workdir: str, value: Any) -> Any:
    return paths.project_relative(workdir, value)


def _tidy(result: dict, workdir: str) -> dict:
    """Paths as the agent uses them, and nothing empty."""
    for key in ("pictures",):
        if result.get(key):
            result[key] = [_relative(workdir, p) for p in result[key]]
    if result.get("sheet"):
        result["sheet"] = _relative(workdir, result["sheet"])
        result["pictures"] = [os.path.basename(p) for p in result["pictures"]]
    return {k: v for k, v in result.items() if v not in (None, [], {}, "")}


def run(
    action: str,
    workdir: str,
    arguments: dict,
    cancel_event: Optional[threading.Event] = None,
    conversation: Optional[list] = None,
    ask: Optional[Callable[[dict], str]] = None,
) -> dict:
    """``conversation``: the chat's messages, for what the user asked. ``ask`` runs a plan of agents."""
    if action == "guide":
        topic = str(arguments.get("topic") or "start")
        if topic not in guide.TOPICS:
            raise CapabilityError(f"topic is one of {', '.join(guide.TOPICS)}")
        return {"ok": True, "guide": guide.TOPICS[topic]}
    if action not in TOOL["function"]["parameters"]["properties"]["action"]["enum"]:
        raise CapabilityError(
            "action is guide, new, find, add, model, check, look, review or export"
        )
    if install.refreshable() and not install.progress():
        install.install()  # an update of Ganjalf changed our own models: seconds, no download
    if install.installed() is None:
        doing = install.progress()
        if doing:
            raise CapabilityError(
                f"the game tools are being installed now: {doing['stage']}, step {doing['step']} of "
                f"{doing['steps']}. Try again in a few minutes"
            )
        raise CapabilityError(install.supported() or NOT_INSTALLED)
    if action == "find":
        return _find(arguments, workdir, cancel_event)
    workdir = str(Path(workdir).resolve())
    if action == "new":
        kind = str(arguments.get("kind") or "open_world")
        if kind not in KINDS:
            raise CapabilityError(f"kind is {' or '.join(KINDS)}")
        game = _game(
            {"game": arguments.get("game") or arguments.get("title")}, workdir, exists = False
        )
        result = _run(
            {
                "do": "new",
                "game": str(game),
                "kind": kind,
                "title": str(arguments.get("title") or "")[:80],
            },
            workdir,
            120,
            cancel_event,
        )
        if result.get("ok"):
            review.remember(game, conversation)
            result = {
                "ok": True,
                "game": game.name,
                "files": [f for f in result["files"] if not f.startswith(("kit/", "shaders/"))],
            }
            result["next"] = (
                "It is a sample game, complete and playable. Read the guides world, game and rules, "
                f"then rewrite {game.name}/world.json and {game.name}/game.json for the user's own "
                "game (its story, places, people, quests) before check and look."
                if kind == "open_world"
                else f"Write the game in {game.name}/ (main.tscn, main.gd, more scenes and scripts), then check and look."
            )
        return result
    game = _game(arguments, workdir)
    said = review.remember(game, conversation)
    with locks.hold(str(game / "project.godot"), timeout = 1500):
        if action == "add":
            ground = str(arguments.get("ground") or "")
            if ground and ground not in GROUNDS:
                raise CapabilityError(f"ground is one of {', '.join(GROUNDS)}")
            wanted = str(arguments.get("id") or "")
            if wanted in library()["models"]:
                raise CapabilityError(
                    f'"{wanted}" is in the library: nothing to add. Write its name where a model goes (in '
                    f'game.json "model": "{wanted}"; in a blank project load the path find gives) and '
                    "check brings it into the game"
                )
            got = polyhaven.bring(wanted, ground)
            if ground and got["kind"] != "texture":
                raise CapabilityError("only a texture can be a ground")
            result = _run(
                {
                    "do": "bring",
                    "game": str(game),
                    "files": got["files"],
                    "credit": got["credit"],
                    "ground": ground,
                },
                workdir,
                300,
                cancel_event,
            )
            result["credit"] = "written in CREDITS.md"
            return result
        if action == "model":
            name, code = _slug(arguments.get("name")), arguments.get("code")
            if not name:
                raise CapabilityError("model needs a name")
            if code is not None and (not isinstance(code, str) or len(code) > _MAX_CODE):
                raise CapabilityError("code must be the script's text")
            relative = f"{game.name}/assets/models/src/{name}.py"
            script = Path(paths.resolve(workdir, relative, write = True, app = install.APP))
            if script != Path(workdir, relative) or script.is_symlink():
                raise CapabilityError(f"{relative} is linked")
            if code and code.strip():
                script.parent.mkdir(parents = True, exist_ok = True)
                script.write_text(code, encoding = "utf-8")
            result = _tidy(
                _run({"do": "model", "game": str(game), "name": name}, workdir, 1200, cancel_event),
                workdir,
            )
            result["script"] = relative
            if result.get("pictures"):
                result["next"] = (
                    f"Open {result['pictures'][0]} with view_image: front, side and back. Fix the script if a part is missing, floating or out of proportion."
                )
            return result
        if action == "export":
            systems = arguments.get("systems") or list(SYSTEMS)
            if not isinstance(systems, list) or any(s not in SYSTEMS for s in systems):
                raise CapabilityError(f"systems can be {' and '.join(SYSTEMS)}")
            title = str(arguments.get("title") or "")[:80]
            anyway = str(arguments.get("anyway") or "").strip()
            judged = _judged(workdir, game, said, cancel_event, ask)
            if judged.get("broken"):
                return {**judged["broken"], "next": "Fix these, check again, then export."}
            told = review.tell(judged["points"]) if judged.get("points") else {}
            if told.get("asked_and_missing") and not anyway:
                return {
                    "ok": False,
                    "not_exported": "the game is not yet what the user asked for",
                    **told,
                    "next": (
                        "Repair every point in asked_and_missing in the game itself, look at it, and export "
                        "again. If a point is wrong or cannot be done, export with anyway, saying why, and "
                        "tell the user."
                    ),
                }
            result = _run(
                {"do": "export", "game": str(game), "title": title, "systems": systems},
                workdir,
                2400,
                cancel_event,
            )
            for one in result.get("files") or []:
                one["program"], one["zip"] = (
                    _relative(workdir, one["program"]),
                    _relative(workdir, one["zip"]),
                )
            seen = result.get("exported_program")
            if seen:
                result["exported_program"] = _relative(workdir, seen)
            if result.get("ok"):
                result["next"] = (
                    (
                        "exported_program is a picture of the exported Linux program itself, started "
                        "here in a window: open it with view_image. The Windows program cannot be "
                        "started here: say so. "
                        if seen
                        else ""
                    )
                    + "Tell the user where the program is, how to start it (double click; it is already executable) and the controls."
                )
                if told:
                    result["reviewed"] = told
                    if told.get("asked_and_missing"):
                        result["next"] += (
                            " Say plainly what is missing (asked_and_missing), and why."
                        )
                    if told.get("only_the_user_can_say"):
                        result["next"] += " Ask them to try what only they can say."
                else:
                    result["not_reviewed"] = judged.get("skipped")
            return _tidy(result, workdir)
        if action == "review":
            judged = _judged(workdir, game, said, cancel_event, ask)
            if judged.get("broken"):
                return {**judged["broken"], "next": "Fix these, then review again."}
            if not judged.get("points"):
                raise CapabilityError(f"no review: {judged.get('skipped')}")
            told = review.tell(judged["points"])
            told["next"] = (
                "Repair every point in asked_and_missing in the game itself, look at it, and review again."
                if told.get("asked_and_missing")
                else "All that could be judged is there: export."
            )
            return {"ok": True, **told}
        pictures = action == "look"
        steps = _steps(arguments.get("steps"), pictures = pictures)
        if pictures and not any(s["do"] in ("shot", "model") for s in steps):
            steps += _first_pictures(game)
        result = _tidy(
            _run({"do": "probe", "game": str(game), "steps": steps}, workdir, 1800, cancel_event),
            workdir,
        )
    if result.get("ok") is False:
        result["next"] = "Fix these and check again."
    elif pictures and (result.get("sheet") or result.get("pictures")):
        seen = result.get("sheet") or result["pictures"][0]
        result["next"] = (
            f"Open {seen} with view_image and compare it with what the user asked: is it their "
            "game, does it look inhabited, is anything floating, buried, empty or too dark? Improve it. "
            "Photograph every window and effect of your own rules once too, before export."
        )
    return result


def _judged(
    workdir: str,
    game: Path,
    said: list[str],
    cancel_event: Optional[threading.Event],
    ask: Optional[Callable[[dict], str]],
) -> dict:
    """review.judge with this engine and these agents; a review that cannot be made stops nothing."""
    if ask is None:
        return {"skipped": "there is no reviewer here"}

    def take(steps: list[dict]) -> dict:
        job = {"do": "probe", "game": str(game), "steps": _steps(steps, pictures = True)}
        return _tidy(_run(job, workdir, 1800, cancel_event), workdir)

    try:
        return review.judge(workdir, game, said, take, _first_pictures(game), ask)
    except CapabilityError:
        raise
    except Exception as exc:  # noqa: BLE001 - the game itself is not at fault
        logger.warning("game review failed", exc_info = True)
        return {"skipped": f"the review could not be made: {type(exc).__name__}"}


def probe(workdir: str) -> dict:
    """The kit works here, sandbox and all: an empty game is made, imported and started."""
    game = Path(workdir, "probe")
    for job in (
        {"do": "new", "game": str(game), "kind": "blank"},
        {"do": "probe", "game": str(game), "steps": [{"do": "wait", "seconds": 0.2}]},
    ):
        result = _run(job, workdir, 240)
        if not result.get("ok"):
            raise CapabilityError("; ".join(result.get("errors") or ["the engine does not start"]))
    return {"ok": True}


def tool(
    arguments: Any,
    workdir: str,
    cancel_event: Optional[threading.Event] = None,
    *,
    session_id: Optional[str] = None,
    conversation_branch: Optional[list] = None,
    **plan_kwargs: Any,
) -> str:
    """The game_studio tool."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return "Error: game_studio arguments are not valid JSON"
    if not isinstance(arguments, dict):
        return "Error: game_studio needs an object with an action"
    try:
        ask = None
        if session_id is not None:

            def ask(plan: dict) -> str:
                from core.plugins.supervisor import run_plan
                return str(
                    run_plan(plan, session_id = session_id, cancel_event = cancel_event, **plan_kwargs)
                    or ""
                )

        result = run(
            str(arguments.get("action") or ""),
            workdir,
            arguments,
            cancel_event,
            conversation = conversation_branch,
            ask = ask,
        )
    except (CapabilityError, apps_install.InstallError, locks.LockTimeout) as exc:
        return f"Error: {exc}"
    except Exception as exc:  # noqa: BLE001 - a fault here is the caller's answer, not a crash
        from core.inference.os_sandbox import SandboxUnavailableError
        if isinstance(exc, SandboxUnavailableError):
            return f"Error: the game tools cannot start in the sandbox here: {exc}"
        return f"Error: {type(exc).__name__}: {exc}"
    if "guide" in result:
        return result["guide"]
    text = json.dumps(result, ensure_ascii = False)
    return f"Error: {text}" if result.get("ok") is False else text
