# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: is it the game the user asked for?

The engine can say that a game starts and has no errors; it cannot say that a girl was asked for and a
knight was delivered. So before the program is made, a reviewer that did not write the game gets the
user's own words, the game's own data and pictures taken by the engine. It writes down what was asked,
point by point, and says of each point whether the game has it. What is missing stops the export, once:
the author repairs it, or says why not and the user is told.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Optional

from core.plugins import request_review

AGENT = "game-review"
REQUEST = ".ganjalf/request.json"
VERDICT = ".ganjalf/review.json"
SHEET = "pictures/review-1.jpg"
WHO = "pictures/review-2.jpg"
_PLAYED = "who-is-played"
_FACTS = 9000

DEFINITION = {
    "id": AGENT,
    "name": AGENT,
    "builtin": True,
    "description": "Games: compares a finished game with what the user asked, point by point.",
    "read_only": True,
    "tools": ["ViewImage"],
    "body": (
        "You review a video game somebody else made. You get the user's own words, the game's data and a "
        "sheet of pictures the engine took. Open the sheet with view_image first. Judge only what the "
        "pictures and the data show: names and descriptions in the data are the author's intentions, the "
        "pictures are what the player gets. When the two disagree, the picture is right. Be fair and exact: "
        "do not ask for what the user did not, and do not let pass what is missing or different."
    ),
}


def agent_for(workdir: Optional[str]) -> list[dict]:
    try:
        here = bool(workdir) and next(Path(workdir).glob("*/project.godot"), None) is not None
    except OSError:
        here = False
    return [dict(DEFINITION)] if here else []


# ---------------------------------------------------------------- what was asked


def remember(game: Path, branch: Optional[list]) -> list[str]:
    """The user's own messages about this game, kept with it: a later chat has only its own."""
    path = game / REQUEST
    try:
        said = [s for s in json.loads(path.read_text("utf-8"))["said"] if isinstance(s, str)]
    except (OSError, ValueError, KeyError, TypeError):
        said = []
    before = said
    said = request_review.said(branch, before)
    if said != before:
        path.parent.mkdir(exist_ok = True)
        path.write_text(json.dumps({"said": said}, ensure_ascii = False, indent = 1), encoding = "utf-8")
    return said


# ---------------------------------------------------------------- what was made


def _read(path: Path) -> dict:
    try:
        found = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _short(value: Any, most: int = 160) -> Any:
    if isinstance(value, str):
        return value if len(value) <= most else value[:most] + "…"
    if isinstance(value, dict):
        return {k: _short(v, most) for k, v in value.items()}
    if isinstance(value, list):
        return [_short(v, most) for v in value[:12]] + (["…"] if len(value) > 12 else [])
    return value


def facts(game: Path) -> str:
    """The game's data, short: what the pictures cannot show."""
    data, world = _read(game / "game.json"), _read(game / "world.json")
    parts = {
        key: _short(data[key])
        for key in (
            *("title", "subtitle", "language", "player", "characters", "creatures", "companions"),
            *("spawns", "items", "quests", "chests", "ending", "keys"),
        )
        if data.get(key)
    }
    land = {
        key: _short(world[key])
        for key in ("style", "size_km", "terrain", "sky", "places")
        if world.get(key)
    }
    text = json.dumps(parts, ensure_ascii = False)[:_FACTS]
    if land:
        text += "\nWORLD: " + json.dumps(land, ensure_ascii = False)[: _FACTS // 3]
    calls = []
    scripts = [p for p in sorted(game.rglob("*.gd")) if not _kits(game, p)]
    text += _own_data(game, data, parts, scripts)
    for script in scripts[:12]:
        source = script.read_text("utf-8", errors = "replace")
        names = re.findall(r"^(?:static )?func (\w+)", source, re.M)[:30]
        calls.append(f"{script.relative_to(game).as_posix()}: {', '.join(names)}")
    if calls:
        text += "\nRULES WRITTEN FOR THIS GAME (functions): " + "; ".join(calls)[: _FACTS // 4]
    return text


def _own_data(game: Path, data: dict, told: dict, scripts: list[Path]) -> str:
    """What the author keeps in data of its own (weapons, classes, loot): unseen, it is judged missing.

    A file no script of the game names is left out: nothing reads it, so the player gets nothing of it.
    """
    code = "\n".join(p.read_text("utf-8", errors = "replace") for p in scripts)
    rest = {k: v for k, v in data.items() if k not in told and v}
    found = [("game.json, the rest", rest)] if rest else []
    for path in sorted(game.rglob("*.json")):
        name = path.relative_to(game).as_posix()
        if _kits(game, path) or name in ("game.json", "world.json") or path.name not in code:
            continue
        found.append((name, _read(path)))
    each = _FACTS // max(1, len(found))
    out = ""
    for name, value in found:
        said = json.dumps(_short(value, 60), ensure_ascii = False)
        if len(said) > each:
            # The names at least: a table cut in the middle would hide the ones after it.
            said = json.dumps(_outline(value), ensure_ascii = False)
        out += f"\n{name}: {said[:each]}"
    return out


def _outline(value: Any, depth: int = 3) -> Any:
    """The names in a table, and how many entries lie below."""
    if isinstance(value, dict):
        if depth <= 1 or all(not isinstance(v, (dict, list)) for v in value.values()):
            return list(value)[:20]
        return {k: _outline(v, depth - 1) for k, v in list(value.items())[:20]}
    if isinstance(value, list):
        names = [v.get("name") or v.get("id") for v in value if isinstance(v, dict)]
        return [str(n)[:40] for n in names if n][:20] or len(value)
    return str(value)[:40] if isinstance(value, str) else value


def _kits(game: Path, path: Path) -> bool:
    first = path.relative_to(game).parts[0]
    return first in ("kit", "shaders", "build", "pictures", ".godot", ".ganjalf")


def digest(game: Path, said: list[str]) -> str:
    """What the verdict was given on: another text, another verdict."""
    seen = hashlib.sha256(json.dumps(said, ensure_ascii = False).encode())
    for path in sorted(game.rglob("*")):
        if path.suffix not in (".json", ".gd", ".tscn", ".glb", ".gltf") or _kits(game, path):
            continue
        if path.is_file():
            seen.update(path.relative_to(game).as_posix().encode())
            seen.update(path.read_bytes())
    return seen.hexdigest()


def steps(game: Path, first: list[dict]) -> list[dict]:
    """Who is played, from all sides, then the first view, the people and the places."""
    data = _read(game / "game.json")
    player = data.get("player") if isinstance(data.get("player"), dict) else {}
    out: list[dict] = []
    if player.get("model"):
        # Dressed as in the game: with all its own weapons shown, a girl with a sword was judged an archer.
        items = data.get("items") if isinstance(data.get("items"), dict) else {}
        weapon = items.get(player.get("weapon"))
        hold = (
            (weapon.get("hold") if isinstance(weapon, dict) else None) or player.get("hold") or []
        )
        played = {"do": "model", "name": _PLAYED, "asset": str(player["model"]), "hold": hold}
        played["animation"] = "Idle"
        if player.get("tint"):
            played["tint"] = str(player["tint"])
        out.append(played)
    out.append(first[0])
    people = data.get("characters")
    for name in list(people)[:1] if isinstance(people, dict) else []:
        out.append({"do": "shot", "name": f"person-{len(out)}", "at": name, "from": 5, "up": 2})
    return (out + first[1:])[:6]


def make_sheet(workdir: str, game: Path, taken: dict) -> Optional[str]:
    """The pictures as the reviewer opens them; None when the engine took none."""
    source = taken.get("sheet") or next(iter(taken.get("pictures") or []), None)
    if not source:
        return None
    source = Path(workdir, source) if not os.path.isabs(source) else Path(source)
    return _page(source, game, SHEET)


def _page(source: Path, game: Path, name: str) -> Optional[str]:
    from PIL import Image

    target = game / name
    try:
        with Image.open(source) as picture:
            page = picture.convert("RGB")
        page.thumbnail((1536, 1536))
        target.parent.mkdir(exist_ok = True)
        page.save(target, quality = 88)
    except (OSError, ValueError):
        return None
    return f"{game.name}/{name}"


# ---------------------------------------------------------------- a witness who knows nothing


def witness(game: Path, ask: Callable[[dict], str]) -> str:
    """Who is played, told by somebody who knows neither the request nor the names in the data.

    A reviewer that had read "Marina, the girl with the sword" looked at a knight in a closed helmet and
    wrote that the girl was there; so had the author, twice. Asked only what it sees, it says a knight."""
    picture = _page(game / "pictures" / f"{_PLAYED}.png", game, WHO)
    if picture is None:
        return ""
    report = ask(
        {
            "goal": "What does this picture show?",
            "tasks": [
                {
                    "id": "witness",
                    "agent": AGENT,
                    "task": (
                        f"Open {picture} with view_image. It shows one figure of a video game from several "
                        "sides. Nobody will tell you who it is meant to be: say only what can be seen, and "
                        "do not guess what is covered.\n"
                        "Write exactly one line SEEN: followed by a JSON object: "
                        '{"what": "person, animal, robot, ...", "looks_like": "man, woman, boy, girl, or '
                        'cannot tell", "face": "visible or covered", "hair": "...", "wears": "...", '
                        '"holds": "...", "a_stranger_would_call_it": "two or three words"}. '
                        "End with RESULT: done."
                    ),
                }
            ],
        }
    )
    found = re.search(r"^\W*SEEN\W*?:\W*?(?=\{)", str(report or ""), re.M)
    if found is None:
        return ""
    try:
        seen, _end = json.JSONDecoder().raw_decode(report, found.end())
    except ValueError:
        return ""
    return json.dumps(_short(seen), ensure_ascii = False)[:900]


# ---------------------------------------------------------------- the verdict


def question(
    said: list[str],
    what: str,
    sheet: str,
    names: list[str],
    seen: str = "",
) -> str:
    return (
        f"Open {sheet} with view_image. Its pictures, in order: {', '.join(names)}"
        " (who-is-played shows the player's character from several sides).\n\n"
        "WHAT THE USER WROTE, oldest first; a later message changes an earlier one:\n"
        f"{request_review.listed(said)}\n\n"
        "THE GAME'S DATA:\n"
        f"{what}\n\n"
        + (
            "WHO IS PLAYED, as described by somebody who saw only the picture and knew neither the request "
            f"nor the data:\n{seen}\n"
            "For how the player's character looks, this counts and the names in the data do not. A girl or "
            "a woman was asked for and this says man, knight or cannot tell: failed. The same for every "
            "other look the user asked for and this does not find.\n\n"
            if seen
            else ""
        )
        + "First write down every thing the user asked of the game that can be checked: who is played "
        "(woman or man, person or animal, clothes), place, time, style, kind of play, numbers of things, "
        "people, enemies, objects, story, ending, language. One thing each, in the user's own terms, at "
        f"most {request_review.MOST_POINTS}; nothing they did not ask, no wish of yours, nothing about how you were asked "
        "to work. Then judge each: passed (the pictures or the data show it), failed (it is missing or "
        "different: say what is there instead) or unverified (neither can show it, such as how it feels to "
        "play).\n"
        "Write exactly one line VISUAL_QC: followed by a JSON array: "
        '[{"id": 1, "asked": "the hero is a girl", "status": "failed", "reason": "who-is-played shows a '
        'man in armour"}]. "asked" in at most eight words; "reason" only for what is not '
        "passed, in at most twenty: a long answer is cut off and lost. Both in the user's language. End with "
        "RESULT: done."
    )


verdict = request_review.verdict


def kept(game: Path, mark: str) -> Optional[list[dict]]:
    """The verdict already given on exactly this game."""
    found = _read(game / VERDICT)
    points = found.get("points")
    return points if found.get("digest") == mark and isinstance(points, list) else None


def keep(game: Path, mark: str, points: list[dict]) -> None:
    path = game / VERDICT
    path.parent.mkdir(exist_ok = True)
    path.write_text(
        json.dumps({"digest": mark, "points": points}, ensure_ascii = False, indent = 1),
        encoding = "utf-8",
    )


def judge(
    workdir: str,
    game: Path,
    said: list[str],
    take_pictures: Callable[[list[dict]], dict],
    first: list[dict],
    ask: Callable[[dict], str],
) -> dict:
    """{points} or {skipped: why}. ``ask`` runs a plan, ``take_pictures`` plays steps in the engine."""
    if not said:
        return {"skipped": "the user's request for this game was not kept"}
    mark = digest(game, said)
    points = kept(game, mark)
    if points is not None:
        return {"points": points}
    wanted = steps(game, first)
    taken = take_pictures(wanted)
    if taken.get("ok") is False:
        return {"broken": taken}
    sheet = make_sheet(workdir, game, taken)
    if sheet is None:
        return {"skipped": "the engine took no pictures"}
    names = [str(step["name"]) for step in wanted if step.get("name")]
    task = question(said, facts(game), sheet, names, witness(game, ask))
    report = ask(
        {
            "goal": "Is it the game the user asked for?",
            "tasks": [{"id": "review", "agent": AGENT, "task": task}],
        }
    )
    points = verdict(report)
    if points is None and (points := verdict(report, cut = True)):
        # Not kept as the verdict on this game, so the rest is judged the next time. What it had already
        # found wrong is no less wrong.
        return {"points": points}
    if points is None:
        blind = "needs an active vision model" in str(report)
        return {
            "skipped": "the model in use cannot see pictures"
            if blind
            else "the reviewer's answer was not complete; try the review once more"
        }
    keep(game, mark, points)
    return {"points": points}


def tell(points: list[dict]) -> dict:
    """What the author of the game is told."""
    wrong = [p for p in points if p["status"] == "failed"]
    out: dict = {
        "asked_and_there": [p["asked"] for p in points if p["status"] == "passed"],
        "asked_and_missing": [{"asked": p["asked"], "found": p["reason"]} for p in wrong],
        "only_the_user_can_say": [p["asked"] for p in points if p["status"] == "unverified"],
    }
    return {k: v for k, v in out.items() if v}
