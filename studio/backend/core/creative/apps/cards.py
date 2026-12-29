# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio: animated title cards made in EffectCraft, and an ending that breathes.

One card for both uses: the ``closing`` step puts it after a composition someone animated, and the
director's films get it as a scene of its own (``film``). A card is a plain background, an optional
logo, a title, a thin line and a few words, which come in one after the other and stay to be read.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import textwrap
from pathlib import Path
from typing import Any, Optional

from . import mcp
from .contract import CapabilityError

MARK = "closing "  # every layer of a closing card is named so: a second one replaces the first
LOGO_ENDS = (".svg", ".png", ".jpg", ".jpeg", ".webp")
DEFAULT_SECONDS, MIN_SECONDS, MAX_SECONDS = 3.5, 2.0, 15.0
CROSS, OUT = 0.6, 0.8  # seconds the card comes in over, and the film goes out over
SOUND_FADE = 1.5
SILENT_DB = -60.0
_VEILS = range(35, 91, 5)  # percent of the card's background over a picture
_READABLE = 4.5  # contrast of the words with what is behind them (WCAG AA)
CARDS_DIR = "renders/cards"
CARD_FIELDS = ("title", "line", "logo", "background", "color", "accent", "font", "place")
PLACES = ("top", "middle", "bottom")
_VERSION = "3"  # part of a card's file name: a card made by an earlier recipe is not reused


def _command(session: mcp.Session, command: str, params: dict) -> Any:
    run = {"command": command, "params": params}
    return session.call("execute_command", run, timeout = 60)[0]


def _colour(value: Any, name: str, default: str) -> str:
    if value in (None, ""):
        return default
    if not isinstance(value, str) or not re.fullmatch(r"#?[0-9a-fA-F]{6}", value.strip()):
        raise CapabilityError(f"{name} is a colour written '#rrggbb', not {value!r}")
    return "#" + value.strip().lstrip("#").lower()


def _light(colour: str) -> float:
    parts = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    parts = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in parts]
    return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]


def _contrast(one: str, two: str) -> float:
    high, low = sorted((_light(one), _light(two)), reverse = True)
    return (high + 0.05) / (low + 0.05)


def clean(raw: Any) -> dict:
    """A card as it is kept: known fields, words within reason, colours that can be read."""
    if not isinstance(raw, dict):
        raise CapabilityError("a card is an object: {title, line?, logo?, background?, color?}")
    unknown = set(raw) - set(CARD_FIELDS)
    if unknown:
        raise CapabilityError(
            f"a card has no {', '.join(sorted(unknown))}: only {', '.join(CARD_FIELDS)}"
        )
    card = {}
    for key, most in (("title", 80), ("line", 160), ("font", 80), ("logo", 300)):
        text = raw.get(key)
        if text in (None, ""):
            continue
        if not isinstance(text, str) or len(text.strip()) > most:
            raise CapabilityError(f"the card's {key} is a text of at most {most} characters")
        card[key] = text.strip()
    if not card.get("title") and not card.get("logo"):
        raise CapabilityError("a card needs a title or a logo")
    if "logo" in card and not card["logo"].lower().endswith(LOGO_ENDS):
        raise CapabilityError(f"the card's logo is a picture file ({', '.join(LOGO_ENDS)})")
    place = str(raw.get("place") or "").strip().lower()
    if place:
        if place not in PLACES:
            raise CapabilityError(f"the card's place is one of {', '.join(PLACES)}")
        card["place"] = place
    card["background"] = _colour(raw.get("background"), "background", "#101014")
    paper = card["background"]
    readable = "#ffffff" if _light(paper) < 0.25 else "#141414"
    card["color"] = _colour(raw.get("color"), "color", readable)
    if _contrast(card["color"], paper) < 3:
        card["color"] = readable
    card["accent"] = _colour(raw.get("accent"), "accent", card["color"])
    return card


def _add(session: mcp.Session, command: str, params: dict, name: str) -> int:
    made = _command(session, command, params)
    layer = made["layer"]
    _command(session, "layer.rename", {"layer": layer, "name": name})
    _command(session, "layer.arrange", {"layers": [layer], "to": "front"})
    return layer


def _keys(session: mcp.Session, layer: int, path: str, *keys: tuple[float, Any]) -> None:
    session.call(
        "add_keyframe",
        {
            "layer": layer,
            "path": path,
            "keys": [{"time": round(t, 3), "value": v} for t, v in keys],
            "interpolation": "easyEase",
        },
        timeout = 60,
    )


def _property(session: mcp.Session, layer: int, path: str) -> dict:
    return session.call("get_property", {"layer": layer, "path": path}, timeout = 60)[0]


def _words(
    session: mcp.Session, text: str, name: str, size: float, colour: str, font: str, room: float
) -> tuple[int, float, float]:
    """A text layer whose middle is its anchor: (layer, scale that makes it fit, height)."""
    params: dict = {"text": text, "size": round(size, 1), "fill": colour, "position": [0, 0]}
    if font:
        params["font"] = font
    layer = _add(session, "layer.newText", params, name)
    middle = {"layers": [layer]}
    # Written from the left, the middle is half the width away from where the text begins. A new text is
    # centred: its middle is where it begins, it seemed to have no width, and a long title left the frame.
    _command(session, "layer.setText", {"layer": layer, "justify": "left"})
    _command(session, "layer.centerAnchor", middle)
    width = 2 * abs(_property(session, layer, "transform/anchor")["value"][0])
    lines = text.count("\n") + 1
    if lines > 1:
        _command(session, "layer.setText", {"layer": layer, "justify": "center"})
        _command(session, "layer.centerAnchor", middle)
    scale = min(1.0, room / width) if width else 1.0
    return layer, scale, size * (1 + 1.2 * (lines - 1)) * scale


def _veil(session: mcp.Session, card: dict, at: float) -> int:
    """How much of the card's background the picture on screen needs for the words to be read: a
    snowfield needs more than a night sky."""
    from PIL import Image

    shown = session.call("render_preview", {"time": round(at, 3)}, timeout = 120)[1]
    if not shown:
        return _VEILS[-1]
    with Image.open(io.BytesIO(shown[0])) as picture:
        width, height = picture.size
        # Where the words stand.
        top, low = {"top": (2, 11), "middle": (5, 15)}.get(card.get("place", ""), (9, 18))
        words = picture.convert("RGB").crop(
            (width // 8, height * top // 20, width * 7 // 8, height * low // 20)
        )
        data = words.resize((32, 18)).tobytes()
    spots = sorted((data[i : i + 3] for i in range(0, len(data), 3)), key = sum)
    # The part most like the words, leaving out the odd lamp or speck.
    light = _light(card["color"]) > _light(card["background"])
    worst = spots[int(len(spots) * (0.95 if light else 0.05))]
    paper = [int(card["background"][i : i + 2], 16) for i in (1, 3, 5)]
    for veil in _VEILS:
        mixed = (round(s + (p - s) * veil / 100) for s, p in zip(worst, paper))
        if _contrast(card["color"], "#" + "".join(f"{c:02x}" for c in mixed)) >= _READABLE:
            return veil
    return _VEILS[-1]


def _wrap(text: str, width: int) -> str:
    """In as few lines as ``width`` allows, and those as even as they can be: "18" was left alone under its line."""
    lines = textwrap.wrap(text, width, break_long_words = False)
    for narrower in range(width - 1, 0, -1):
        even = textwrap.wrap(text, narrower, break_long_words = False)
        if len(even) != len(lines) or max(map(len, even), default = 0) > width:
            break
        lines = even
    return "\n".join(lines) or text


def draw(
    session: mcp.Session,
    card: dict,
    size: tuple[float, float],
    start: float,
    end: float,
    *,
    over: bool,
    goes_out: bool,
    under: str = "",
) -> None:
    """The card on top of the open composition, from ``start`` to ``end``. ``over``: it comes in over
    what was there. ``goes_out``: it ends in black. ``under``: a video or picture of the film's size
    that shows behind the words, darkened so they can be read."""
    width, height = size
    unit = min(width, height)
    layers = []

    def solid(name: str, colour: str, w: float, h: float) -> int:
        params = {"name": name, "color": colour, "width": round(w), "height": round(h)}
        return _add(session, "layer.newSolid", params, name)

    paper = solid(f"{MARK}background", card["background"], width, height)
    layers.append(paper)
    if under:
        _command(session, "file.import", {"paths": [under]})
        shot = max(_items(session), key = lambda item: item["id"])
        layer = _add(session, "layer.addItem", {"item": shot["id"]}, f"{MARK}picture")
        layers.append(layer)
        veil = _veil(session, card, start + (end - start) * 0.6)
        _command(session, "layer.arrange", {"layers": [paper], "to": "front"})
        _keys(session, paper, "transform/opacity", (start, 0), (start + 1.2, veil))
    elif over:
        _keys(session, paper, "transform/opacity", (start, 0), (start + CROSS, 100))
    # What is on it, from the top down: (layer, height it takes, scale in %, air above it).
    stack: list[tuple[int, float, list[float], float]] = []
    if card.get("logo"):
        known = {i["id"] for i in _items(session)}
        _command(session, "file.import", {"paths": [card["logo"]]})
        item = next((i for i in _items(session) if i["id"] not in known), None)
        if item is None or not item.get("size"):
            raise mcp.McpError(f"the logo {os.path.basename(card['logo'])} could not be read")
        logo = _add(session, "layer.addItem", {"item": item["id"]}, f"{MARK}logo")
        tall = 0.32 if card.get("title") else 0.5
        w, h = item["size"]
        scale = min(tall * unit / h, 0.7 * width / w)
        stack.append((logo, h * scale, [scale * 100] * 2, 0))
    portrait = height > width
    if card.get("title"):
        text = _wrap(card["title"], 14 if portrait else 24)
        layer, scale, tall = _words(
            session,
            text,
            f"{MARK}title",
            unit * 0.115,
            card["color"],
            card.get("font", ""),
            width * 0.82,
        )
        stack.append((layer, tall, [scale * 100] * 2, unit * 0.07))
        rule = solid(f"{MARK}rule", card["accent"], unit * 0.16, max(2, unit * 0.005))
        stack.append((rule, unit * 0.005, [100, 100], unit * 0.045))
    if card.get("line"):
        text = _wrap(card["line"], 28 if portrait else 48)
        layer, scale, tall = _words(
            session,
            text,
            f"{MARK}line",
            unit * 0.05,
            card["color"],
            card.get("font", ""),
            width * 0.82,
        )
        stack.append((layer, tall, [scale * 100] * 2, unit * 0.055))
    air = [gap if index else 0 for index, (*_, gap) in enumerate(stack)]
    block = sum(tall for _, tall, *_ in stack) + sum(air)
    y = (height - block) / 2
    place = card.get("place") or ("bottom" if under else "middle")
    if place == "top":
        y = min(y, height * 0.1)
    elif place == "bottom":
        # Low, off the faces: in the middle the name of a shop stood on a child's mouth. Higher in an
        # upright film, whose last fifth is under the buttons of the app that shows it.
        y = max(y, height * (0.8 if portrait else 0.9) - block)
    at = start + (CROSS * 0.7 if over else 0.15)
    # A short card still has to be read: everything is in place by half of it.
    pause = min(0.3, max(0.05, (end - start) * 0.5 - 0.7) / max(1, len(stack)))
    for (layer, tall, scale, _), gap in zip(stack, air):
        y += gap
        middle = y + tall / 2
        y += tall
        layers.append(layer)
        _keys(session, layer, "transform/opacity", (at, 0), (at + 0.6, 100))
        place = [width / 2, middle + unit * 0.03]
        _keys(session, layer, "transform/position", (at, place), (at + 0.8, [width / 2, middle]))
        session.call(
            "set_property", {"layer": layer, "path": "transform/scale", "value": scale}, timeout = 60
        )
        at += pause
    if goes_out:
        black = solid(f"{MARK}fade", "#000000", width, height)
        layers.append(black)
        # Black before the last frame, or the film would end on a trace of the card.
        _keys(session, black, "transform/opacity", (end - OUT, 0), (end - 0.08, 100))
    _command(session, "layer.timing", {"layers": layers, "in": round(start, 3), "out": end})
    _command(session, "edit.deselectAll", {})


def _items(session: mcp.Session) -> list[dict]:
    return session.call("get_project", {}, timeout = 60)[0].get("items") or []


def _comp(session: mcp.Session) -> dict:
    return session.call("get_comp", {}, timeout = 60)[0]


def _our_fade(level: dict) -> bool:
    keys = level.get("keys") or []
    return len(keys) == 3 and keys[-1].get("value") == [SILENT_DB, SILENT_DB]


def fade_sound(session: mcp.Session, seconds: float = SOUND_FADE) -> list[str]:
    """Sound that is still playing when the composition ends goes down to nothing instead of being
    cut. Levels someone animated are left as they are. The names of the layers that fade."""
    comp = _comp(session)
    end = float(comp["duration"])
    seconds = min(seconds, end / 3)
    faded = []
    for layer in comp.get("layers") or []:
        if layer.get("type") != "Footage" or not (layer.get("switches") or {}).get("audio", True):
            continue
        try:
            level = _property(session, layer["id"], "audio/levels")
        except mcp.McpError:
            continue  # a picture: nothing to hear
        where = {"layer": layer["id"], "path": "audio/levels"}
        if level.get("animated"):
            if not _our_fade(level):
                continue
            if abs(level["keys"][-1]["compTime"] - min(end, float(layer["out"]))) < 0.05:
                faded.append(layer["name"])
                continue
            # The fade of an earlier, shorter version: back to its level, then where it ends now.
            value = level["keys"][0]["value"]
            _command(session, "prop.toggleAnimation", {**where, "value": False})
            _command(session, "prop.set", {**where, "value": value})
        else:
            value = level["value"]
        if float(layer["out"]) < end - 0.1:
            continue
        for time, drop in ((end - seconds, 0.0), (end - seconds * 0.45, -9.0), (end, None)):
            to = [SILENT_DB] * 2 if drop is None else [v + drop for v in value]
            key = {**where, "time": round(time, 3), "timeBase": "comp", "value": to}
            _command(session, "prop.addKey", key)
        faded.append(layer["name"])
    return faded


def has_closing(session: mcp.Session) -> bool:
    return any(str(x.get("name", "")).startswith(MARK) for x in _comp(session)["layers"])


def closing(session: mcp.Session, arguments: dict) -> dict:
    """The ``closing`` step: a closing card after the end of the open composition."""
    seconds = arguments.get("seconds", DEFAULT_SECONDS)
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise mcp.McpError("seconds is a number")
    if not MIN_SECONDS <= seconds <= MAX_SECONDS:
        raise mcp.McpError(f"seconds must be {MIN_SECONDS:g} to {MAX_SECONDS:g}")
    try:
        card = clean({k: v for k, v in arguments.items() if k != "seconds"})
    except CapabilityError as exc:
        raise mcp.McpError(str(exc)) from None
    comp = _comp(session)
    earlier = [x for x in comp["layers"] if str(x.get("name", "")).startswith(MARK)]
    film_end = float(comp["duration"])
    if earlier:
        film_end = min(float(x["in"]) for x in earlier)
        _command(session, "edit.clear", {"layers": [x["id"] for x in earlier]})
        comp["layers"] = [x for x in comp["layers"] if x not in earlier]
    end = round(film_end + float(seconds), 3)
    _command(session, "comp.settings", {"duration": end})
    # What was on screen at the end stays under the card while it comes in.
    for layer in comp["layers"]:
        if film_end - 0.05 <= float(layer["out"]) < film_end + CROSS:
            hold = {"layers": [layer["id"]], "out": round(film_end + CROSS, 3)}
            try:
                _command(session, "layer.timing", hold)
            except mcp.McpError:
                pass  # footage with nothing left to show
    size = float(comp["width"]), float(comp["height"])
    draw(session, card, size, film_end, end, over = True, goes_out = True)
    out = {"film_ends": film_end, "duration": end, "sound_fades": fade_sound(session)}
    if earlier:
        out["replaced"] = "the closing card that was there"
    return out


def film(
    workdir: str,
    card: dict,
    size: tuple[int, int],
    seconds: float,
    fps: int = 30,
    *,
    under: str = "",
) -> str:
    """A card as a video in the project, made once for each card, size and length. ``under``: a
    video of the project, of that size, behind the words."""
    from . import paths, suite

    logo = ""
    if card.get("logo"):
        logo = paths.resolve(workdir, card["logo"], write = False, app = "effectcraft")
        if not os.path.isfile(logo):
            raise CapabilityError(f"the card's logo is not there: {card['logo']}")
    # The name of a graded copy says what is in it, so the name is enough here.
    parts = [_VERSION, card, list(size), seconds, fps, under]
    recipe = json.dumps(parts, sort_keys = True).encode()
    if logo:
        recipe += Path(logo).read_bytes()
    name = f"{hashlib.sha256(recipe).hexdigest()[:24]}.mp4"
    rel = f"{CARDS_DIR}/{name}"
    root = Path(workdir).resolve()
    directory = root.joinpath(*CARDS_DIR.split("/"))
    directory.mkdir(parents = True, exist_ok = True)
    if directory.resolve() != directory:
        raise CapabilityError(f"{CARDS_DIR} is linked")
    final = directory / name
    if final.is_file():
        return rel
    partial = directory / f"part-{name}"
    session = suite.open_session("effectcraft", str(root), directory)
    try:
        comp = {
            "name": "card",
            "width": size[0],
            "height": size[1],
            "frameRate": fps,
            "duration": seconds,
            "background": card["background"],
        }
        _command(session, "comp.new", comp)
        drawn = {**card, "logo": logo} if logo else card
        behind = paths.resolve(workdir, under, write = False, app = "effectcraft") if under else ""
        end = float(seconds)
        draw(session, drawn, size, 0.0, end, over = False, goes_out = False, under = behind)
        suite.render(session, str(partial), timeout = 600)
        os.replace(partial, final)
    except mcp.McpError as exc:
        raise CapabilityError(f"the animated card was not made: {exc}") from None
    finally:
        session.close()
        partial.unlink(missing_ok = True)
    return rel


def available() -> Optional[str]:
    """Why cards cannot be made here, or None."""
    from . import install

    if install.verify("effectcraft").get("intact"):
        return None
    return "animated cards are made with EffectCraft, which the user installs in Creative Studio, Applications"
