# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: reads game.json and world.json the way the engine will, and says what is wrong in
words the author can act on, before the slow part starts."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

STEPS = {"reach", "kill", "collect", "talk", "custom"}
BEHAVIOURS = {"hostile", "neutral", "shy", "calm"}


def near(word: str, words) -> str:
    found = difflib.get_close_matches(word, list(words), 3, 0.5)
    return f" (did you mean {', '.join(found)}?)" if found else ""


def read(path: Path, problems: list[str]) -> dict:
    try:
        found = json.loads(path.read_text(encoding = "utf-8"))
    except FileNotFoundError:
        problems.append(f"{path.name} is missing")
        return {}
    except ValueError as exc:
        problems.append(f"{path.name} is not valid JSON: {exc}")
        return {}
    if not isinstance(found, dict):
        problems.append(f"{path.name} must be an object")
        return {}
    return found


class Check:
    def __init__(self, game: Path, library: dict) -> None:
        self.game, self.models = game, library["models"]
        self.problems: list[str] = []
        self.used: set[str] = set()
        self.data = read(game / "game.json", self.problems)
        self.world = read(game / "world.json", self.problems)
        rules = game / "game" / "game.gd"
        text = rules.read_text(encoding = "utf-8", errors = "replace") if rules.is_file() else ""
        self.pays = re.search(
            r"^func reward\(", text, re.M
        )  # it may give what is no item, as experience
        places = self.world.get("places") or []
        self.places = {p.get("name") for p in places if isinstance(p, dict)}

    def model(
        self,
        name,
        where: str,
        *,
        needed: bool = True,
    ) -> None:
        if not name:
            if needed:
                self.problems.append(f"{where} has no model")
            return
        if not isinstance(name, str):
            self.problems.append(f"{where}: model must be a name")
        elif name in self.models:
            self.used.add(name)
        elif not (self.game / name.removeprefix("res://")).is_file():
            pack = name.split("/")[0]
            if pack in ("people", "scifi") and not any(
                n.startswith(f"{pack}/") for n in self.models
            ):
                self.problems.append(
                    f'{where}: "{name}" is in the realistic pack, which is not installed. Use another model, and '
                    'tell the user that "Giochi: modelli realistici" in Creative Studio, Applications, adds it'
                )
                return
            self.problems.append(f'{where}: there is no model "{name}"{near(name, self.models)}')

    def known(self, name, among, what: str, where: str) -> None:
        if name not in among:
            self.problems.append(f'{where}: there is no {what} "{name}"{near(str(name), among)}')

    def section(self, name: str, kind):
        found = self.data.get(name, kind())
        if not isinstance(found, kind) or (
            kind is dict and not all(isinstance(v, dict) for v in found.values())
        ):
            self.problems.append(
                f"game.json: {name} must be {'an object of objects' if kind is dict else 'a list'}"
            )
            return kind()
        return found

    def spot(self, entry: dict, where: str) -> None:
        if "place" in entry:
            self.known(entry["place"], self.places, "place in world.json called", where)
        for key in ("at", "offset"):
            value = entry.get(key)
            if value is not None and not (
                isinstance(value, list)
                and len(value) == 2
                and all(isinstance(v, (int, float)) for v in value)
            ):
                self.problems.append(f"{where}: {key} is [x, z] in metres")

    def hands(self, hold, model, where: str) -> None:
        can = self.models.get(model, {}).get("holds")
        for thing in hold if isinstance(hold, list) else ():
            if isinstance(thing, str) and "/" in thing:
                self.model(thing, f"{where}.hold")
            elif can is not None and thing not in can:
                self.problems.append(
                    f'{where}: {model} has no "{thing}" to hold; it has {", ".join(can)}, or give a '
                    'model of the library: "adventurers/sword_1handed"'
                )

    def run(self) -> list[str]:
        if self.problems:
            return self.problems
        data = self.data
        if self.world.get("style", "painted") not in ("painted", "realistic"):
            self.problems.append('world.json: style is "painted" or "realistic" (guide style)')
        items, people = self.section("items", dict), self.section("characters", dict)
        creatures, quests = self.section("creatures", dict), self.section("quests", dict)
        player = data.get("player") or {}
        self.model(player.get("model", "adventurers/Knight"), "player")
        self.hands(player.get("hold"), player.get("model", "adventurers/Knight"), "player")
        for name in [
            *(player.get("items") or {}),
            *([player["weapon"]] if player.get("weapon") else []),
        ]:
            self.known(name, items, "item", "player")
        for name, item in items.items():
            self.model(item.get("model"), f"items.{name}", needed = False)
            self.hands(item.get("hold"), None, f"items.{name}")  # whoever wields it
            if not isinstance(item.get("kind", ""), str):
                self.problems.append(f"items.{name}: kind is food, weapon or a word of your own")
        for name, who in people.items():
            self.model(who.get("model"), f"characters.{name}")
            self.hands(who.get("hold"), who.get("model"), f"characters.{name}")
            self.spot(who, f"characters.{name}")
            if "place" not in who and "at" not in who:
                self.problems.append(f"characters.{name} needs a place or at")
            for item in who.get("shop") or {}:
                self.known(item, items, "item", f"characters.{name}.shop")
            if who.get("shop"):
                self.known(data.get("money", "coin"), items, "item", "money")
        for name, item in items.items():
            gun = item.get("gun")
            if gun is None:
                continue
            if not isinstance(gun, dict) or item.get("kind") != "weapon":
                self.problems.append(f'items.{name}: "gun" is an object, on an item of kind weapon')
            elif gun.get("ammo"):
                self.known(gun["ammo"], items, "item", f"items.{name}.gun.ammo")
        for name, thing in [*items.items(), *creatures.items()]:
            shot = thing.get("shot")
            if isinstance(shot, dict) and shot.get("model"):
                self.model(shot["model"], f"{name}.shot")
        for name, beast in creatures.items():
            self.model(beast.get("model"), f"creatures.{name}")
            self.hands(beast.get("hold"), beast.get("model"), f"creatures.{name}")
            if beast.get("behaviour", "hostile") not in BEHAVIOURS:
                self.problems.append(
                    f"creatures.{name}: behaviour is {', '.join(sorted(BEHAVIOURS))}"
                )
            for drop in beast.get("drops") or {}:
                self.known(drop, items, "item", f"creatures.{name}.drops")
        for i, friend in enumerate(data.get("companions") or []):
            self.known(friend, creatures, "creature", f"companions[{i}]")
        for i, group in enumerate(self.section("spawns", list)):
            self.known(group.get("creature"), creatures, "creature", f"spawns[{i}]")
            self.spot(group, f"spawns[{i}]")
        for i, one in enumerate(self.section("pickups", list)):
            self.known(one.get("item"), items, "item", f"pickups[{i}]")
            self.spot(one, f"pickups[{i}]")
        for i, one in enumerate(self.section("chests", list)):
            self.model(one.get("model", "dungeon/chest"), f"chests[{i}]")
            self.spot(one, f"chests[{i}]")
            for item in one.get("items") or {}:
                self.known(item, items, "item", f"chests[{i}]")
            if one.get("needs"):
                self.known(one["needs"], items, "item", f"chests[{i}].needs")
        for name, quest in quests.items():
            self.quest(name, quest, items, people, creatures, quests)
        after = (data.get("ending") or {}).get("after")
        if after:
            self.known(after, quests, "quest", "ending.after")
        for place in self.world.get("places") or []:
            for prop in (place.get("props") or []) if isinstance(place, dict) else []:
                if isinstance(prop, dict):
                    self.model(prop.get("asset"), f"world.json, {place.get('name')}: a prop")
        return self.problems

    def quest(self, name, quest, items, people, creatures, quests) -> None:
        where = f"quests.{name}"
        if not quest.get("name"):
            self.problems.append(f"{where} needs a name")
        if quest.get("giver"):
            self.known(quest["giver"], people, "character", f"{where}.giver")
        elif not quest.get("auto"):
            self.problems.append(
                f'{where} never starts: give it a giver (a character), "auto": true, or call '
                f'Game.start_quest("{name}") in game/game.gd and set "auto": false'
            ) if "auto" not in quest else None
        if quest.get("after"):
            self.known(quest["after"], quests, "quest", f"{where}.after")
        steps = quest.get("steps")
        if not isinstance(steps, list) or not steps:
            self.problems.append(f"{where} needs steps")
            return
        among = {
            "reach": (self.places, "place"),
            "kill": (creatures, "creature"),
            "collect": (items, "item"),
            "talk": (people, "character"),
        }
        for i, step in enumerate(steps):
            at = f"{where}.steps[{i}]"
            kind = step.get("kind") if isinstance(step, dict) else None
            if kind not in STEPS:
                self.problems.append(f"{at}: kind is {', '.join(sorted(STEPS))}")
                continue
            if kind != "custom":
                self.known(step.get("target"), *among[kind], at)
            if step.get("place"):
                self.known(step["place"], self.places, "place in world.json called", at)
            if not step.get("text"):
                self.problems.append(f"{at} needs text: what the player reads")
        for item in quest.get("reward") or {}:
            if not self.pays:
                self.known(item, items, "item", f"{where}.reward")
