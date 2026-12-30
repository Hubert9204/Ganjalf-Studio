# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the ``check_wiring`` tool. Follows the current through everything a device is made of.

A drawing can look right and move nothing: both wires of a motor on the same +12 V, a relay without its supply, a
board nobody powers. Here every wire is a name shared by the pins it joins, every part is what it is for a direct
current (a resistance, a drop, a contact), and each state the board's pins and the buttons can be in is solved: which
load runs and which way round, what is a short, which pin gives more than it can.

It is a check of the connections, not of the parts: no heat, no noise, no starting current, nothing on the mains.
"""

from __future__ import annotations

import itertools
import json
import re
from typing import Any, Optional

from . import connections, programs, schematic
from .programs import EngineeringError

AREA = "wiring"
_MOST_PARTS, _MOST_STATES = 80, 128
_CLOSED, _OPEN = 0.02, 1e9
_OK = 0.7  # of its voltage, from where a load is said to run

# What each part is called, and the pins it has: those it cannot do without come first.
PARTS: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {
    "board": ((), (), "an Arduino: pins D0-D53, A0-A15, 5V, 3V3, VIN, GND; USB: true if powered from it"),
    "supply": (("+", "-"), (), "battery or power supply: volts, amps"),
    "relay_module": (("VCC", "GND", "IN", "COM"), ("NO", "NC"), "active: LOW or HIGH, volts of the coil"),
    "relay": (("A1", "A2", "COM"), ("NO", "NC"), "a bare relay: volts, amps of the coil"),
    "motor": (("+", "-"), (), "or pump, fan, solenoid: volts, amps"),
    "lamp": (("+", "-"), (), "or heater, buzzer, any load: volts, amps"),
    "led": (("+", "-"), (), "volts (its drop, 2)"),
    "resistor": (("1", "2"), (), "ohms; also a thermistor or a photoresistor"),
    "diode": (("+", "-"), (), "+ is the anode"),
    "capacitor": (("1", "2"), (), ""),
    "button": (("1", "2"), (), "or a switch, a reed contact"),
    "npn": (("B", "C", "E"), (), ""),
    "nmos": (("G", "D", "S"), (), "gate_volts to be fully on: 10, or 4.5 for a logic level one"),
    "h_bridge": (("VM", "GND", "IN1", "IN2", "OUT1", "OUT2"), ("EN", "VCC"), "L298N and the like, one motor"),
    "regulator": (("IN", "GND", "OUT"), (), "volts it gives, amps"),
    "module": (("VCC", "GND"), (), "a sensor, a display, a servo: amps; any other pin is a signal"),
}  # fmt: skip
_ALIASES = {
    "pump": "motor", "fan": "motor", "solenoid": "motor", "valve": "motor", "heater": "lamp", "buzzer": "lamp",
    "load": "lamp", "bulb": "lamp", "battery": "supply", "power": "supply", "arduino": "board", "switch": "button",
    "sensor": "module", "servo": "module", "display": "module", "mosfet": "nmos", "transistor": "npn",
    "thermistor": "resistor", "ntc": "resistor", "ldr": "resistor", "potentiometer": "module", "reed": "button",
    "motor_driver": "h_bridge", "converter": "regulator", "buck": "regulator",
}  # fmt: skip
_LOADS = ("motor", "lamp", "led")
_PIN_NAMES = {"ANODE": "+", "CATHODE": "-", "POSITIVE": "+", "NEGATIVE": "-", "A": "+", "K": "-", "V+": "+", "V-": "-",
              "VDD": "VCC", "VSS": "GND", "SIG": "IN", "S": "IN"}  # fmt: skip

TOOL = {
    "type": "function",
    "function": {
        "name": "check_wiring",
        "description": (
            "Check the wires of a device with a board, relays, motors, sensors: it follows the current in every state "
            "the pins and buttons can be in, and says which load runs and which way, what never runs, shorts, parts "
            "without supply or ground, overloaded pins, and pins the program uses that are not wired. Use it before "
            "giving any wiring or shopping list. It draws the picture of the wires itself. Two pins are joined "
            "when they have the same wire name. Low voltage only; it does not see heat, noise or starting currents."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "a short name; the list is kept in wiring/<name>.json",
                },
                "parts": {
                    "type": "array",
                    "description": (
                        'every part, supply and resistors included, e.g. [{"ref": "B1", "type": "supply", "volts": 12, '
                        '"amps": 2, "pins": {"+": "12V", "-": "GND"}}, {"ref": "U1", "type": "board", "pins": '
                        '{"VIN": "12V", "GND": "GND", "5V": "5V", "D7": "pump_in"}}, {"ref": "K1", "type": '
                        '"relay_module", "active": "LOW", "pins": {"VCC": "5V", "GND": "GND", "IN": "pump_in", "COM": '
                        '"12V", "NO": "pump+"}}, {"ref": "M1", "type": "pump", "volts": 12, "amps": 0.5, "pins": '
                        '{"+": "pump+", "-": "GND"}}]. label: what the user calls it, in their language ("pompa"), for '
                        "the picture. Types: "
                        + "; ".join(
                            f"{name} ({', '.join((*need, *may))}{': ' if need and more else ''}{more})"
                            for name, (need, may, more) in PARTS.items()
                        )
                    ),
                    "items": {"type": "object"},
                },
                "states": {
                    "type": "array",
                    "description": (
                        'what has to happen, e.g. [{"name": "watering", "pins": {"D7": "LOW"}, "pressed": [], '
                        '"expect": {"M1": "on"}}]; expect: on, off, forward, reverse. All the other states are tried too'
                    ),
                    "items": {"type": "object"},
                },
                "firmware": {
                    "type": "string",
                    "description": "the name given to build_firmware: its pins are compared with the wired ones",
                },
            },
            "required": ["name", "parts"],
        },
    },
}


def available() -> bool:
    return True


# --- reading ----------------------------------------------------------------------------------------


def _number(part: dict, key: str, default: float) -> float:
    try:
        value = float(part.get(key, default))
    except (TypeError, ValueError):
        raise EngineeringError(f"{part.get('ref')}: {key} is a number") from None
    if not 0 < value < 1e9:
        raise EngineeringError(f"{part.get('ref')}: {key} is more than zero")
    return value


def _with_named_pins(one: Any) -> Any:
    """A resistor given as ["5V", "sense"]: a part of two pins that are alike has only one way to be read."""
    if isinstance(one, dict) and isinstance(one.get("pins"), list) and len(one["pins"]) == 2:
        kind = str(one.get("type") or "").strip().lower().replace(" ", "_")
        if PARTS.get(_ALIASES.get(kind, kind), ((),))[0] == ("1", "2"):
            return {**one, "pins": dict(zip("12", one["pins"]))}
    return one


def _read(given: Any) -> tuple[list[dict], list[str]]:
    """(the parts, what is missing or wrong in how they are wired)."""
    if not isinstance(given, list) or not given or len(given) > _MOST_PARTS:
        raise EngineeringError(f"parts is a list of 1 to {_MOST_PARTS} parts")
    parts, wrong, refs = [], [], set()
    for one in given:
        one = _with_named_pins(one)
        if not isinstance(one, dict) or not isinstance(one.get("pins"), dict):
            raise EngineeringError(
                "each part has a ref, a type and its pins, each with the name of its wire"
            )
        ref = str(one.get("ref") or "").strip()[:30]
        if not ref or ref in refs:
            raise EngineeringError(f"{ref or 'a part'}: every part has a ref of its own")
        refs.add(ref)
        kind = str(one.get("type") or "").strip().lower().replace(" ", "_").replace("-", "_")
        kind = _ALIASES.get(kind, kind)
        if kind not in PARTS:
            raise EngineeringError(f"{ref}: type is one of {', '.join(PARTS)}")
        need, may, _ = PARTS[kind]
        pins = {}
        for pin, wire in one["pins"].items():
            name = str(pin).strip().upper()
            if name not in (*need, *may) and kind not in ("board", "module"):
                name = _PIN_NAMES.get(name, name)
                if name not in (*need, *may):
                    raise EngineeringError(
                        f"{ref}: a {kind} has the pins {', '.join((*need, *may))}, not {pin}"
                    )
            if kind == "module":
                name = {
                    "VDD": "VCC",
                    "+": "VCC",
                    "V+": "VCC",
                    "VIN": "VCC",
                    "5V": "VCC",
                    "-": "GND",
                }.get(name, name)
            if kind == "board" and re.fullmatch(r"\d{1,2}", name):
                name = f"D{name}"
            if wire is not None and str(wire).strip():
                pins[name] = str(wire).strip()
        left = [pin for pin in need if pin not in pins]
        if kind in ("relay", "relay_module") and "NO" not in pins and "NC" not in pins:
            left.append("NO or NC")
        if left:
            wrong.append(f"{ref} ({one.get('type')}): nothing is connected to {', '.join(left)}")
        label = " ".join(str(one.get("label") or "").split())[:40]
        parts.append(
            {
                **one,
                "ref": ref,
                "type": kind,
                "called": str(one.get("type")),
                "label": label,
                "pins": pins,
            }
        )
    return parts, wrong


def _lonely(parts: list[dict]) -> list[str]:
    at: dict[str, list[tuple[str, str]]] = {}
    for part in parts:
        for pin, wire in part["pins"].items():
            at.setdefault(wire, []).append((part["type"], f"{part['ref']}.{pin}"))
    return [
        f"the wire {wire!r} goes only to {pins[0][1]}: nothing at its other end"
        for wire, pins in at.items()
        # A supply of the board that nobody uses is no loose wire.
        if len(pins) == 1 and not (pins[0][0] == "board" and pins[0][1].endswith((".5V", ".3V3")))
    ]


# --- solving ----------------------------------------------------------------------------------------


def _solve(size: int, links: list, sources: list) -> Optional[list[float]]:
    """The voltage of every wire. ``links``: (a, b, ohms, volts in series from b to a); node 0 is the reference."""
    a = [[0.0] * (size + 1) for _ in range(size)]
    for i in range(size):
        a[i][i] += 1e-12
    for one, two, ohms, volts in (*links, *sources):
        g = 1 / ohms
        a[one][one] += g
        a[two][two] += g
        a[one][two] -= g
        a[two][one] -= g
        a[one][size] += g * volts
        a[two][size] -= g * volts
    a[0] = [1.0, *[0.0] * size]
    for i in range(size):
        best = max(range(i, size), key = lambda row: abs(a[row][i]))
        if abs(a[best][i]) < 1e-18:
            return None
        a[i], a[best] = a[best], a[i]
        for row in range(size):
            if row != i and a[row][i]:
                times = a[row][i] / a[i][i]
                a[row] = [x - times * y for x, y in zip(a[row], a[i])]
    return [a[i][size] / a[i][i] for i in range(size)]


class Circuit:
    def __init__(self, parts: list[dict]):
        self.parts = parts
        wires = list(dict.fromkeys(wire for part in parts for wire in part["pins"].values()))
        board = next((p for p in parts if p["type"] == "board"), None)
        self.board = board
        ground = (board or {}).get("pins", {}).get("GND") or next(
            (p["pins"].get("-") for p in parts if p["type"] == "supply" and "-" in p["pins"]),
            wires[0],
        )
        wires.remove(ground)
        self.node = {wire: i for i, wire in enumerate([ground, *wires])}

    def _at(self, part: dict, pin: str) -> Optional[int]:
        wire = part["pins"].get(pin)
        return None if wire is None else self.node[wire]

    def _links(self, pins: dict, pressed: set, on: dict) -> list:
        """Every part as resistances and drops, in the state the last solution put it in."""
        links: list = []

        def join(
            part,
            one,
            two,
            ohms,
            volts = 0.0,
            what = "",
        ) -> None:
            a, b = self._at(part, one), self._at(part, two)
            if a is not None and b is not None and a != b:
                links.append((a, b, ohms, volts, part["ref"], what or f"{one}-{two}"))

        for part in self.parts:
            kind, state = part["type"], on.get(part["ref"])
            if kind == "supply":
                volts = _number(part, "volts", 5)
                join(
                    part,
                    "+",
                    "-",
                    max(0.01, 0.02 * volts / _number(part, "amps", 1)),
                    volts,
                    "supply",
                )
            elif kind == "board" and state:
                join(part, "5V", "GND", 0.1, 5.0, "5V")
                join(part, "3V3", "GND", 0.3, 3.3, "3V3")
                for pin, level in pins.items():
                    join(part, pin, "GND", 25, 5.0 if level else 0.0, f"pin {pin}")
                for pin in part.get("pullups") or []:
                    if pin not in pins:
                        join(part, pin, "5V", 35_000)
                if "VIN" in part["pins"]:
                    join(part, "VIN", "GND", 200)
            elif kind == "regulator":
                join(part, "IN", "GND", 5000)
                if state:
                    join(part, "OUT", "GND", 0.05, _number(part, "volts", 5), "supply")
            elif kind == "relay_module":
                join(part, "VCC", "GND", _number(part, "volts", 5) / 0.07 if state else 5000)
                join(part, "IN", "VCC" if self._active_low(part) else "GND", 5000)
            elif kind == "relay":
                join(part, "A1", "A2", _number(part, "volts", 5) / _number(part, "amps", 0.07))
            elif kind in ("motor", "lamp"):
                join(part, "+", "-", _number(part, "volts", 12) / _number(part, "amps", 0.5))
            elif kind in ("led", "diode"):
                drop = _number(part, "volts", 2) if kind == "led" else 0.7
                ohms = 8 if kind == "led" else 0.3
                join(part, "+", "-", ohms if state else _OPEN, drop if state else 0.0)
            elif kind == "resistor":
                join(part, "1", "2", _number(part, "ohms", 10_000))
            elif kind == "button":
                join(part, "1", "2", _CLOSED if part["ref"] in pressed else _OPEN)
            elif kind == "npn":
                join(part, "B", "E", 20 if state else _OPEN, 0.7 if state else 0.0)
                join(part, "C", "E", 0.5 if state else _OPEN)
            elif kind == "nmos":
                join(part, "D", "S", 0.05 if state else _OPEN)
            elif kind == "module":
                join(part, "VCC", "GND", _number(part, "volts", 5) / _number(part, "amps", 0.02))
            elif kind == "h_bridge":
                join(part, "VM", "GND", 2000)
                for i in "12":
                    join(part, f"IN{i}", "GND", 50_000)
                    if state and state[0]:
                        join(part, f"OUT{i}", "VM" if state[int(i)] else "GND", 1.5)
            if kind in ("relay", "relay_module"):
                join(part, "COM", "NO", _CLOSED if state else _OPEN)
                join(part, "COM", "NC", _OPEN if state else _CLOSED)
        return links

    @staticmethod
    def _active_low(part: dict) -> bool:
        return str(part.get("active", "LOW")).upper() != "HIGH"

    def _now(self, part: dict, v: list[float], was: Any) -> Any:
        """Whether a part that switches is on, with these voltages."""

        def across(one: str, two: str) -> float:
            a, b = self._at(part, one), self._at(part, two)
            return 0.0 if a is None or b is None else v[a] - v[b]

        kind = part["type"]
        if kind == "board":
            fed = across("VIN", "GND") > 6 or bool(part.get("usb"))
            # Its own 5 V does not prove that something feeds it.
            return fed or (not was and across("5V", "GND") > 4.4) or (was and self._fed_at_5v(part))
        if kind == "regulator":
            return across("IN", "GND") > _number(part, "volts", 5) * 0.9
        if kind == "relay_module":
            if across("VCC", "GND") < 0.75 * _number(part, "volts", 5) or "IN" not in part["pins"]:
                return False
            return (
                across("VCC", "IN") > 2.5 if self._active_low(part) else across("IN", "GND") > 2.5
            )
        if kind == "relay":
            return abs(across("A1", "A2")) >= 0.7 * _number(part, "volts", 5)
        if kind in ("led", "diode"):
            drop = _number(part, "volts", 2) if kind == "led" else 0.7
            return across("+", "-") > (drop if not was else drop - 1e-6)
        if kind == "npn":
            return across("B", "E") > (0.7 if not was else 0.7 - 1e-6)
        if kind == "nmos":
            return across("G", "S") > 0.6 * min(_number(part, "gate_volts", 10), 6)
        if kind == "h_bridge":
            powered = across("VM", "GND") > 4 and (
                "EN" not in part["pins"] or across("EN", "GND") > 2
            )
            return powered, across("IN1", "GND") > 2, across("IN2", "GND") > 2
        return None

    def _fed_at_5v(self, board: dict) -> bool:
        """A supply or a regulator of about 5 V on the same wires as its 5V and GND."""
        for part in self.parts:
            plus, minus = ("+", "-") if part["type"] == "supply" else ("OUT", "GND")
            if part["type"] in ("supply", "regulator") and 4.4 <= _number(part, "volts", 5) <= 5.6:
                if (part["pins"].get(plus), part["pins"].get(minus)) == (
                    board["pins"].get("5V"),
                    board["pins"].get("GND"),
                ):
                    return True
        return False

    def _shorted(self, links: list, v: list[float]) -> set[str]:
        """Supplies asked for far more than they give, even for a moment: a short takes the voltage away, the relay
        that made it lets go, and it begins again."""
        limit = {
            p["ref"]: _number(p, "amps", 1)
            for p in self.parts
            if p["type"] in ("supply", "regulator")
        }
        return {
            ref
            for a, b, ohms, volts, ref, what in links
            if what == "supply" and abs(volts - (v[a] - v[b])) / ohms > 5 * limit[ref]
        }

    def state(self, pins: dict, pressed: set) -> dict:
        """What runs with these pins at these levels and these buttons pressed."""
        on: dict = {part["ref"]: False for part in self.parts}
        seen: list = []
        v: list[float] = []
        links: list = []
        shorted: set[str] = set()
        for _ in range(40):
            links = self._links(pins, pressed, on)
            v = _solve(len(self.node), [link[:4] for link in links], []) or [0.0] * len(self.node)
            shorted |= self._shorted(links, v)
            now = {part["ref"]: self._now(part, v, on[part["ref"]]) for part in self.parts}
            if now == on:
                break
            if now in seen:
                return {"unsteady": True, "on": now, "v": v, "links": links, "shorted": shorted}
            seen.append(now)
            on = now
        return {"unsteady": False, "on": on, "v": v, "links": links, "shorted": shorted}


def _loads(circuit: Circuit, found: dict) -> dict[str, str]:
    """How each load is: off, on (forward, reverse for a motor), weak, too much."""
    how = {}
    for part in circuit.parts:
        if part["type"] not in _LOADS:
            continue
        a, b = circuit._at(part, "+"), circuit._at(part, "-")
        volts = 0.0 if a is None or b is None else found["v"][a] - found["v"][b]
        if part["type"] == "led":
            amps = sum(
                (volts - link[3]) / link[2] for link in found["links"] if link[4] == part["ref"]
            )
            how[part["ref"]] = "too much" if amps > 0.035 else "on" if amps > 0.001 else "off"
            continue
        share = volts / _number(part, "volts", 12)
        name = (
            "off"
            if abs(share) < 0.15
            else "weak"
            if abs(share) < _OK
            else "too much"
            if abs(share) > 1.35
            else "on"
        )
        if name == "on" and part["type"] == "motor":
            name = "forward" if share > 0 else "reverse"
        how[part["ref"]] = name
    return how


def _faults(circuit: Circuit, found: dict) -> list[str]:
    """Shorts and pins that give more than they can."""
    said = [f"SHORT across {ref}" for ref in sorted(found["shorted"])]
    limit = {
        p["ref"]: _number(p, "amps", 1)
        for p in circuit.parts
        if p["type"] in ("supply", "regulator")
    }
    for a, b, ohms, volts, ref, what in found["links"]:
        amps = abs(volts - (found["v"][a] - found["v"][b])) / ohms
        if what == "supply" and amps > 1.3 * limit[ref] and ref not in found["shorted"]:
            said.append(f"{ref} gives {amps:.1f} A and can give {limit[ref]:g} A")
        elif what.startswith("pin ") and amps > 0.021:
            said.append(
                f"{ref} {what} gives {1000 * amps:.0f} mA: 20 is what it should, 40 the most it can bear"
            )
        elif what == "5V" and amps > 0.5:
            said.append(f"the 5V of {ref} gives {amps:.1f} A: it can give about 0.5")
    if found["unsteady"] and not found["shorted"]:
        said.append("it does not settle: something switches itself on and off")
    return said


# --- the whole check --------------------------------------------------------------------------------


def _named(pins: dict, pressed: set) -> str:
    said = [f"{pin} {'HIGH' if level else 'LOW'}" for pin, level in pins.items()]
    return ", ".join([*said, *(f"{ref} pressed" for ref in sorted(pressed))]) or "always"


def _outputs(parts: list[dict]) -> tuple[list[str], list[str]]:
    """The board's pins that drive something, and its other wired pins: a pin that can only be read is not driven."""
    board = next((p for p in parts if p["type"] == "board"), None)
    if board is None:
        return [], []
    driven = {
        wire
        for part in parts
        for pin, wire in part["pins"].items()
        if (part["type"], pin)
        in {("relay_module", "IN"), ("npn", "B"), ("nmos", "G"), ("h_bridge", "IN1"), ("h_bridge", "IN2"),
            ("h_bridge", "EN"), ("led", "+"), ("led", "-"), ("lamp", "+"), ("lamp", "-"), ("motor", "+"),
            ("motor", "-"), ("relay", "A1"), ("relay", "A2")}
    }  # fmt: skip
    rails = {
        part["pins"].get(p) for part in parts for p in ("GND", "5V", "3V3", "VIN") if part is board
    }
    rails |= {
        wire
        for part in parts
        if part["type"] in ("supply", "regulator")
        for wire in part["pins"].values()
    }
    # Through a resistor too: the base of a transistor, an LED. Not through a supply: a light sensor and a lamp are
    # both on the ground, and the pin that reads the one was taken for a pin that drives the other.
    driven -= rails
    for part in parts:
        if part["type"] == "resistor" and len(part["pins"]) == 2:
            one, two = part["pins"]["1"], part["pins"]["2"]
            if one in driven or two in driven:
                driven |= {one, two}
    signals = {
        pin: wire for pin, wire in board["pins"].items() if re.fullmatch(r"[DA]\d{1,2}", pin)
    }
    out = [pin for pin, wire in signals.items() if wire in driven and wire not in rails]
    return out, [pin for pin in signals if pin not in out]


def _supplied(circuit: Circuit, found: dict) -> list[str]:
    """What has no supply although it needs one, whatever the program does."""
    said = []
    for part in circuit.parts:
        ref, pins = part["ref"], part["pins"]
        if part["type"] == "board" and not found["on"][ref]:
            said.append(f"{ref} has no supply: it needs VIN (7-12 V) or 5V, and GND, or usb: true")
        if part["type"] == "board" and "VIN" in pins and pins["VIN"] == pins.get("5V"):
            # Seen live, in a drawing for a school: it works, and a USB cable plugged in then feeds two ways.
            said.append(
                f"VIN and 5V of {ref} are on the same wire: 5 V goes to the 5V pin alone, VIN takes 7-12 V "
                "or is left out"
            )
        if part["type"] in ("module", "relay_module", "h_bridge"):
            plus = "VM" if part["type"] == "h_bridge" else "VCC"
            if plus in pins and "GND" in pins:
                volts = found["v"][circuit._at(part, plus)] - found["v"][circuit._at(part, "GND")]
                if volts < (4 if plus == "VM" else 2.7):
                    said.append(f"{ref} has {volts:.1f} V between {plus} and GND: it does not work")
        if part["type"] in ("module", "relay_module", "h_bridge", "npn", "nmos") and circuit.board:
            own = pins.get("GND") or pins.get("E") or pins.get("S")
            ground = circuit.board["pins"].get("GND")
            if (
                own
                and ground
                and own != ground
                and part["type"] in ("module", "relay_module", "h_bridge")
            ):
                said.append(
                    f"the GND of {ref} is not joined to the GND of {circuit.board['ref']}: no signal passes"
                )
    return said


def _missing_parts(parts: list[dict], notes: list[str], outputs: list[str]) -> None:
    """What the solution cannot see: a diode across a coil, a resistor that holds an input."""
    ends = [set(p["pins"].values()) for p in parts if p["type"] == "diode"]
    for part in parts:
        if part["type"] not in ("motor", "relay"):
            continue
        two = {
            part["pins"].get(p) for p in (("+", "-") if part["type"] == "motor" else ("A1", "A2"))
        }
        for other in parts:
            if (
                other["type"] in ("npn", "nmos")
                and other["pins"].get("C" if other["type"] == "npn" else "D") in two
            ):
                if two not in ends:
                    notes.append(
                        f"{part['ref']} is switched by {other['ref']} with no diode across it: add one"
                    )
    board = next((p for p in parts if p["type"] == "board"), None)
    for part in parts:
        if part["type"] != "button" or board is None:
            continue
        wires = set(part["pins"].values())
        for pin, wire in board["pins"].items():
            held = any(p["type"] == "resistor" and wire in p["pins"].values() for p in parts)
            if wire in wires and re.fullmatch(r"[DA]\d+", pin) and not held and pin not in outputs:
                if pin not in (board.get("pullups") or []):
                    notes.append(
                        f"{pin} is held by nothing while {part['ref']} is open: INPUT_PULLUP in the program "
                        f'(then put "pullups": ["{pin}"] in the board), or a 10 kΩ resistor'
                    )


def _with_program(workdir: str, name: Any, parts: list[dict], outputs: list[str]) -> list[str]:
    """The pins the program really used on the simulated board, against the wired ones."""
    from . import firmware

    directory = programs.folder(workdir, firmware.AREA, name, "the program")
    try:
        seen = json.loads(programs.read_text(directory / "pins.json") or "")
    except ValueError:
        return [
            f"there is no simulated program {directory.name!r} to compare with: call build_firmware first"
        ]
    board = next((p for p in parts if p["type"] == "board"), None)
    wired = {pin for pin in (board or {}).get("pins", {}) if re.fullmatch(r"[DA]\d{1,2}", pin)}
    said = []
    for pin in seen["drives"]:
        if pin not in wired and pin != "D13":
            said.append(f"the program drives {pin}, and nothing is wired to it")
    for pin in seen["reads"]:
        if pin not in wired:
            said.append(f"the program reads {pin}, and nothing is wired to it")
    for pin in outputs:
        if pin not in seen["drives"]:
            said.append(f"{pin} is wired to be driven, and the program never drives it")
    known = set(seen["drives"]) | set(seen["reads"])
    for pin in sorted(wired - set(outputs) - known):
        if not seen.get("i2c") or pin not in ("A4", "A5", "D20", "D21"):
            said.append(f"{pin} is wired, and the program never uses it")
    return said


def _asked(circuit: Circuit, states: Any, outputs: list[str]) -> list[dict]:
    told = []
    for one in states if isinstance(states, list) else []:
        if not isinstance(one, dict):
            continue
        given = {str(k).strip().upper(): v for k, v in (one.get("pins") or {}).items()}
        given = {f"D{k}" if k.isdigit() else k: v for k, v in given.items()}
        strange = [pin for pin in given if pin not in (circuit.board or {}).get("pins", {})]
        if strange:
            raise EngineeringError(
                f"state {one.get('name')!r}: {strange[0]} is not a wired pin of the board"
            )
        pins = {
            pin: str(level).strip().upper() in ("HIGH", "1", "ON", "TRUE")
            for pin, level in given.items()
        }
        pressed = {str(ref) for ref in one.get("pressed") or []}
        found = circuit.state(pins, pressed)
        how = _loads(circuit, found)
        expect = {str(k): str(v).strip().lower() for k, v in (one.get("expect") or {}).items()}
        unknown = [ref for ref in expect if ref not in how]
        if unknown:
            raise EngineeringError(
                f"state {one.get('name')!r}: {unknown[0]} is not a load ({', '.join(how)})"
            )
        failed = [
            f"{ref} is {how[ref]}, and should be {want}"
            for ref, want in expect.items()
            if how[ref] != want and not (want == "on" and how[ref] in ("forward", "reverse"))
        ]
        silent = [pin for pin in outputs if pin not in pins]
        if failed and silent:
            failed.append(
                f"no level was given for {', '.join(silent)} in this state: pins says what the program puts there, not only "
                "what it reads"
            )
        failed += _faults(circuit, found)
        told.append({"state": str(one.get("name") or _named(pins, pressed)), "passed": not failed, "loads": how}
                    | ({"failed": failed} if failed else {}))  # fmt: skip
    return told


def simulate(
    arguments: dict,
    workdir: str,
    cancel_event = None,
) -> dict:
    parts, wrong = _read(arguments.get("parts"))
    circuit = Circuit(parts)
    outputs, _ = _outputs(parts)
    buttons = [p["ref"] for p in parts if p["type"] == "button"][:4]
    wrong += _lonely(parts)
    if not any(p["type"] == "supply" for p in parts) and not (circuit.board or {}).get("usb"):
        wrong.append("nothing gives any current: add the supply, or usb: true to the board")
    shown = outputs[:5]
    runs: dict[str, dict[str, list[str]]] = {}
    faults: dict[str, str] = {}
    unfed: Optional[list[str]] = None
    fed: set[str] = set()
    for levels in itertools.product((False, True), repeat = len(shown)):
        for pressed in itertools.product((False, True), repeat = len(buttons)):
            pins = dict(zip(shown, levels))
            down = {ref for ref, is_down in zip(buttons, pressed) if is_down}
            found = circuit.state(pins, down)
            named = _named(pins, down)
            if not found["shorted"]:
                here = _supplied(circuit, found)
                fed |= {w for w, at in circuit.node.items() if abs(found["v"][at]) > 2.5}
                unfed = here if unfed is None else [one for one in unfed if one in here]
            for ref, how in _loads(circuit, found).items():
                runs.setdefault(ref, {}).setdefault(how, []).append(named)
            for fault in _faults(circuit, found):
                faults.setdefault(re.sub(r"[\d.]+ (?:mA|A)", "", fault), f"{fault}, with {named}")
    wrong += unfed or []
    for ref, how in runs.items():
        works = {"on", "forward", "reverse"} & set(how)
        if not works:
            weak = (
                "is weak at best"
                if "weak" in how
                else "gets more than it bears"
                if "too much" in how
                else "NEVER RUNS"
            )
            wrong.append(f"{ref} {weak}, in any state of the pins and of the buttons")
        elif "off" not in how and len(how) == 1:
            wrong.append(f"{ref} is never off: nothing switches it")
        if works and "too much" in how:
            wrong.append(f"{ref} gets more than it bears, with {how['too much'][0]}")
    wrong += list(faults.values())
    notes: list[str] = []
    _missing_parts(parts, notes, outputs)
    if arguments.get("firmware"):
        wrong += _with_program(workdir, arguments["firmware"], parts, outputs)
    states = _asked(circuit, arguments.get("states"), outputs)
    failed = [state for state in states if not state["passed"]]
    wires: dict[str, list[str]] = {}
    for part in parts:
        for pin, wire in part["pins"].items():
            wires.setdefault(wire, []).append(f"{part['ref']}.{pin}")
    kept = programs.folder(workdir, AREA, arguments.get("name"), "the wiring")
    programs.write(
        kept / "wiring.json",
        json.dumps({k: arguments[k] for k in ("parts", "states") if k in arguments}, ensure_ascii = False, indent = 1),
    )  # fmt: skip
    answer: dict = {
        "ok": not wrong and not failed,
        "wrong": wrong,
        "loads": {
            ref: {
                state: names[:4] + ([f"… {len(names)} in all"] if len(names) > 4 else [])
                for state, names in how.items()
            }
            for ref, how in runs.items()
        },
        "wires": {wire: " — ".join(pins) for wire, pins in wires.items()},
        "parts": [f"{p['ref']}: {p['called']}" for p in parts],
        "files": [f"{AREA}/{kept.name}/wiring.json"],
    }
    programs.remove(
        kept, "*.kicad_sch", "*.pdf", "*.png", "parts.csv"
    )  # never of other wires than these
    if answer["ok"]:
        try:
            drawn = schematic.make(kept, workdir, parts, outputs, fed, cancel_event)
        except EngineeringError as exc:
            drawn = {"files": [], "kicad": f"there is no KiCad schematic: {exc}"}
        answer["files"] += [f"{AREA}/{kept.name}/{name}" for name in drawn.pop("files")]
        answer |= drawn
        said = drawn["kicad"]
        if isinstance(said, dict) and said["erc_errors"]:
            wrong += [f"KiCad (ERC): {one}" for one in said["erc_errors"]]
            answer["ok"] = False
    if answer["ok"]:
        connections.picture(parts, kept / f"{kept.name}.png")
        answer["picture"] = f"{AREA}/{kept.name}/{kept.name}.png"
        answer["files"].insert(1, answer["picture"])
        answer["table"] = connections.listed(parts)
    if notes:
        answer["advice"] = notes
    if states:
        answer["states"] = states
    if len(outputs) > len(shown):
        answer["not_tried"] = f"only {', '.join(shown)} were tried at both levels"
    if wrong or failed:
        answer["next"] = (
            "Correct the wires (or the program) and check again; do not give the user a drawing before."
        )
    elif not states:
        answer["next"] = (
            "The current goes round. Now say with states what has to run in each state of the program, and check again."
        )
    else:
        answer["next"] = (
            "Every load does what was asked, on paper. Show the user the picture, with the line "
            f"![]({answer['picture']}) in your answer, and under it the table, its headings and names in their language. "
            "Draw no wires yourself, neither with characters nor in a diagram: a drawing of yours was not checked. In a "
            "guide use the same picture, these parts and no others. Say that the parts themselves, heat and starting "
            "currents were not checked."
        )
    mains = [p["ref"] for p in parts if p["type"] == "supply" and _number(p, "volts", 5) > 60]
    if mains:
        # "A little light in the house", and a relay on 230 V beside the LED that did it already.
        answer["next"] = (
            f"MAINS VOLTAGE ({', '.join(mains)}). If the user asked for a small light, a sound or a notice, leave it out: "
            "an LED with its resistor on a pin of the board, or a 5 V buzzer, needs no relay; check that instead. Only if "
            "the thing itself works on the mains, say before the wires that this check knows nothing of insulation, "
            f"earth and fuses, and that this side is for an electrician. {answer['next']}"
        )
    return answer
