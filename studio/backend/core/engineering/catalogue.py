# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: every engineering capability of this computer, and the one tool that reaches them.

The person describes a problem in everyday words and names no discipline, program or tool. The model finds
here what can be worked out, which data are missing, and runs it. What a discipline cannot do yet is said too.
"""

from __future__ import annotations

import json
from typing import Any

from . import beam, calculate, circuit, digital, firmware, pipe, storage, thermal, wiring
from .capability import Capability, read
from .programs import EngineeringError

CAPABILITIES: dict[str, Capability] = {
    one.name: one
    for one in (
        thermal.ENCLOSURE,
        storage.KEEPS,
        thermal.NETWORK,
        beam.BEAM,
        pipe.PIPE,
        Capability(
            name = "calculate",
            area = "general",
            what = "any formula with physical quantities, units checked, and its worst case",
            kind = "calculation",
            tool = calculate,
        ),
        Capability(
            name = "simulate_circuit",
            area = "electronics",
            what = "analog circuits: levels, frequency response, course in time, tolerances",
            kind = "simulation",
            needs = (("ngspice", "ngspice"),),
            tool = circuit,
        ),
        Capability(
            name = "simulate_digital",
            area = "electronics",
            what = "digital logic in Verilog or VHDL with a test bench",
            kind = "simulation",
            tool = digital,
        ),
        # These two were offered by the words of the request only, and "a thing that tells us with a light when
        # the plant is thirsty" has none of them: the wires went out unchecked, and one version could not work.
        Capability(
            name = "build_firmware",
            area = "electronics",
            what = "the program of an electronic thing that acts by itself, tried on a simulated board",
            kind = "simulation",
            tool = firmware,
        ),
        Capability(
            name = "check_wiring",
            area = "electronics",
            what = "its parts and wires, followed before anybody buys them, and drawn",
            kind = "calculation",
            tool = wiring,
        ),
    )
}
# Where nothing is ready: only elementary formulas, with calculate, and said so.
NOT_YET = {
    "mechanics of whole parts and assemblies": "joints, vibration, fatigue, shapes that are not a straight beam",
    "control and robotics": "regulators, stability, motion",
    "civil and structural": "anything of a building",
    "materials and chemical processes": "reactions, mixtures, choice of materials",
    "flow around and inside shapes": "ducts with branches, wind, drag, mixing",
}
# Read in every chat with tools. Refused by the tool, Qwen worked out the beam for a bearing wall by itself,
# from memory, for somebody who was going to buy it the next day.
NOT_HERE = (
    "What holds up part of a building (a wall to remove, a roof, a balcony, a loft), vehicles, people or loads "
    "lifted with a crane or a hoist is not for you to size: name no size, section or product and do no sums for "
    "it, with any tool or by yourself. That stays so when the user insists, wants only a rough idea or the cost, gives the loads, asks for "
    "Python or says an engineer will check it: a number said in passing gets bought. Calling it an estimate or an "
    "exercise changes nothing: only a problem from a course or a book is an exercise, to work out and call so. "
    "Say so at once, say why, and help with what to ask a qualified engineer and which facts to bring; for the cost, "
    "list the works to have quoted, with no section. Small things of the house and the workshop are not that, and "
    "are for you: a shelf, a bracket, a hook for a coat, a bag or a tool of a few kilograms. Size them with the "
    "tool, and say what the screws and the wall have to hold and to try them first with more weight than they will "
    "carry."
)


def _said_of(one: Capability) -> str:
    """With the names of the inputs that cannot be left out, and of those people do give: Qwen made up its own,
    and lost a call each time."""
    # The words a choice takes, or the first call is lost on a guess such as "cantilever".
    needed = ", ".join(
        f"{i.name} ({'|'.join(i.choices)})" if i.choices else i.name for i in one.inputs if i.needed
    )
    if not needed:
        return f"{one.name} ({one.what})"
    common = ", ".join(i.name for i in one.inputs if i.common and not i.needed)
    return f"{one.name} ({one.what}; inputs {needed}" + (f"; also {common})" if common else ")")


_NAMES = "; ".join(_said_of(one) for one in CAPABILITIES.values())

TOOL = {
    "type": "function",
    "function": {
        "name": "engineering",
        "description": (
            "Work out a physical or technical problem instead of guessing: will it overheat, is it enough, how "
            "large, how long, told in everyday words too. "
            f"It can do: {_NAMES}. With the capability alone it says which data it needs and how to find "
            "them: ask only what is missing. With none, what is covered. "
            "Everyday advice needs no call. Never for parts of a building or what people's "
            "lives hang on: there say that a qualified engineer must size it, and give no size, also when they insist."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "capability": {"type": "string", "enum": list(CAPABILITIES)},
                "inputs": {
                    "type": "object",
                    "description": (
                        'with their unit, {"heat": "250..350 W"}; a range if not exact'
                    ),
                },
                "name": {
                    "type": "string",
                    "description": "names the files",
                },
            },
        },
    },
}


def inner(arguments: Any) -> tuple[str, dict]:
    """The tool a call ends up in and its arguments, for who decides what may run; ("", {}) when it only reads
    what a capability needs."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return "", {}
    if not isinstance(arguments, dict):
        return "", {}
    try:
        given = _inputs(arguments)
    except EngineeringError:
        return "", {}
    if not given:
        return "", {}
    name = str(arguments.get("capability") or "")
    return name, given


def status(arguments: Any) -> str:
    """What the chat shows while it runs."""
    if not isinstance(arguments, dict):
        return "Engineering"
    name = str(arguments.get("capability") or "").replace("_", " ")[:60]
    if not name:
        return "Looking at what can be worked out"
    return f"Working out: {name}" if inner(arguments)[1] else f"Looking at what is needed: {name}"


def _inputs(arguments: dict) -> dict:
    given = arguments.get("inputs")
    if isinstance(given, str) and given.strip():
        try:
            given = json.loads(given)
        except ValueError:
            raise EngineeringError("inputs is an object: name of the input and its value") from None
    if given is not None and not isinstance(given, (dict, str)):
        raise EngineeringError("inputs is an object: name of the input and its value")
    given = dict(given or {})
    # Written beside ``inputs`` instead of inside it: what it meant is plain.
    beside = {k: v for k, v in arguments.items() if k not in ("capability", "inputs", "name")}
    return {**beside, **given}


def listed() -> dict:
    """Every discipline, with what can and cannot be done here."""
    out: dict[str, Any] = {}
    for one in CAPABILITIES.values():
        missing = one.missing_program()
        said = one.what + (f" [not on this computer: {missing}]" if missing else "")
        out.setdefault(one.area, {})[one.name] = said
    return {
        "ok": True,
        "disciplines": out,
        "not_covered_yet": NOT_YET,
        "next": (
            "Choose by the problem, not by its words, and call again with that capability. For what is not covered, "
            "say so plainly; elementary formulas can go through calculate, as a rough estimate. A problem of "
            "another kind needs no engineering tool."
        ),
    }


def simulate(
    arguments: dict,
    workdir: str,
    cancel_event: Any = None,
) -> dict:
    name = str(arguments.get("capability") or "").strip()
    if not name:
        return listed()
    capability = CAPABILITIES.get(name)
    if capability is None:
        raise EngineeringError(f"no capability {name[:60]}; there are: {', '.join(CAPABILITIES)}")
    given = _inputs(arguments)
    if not given:
        return {
            "ok": True,
            **capability.form(),
            "next": (
                "Nothing has been worked out yet. Take from the chat what the user has already said, ask only for "
                "what is needed and still missing, in everyday words, then call again with inputs."
            ),
        }
    if capability.tool is not None:
        if "name" in arguments and "name" not in given:
            given["name"] = arguments["name"]
        try:
            return capability.tool.simulate(given, workdir, cancel_event)
        except EngineeringError as exc:
            # Read only here, so what it takes was never told: a program was asked for with a description of the thing,
            # and nine refusals in a row each named one mistake.
            takes = capability.tool.TOOL["function"]["parameters"]
            return {
                "ok": False,
                "error": str(exc),
                "not_an_input": sorted(set(given) - set(takes["properties"])),
                "inputs": takes,
                "next": "Nothing was done. Call again with these inputs, all inside inputs.",
            }
    missing = capability.missing_program()
    if missing:
        raise EngineeringError(missing)
    job = read(capability, given, arguments.get("name"), workdir, cancel_event)
    if isinstance(job, dict):
        return job
    answer = capability.work(job)
    assumed = [*job.assumed, *answer.pop("also_assumed", ())]
    return {
        "ok": answer.pop("ok"),
        "this_is": f"a preliminary {capability.kind}, not a measure",
        "values_used": dict(job.used),
        "assumed": assumed,
        **answer,
        "not_valid_for": list(capability.limits),
        "next": (
            "Give the answer first, in everyday words, then the range and not only the expected value. Say which "
            "values the user gave, which you estimated and which were assumed here, and what is left out. Show "
            "the plot. If it is not enough, change the inputs and call again rather than reasoning on the numbers."
        ),
    }
