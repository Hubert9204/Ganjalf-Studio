# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: when the engineering tools are offered, and how a call reaches them."""

from __future__ import annotations

import json
import os
import re
import zipfile
from typing import Any, Callable

from . import calculate, catalogue, circuit, digital, firmware, kicad, programs, wiring

_CIRCUIT = re.compile(
    r"\b(ng?spice|ltspice|netlist|circuit\w*|amplificator\w*|amplifier\w*|op-?amps?|operazional\w+|"
    r"transistor\w*|mosfet\w*|bjt|diod\w+|filtr\w+ (passa|rc|rl|lc|attiv|passiv)\w*|"
    r"(low|high|band)-?pass|slew ?rate|retroazion\w+|condensator\w+|capacitor\w*|"
    # A resistance is electrical unless it says of what: "modulo di resistenza", "resistenza a trazione".
    r"resistor\w*|(?<!modulo di )(?<!moduli di )resistenz[ae]\b(?! (termic|elastic|plastic|meccanic|"
    r"caratteristic|di calcolo|(a|alla|allo|all) ?'?(flession|trazion|compression|taglio|snervament|scorriment|"
    r"fatica|fuoco|rottur)))|"
    r"induttan\w+|raddrizzator\w+|rectifier\w*|oscillator\w*|bode|elettronic\w+|convertitor\w+ (buck|boost|dc))\b",
    re.IGNORECASE,
)
_DIGITAL = re.compile(
    r"\b(system)?verilog\b|\bvhdl\b|\bghdl\b|\bicarus\b|\btest-?bench\w*|\bflip-?flop\w*|\bfpga\w*|\brtl\b|"
    r"\bmacchin\w+ a stati\b|\bstate machine\w*|\bcontator\w+ (binari|modulo|sincron)\w*|\breti? logic\w+|"
    r"\baccelerator[ei] hardware\b|\bhardware accelerators?\b|\bhdl\b|\b(?-i:ASIC)\b|\brisc-?v\b|"
    r"\bclock gating\b|\bcircuit\w+ digital\w*|\bdigital circuits?\b|\blogica digitale\b|\bdigital logic\b|"
    r"\bsintesi logica\b|\blogic synthesis\b|\bregistr\w a scorrimento\b|\bshift registers?\b",
    re.IGNORECASE,
)
# "scheda" and "sensore" alone say too little: a graphics card is one, and a phone has the other.
_FIRMWARE = re.compile(
    r"\barduino\w*|\bplatformio\b|\bfirmware\b|\bmicrocontroll\w+|\bat(?:mega|tiny)\w*|\bavr\b|"
    r"\besp ?(?:32|8266)\w*|\bsketch arduino\b|\bdigitalWrite\b|\banalogRead\b",
    re.IGNORECASE,
)
# Who has never heard of a board asks for a thing that does something by itself, or for the program that
# goes inside it. A telephone too is a device that turns itself off: there, the user wants to build it.
_ALONE = r"(?:da sol[oaie]|automaticamente|in automatico|by itself|on its own|automatically)"
_THING = (
    r"(?:(?:aggeggi|congegn|marchingegn|gadget|contraption|gizmo)\w*|"
    r"(?:far|costrui|realizz|build|make|making)\w*[^.?!\n]{0,25}"
    r"\b(?:dispositiv\w+|apparecchi\w*|scatolett\w+|cos[oa]|qualcosa|device|box|something))"
)
_GADGET = re.compile(
    rf"\b{_THING}\b[^.?!\n]{{0,40}}\b(?:che|that|which|per|to)\b[^.?!\n]{{0,60}}\b{_ALONE}\b|"
    r"\bprogramma\b[^.?!\n]{0,40}\b(?:metter|caricar)(?:ci|gli|lo|e)\b[^.?!\n]{0,20}\b(?:dentro|sopra|scheda)\b|"
    r"\b(?:program|code|software) (?:to put|that goes|to load) (?:in|on|inside|into)\b[^.?!\n]{0,20}\b(?:it|board)\b",
    re.IGNORECASE,
)
# Case counts for the units: "5 A" is a current, "5 a settembre" is not.
_CALCULATION = re.compile(
    r"\b(?i:dimension(a|are|amento|iamo)|unit[àa] di misura|units? of measure|potenza dissipata|"
    r"caduta di tensione|frequenza di taglio|cut-?off frequency|voltage drop|legge di ohm|ohm's law|"
    r"thermal resistance|resistenza termica|momento torcente|torque|"
    r"(scienza|tecnica) delle costruzioni|resistenza dei materiali|momento (flettente|massimo|d'inerzia)|"
    r"modul[oi] di (resistenza|elasticit[àa]|young)|reazion[ei] vincolar[ei]|sforzo di taglio|"
    r"bending moment|section modulus|perdit[ae] di carico|numero di reynolds|reynolds number|"
    r"trasmissione del calore|termodinamica|thermodynamics)\b|"
    r"\d\s*(?:[kMGmunpµμ]?(?:ohm|Ohm|Ω|Hz|V|W|F|H|Pa|J|Wb|Nm|N|Wh)|[mk]?A|mAh|Ah)(?![A-Za-z0-9])"
)
_KICAD = re.compile(r"\bki-?cad\w*|\bgerbers?\b|\b(?-i:ERC|DRC)\b", re.IGNORECASE)
_BOARD = re.compile(f"{_FIRMWARE.pattern}|{_GADGET.pattern}", re.IGNORECASE)
_WIRED = re.compile(f"{_CIRCUIT.pattern}|{_GADGET.pattern}", re.IGNORECASE)
TOOLS = {
    "calculate": (calculate, _CALCULATION, ()),
    "simulate_circuit": (circuit, _WIRED, (".cir", ".net", ".sp", ".asc", ".kicad_sch")),
    "simulate_digital": (digital, _DIGITAL, (".v", ".sv", ".vhd", ".vhdl")),
    "build_firmware": (firmware, _BOARD, (".ino",)),
    "check_wiring": (wiring, _BOARD, (".ino",)),
    "check_kicad": (kicad, _KICAD, (".kicad_sch", ".kicad_pcb")),
}

# In every chat that can use tools: who has a problem of heat does not say "thermal resistance".
ALWAYS_TIP = (
    "When the user wants to know whether something physical will overheat, hold, be enough or fit, or how much "
    "of it is needed, work it out with the engineering tool rather than guessing numbers, also when they name no method. "
    "Ask only for data they alone can know, accept ranges, and say what is estimated, calculated, simulated or "
    "measured. Never invent data, sources or standards. When somebody wants to build a thing with electronics, a light "
    "that tells something, a sensor, an alarm, a motor, also when they name no board and only ask which parts to buy: "
    "first build_firmware, with tests of what it has to do, then check_wiring with every part and wire, both as tools "
    "or as capabilities of engineering; the list of parts, the program and the wires you give are those, and no "
    "other version that was not checked. If a thing ready to buy does it better, say so first. "
    + catalogue.NOT_HERE
)
TIP = (
    "Work out physical quantities with calculate, which checks the units. For a circuit find the expected "
    "values first, then simulate it and compare: pass your values as expected. State units, and which numbers are calculated, simulated or from a "
    "document. A simulation is not a proof that the real circuit works or is safe: with mains voltage, "
    "high current, lithium batteries or medical use, say that a qualified person must check it. For something "
    "the user will wire up: build the program with tests of what it has to do; then give check_wiring every part "
    "and every wire, supply and ground included, with what has to run in each state; only then draw, with those "
    "wires and no others. Tell the user apart what was compiled, simulated, checked on paper, and what only the "
    "real device can show."
)


_MOST_NAMES = 4000
_NOT_THE_USERS = {"node_modules", ".git", "__pycache__", ".venv", "venv", ".unsloth-packages"}


def _names_under(workdir: str) -> list[str]:
    """The files in the folders of the chat and in the archives it was given, up to so many: a project comes as a zip,
    and its sources are some folders down."""
    names: list[str] = []
    seen = 0
    for where, folders, files in os.walk(workdir):
        folders[:] = [f for f in folders if f not in _NOT_THE_USERS]
        for name in files:
            if name.lower().endswith(".zip"):
                try:
                    with zipfile.ZipFile(os.path.join(where, name)) as archive:
                        names += archive.namelist()
                except (OSError, ValueError, zipfile.BadZipFile):
                    pass
            names.append(name)
        seen += 1 + len(files)
        if len(names) >= _MOST_NAMES or seen >= _MOST_NAMES:
            break
    return names[:_MOST_NAMES]


def offered(asked: Callable[[Callable[[str], object]], bool], workdir: str) -> list[dict]:
    """The tools this chat is about: a message of the user says so, or the folder holds such files.

    ``asked`` tells whether what it is given is true of one of the user's messages: of any, not of the last,
    so that the list does not change under the model from one message to the next.

    Offered also where the program is missing: the answer then says what to install.
    """
    try:
        with os.scandir(workdir) as entries:
            names = [e.name for e in entries]
    except OSError:
        names = []
    held = [n.lower() for n in _names_under(workdir)]
    out = []
    for module, about, suffixes in TOOLS.values():
        if (
            asked(lambda text, about = about: about.search(text[-4000:]))
            or getattr(module, "AREA", None) in names
            or (suffixes and any(n.endswith(suffixes) for n in held))
        ):
            out.append(module.TOOL)
    return out


def tool(
    name: str,
    arguments: Any,
    workdir: str,
    cancel_event = None,
) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return f"Error: {name} arguments are not valid JSON"
    if not isinstance(arguments, dict):
        return f"Error: {name} needs an object"
    module = catalogue if name == catalogue.TOOL["function"]["name"] else TOOLS[name][0]
    answer = programs.guarded(lambda: module.simulate(arguments, workdir, cancel_event))
    if answer.get("error") and len(answer) == 2:
        return f"Error: {answer['error']}"
    text = json.dumps(answer, ensure_ascii = False)
    return text if answer["ok"] else f"Error: {text}"
