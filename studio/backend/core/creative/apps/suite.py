# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the agent drives a Craft app through the app's own MCP tools. What ``creative_suite`` runs.

The app lives for one call, in the OS sandbox with no network and no GPU, the project's originals
read-only. Its own automation roots let it read the project and write only in ``OUTPUT``. Only the
tools listed here are offered: document work, never the ones that drive a window. Paths in the
arguments are checked before the app sees them.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from .. import layout, protect
from . import cards, install, launch, locks, mcp, paths
from .contract import CapabilityError

OUTPUT = "assets/generated/suite"
# A plain wiring diagram takes 34. Time is what is bounded (_RUN_SECONDS); this only stops a runaway list.
MAX_STEPS = 120
_STEP_TEXT = 1500
_LOOK_TEXT = 7000  # a step that only looks was asked for its answer
_RUN_SECONDS = 600
# Argument names that hold a file. The second group also names other things in some commands
# ("output": "newLayer"), so there only a value that looks like a file is one.
_FILE_KEYS = frozenset({"path", "paths", "dir", "logo"})
_MAYBE_KEYS = frozenset({"file", "files", "folder", "out", "output", "destination", "src"})
_LOOKS_LIKE_FILE = re.compile(r"[/\\]|\.[A-Za-z0-9]{1,8}$")
# Steps that change nothing: a run of only these has nothing to keep.
_LOOKING = frozenset(
    {
        "list_commands",
        "command_list",
        "inspect_session",
        "doc_inspect",
        "inspect_document",
        "render_preview",
        "render_page",
        "get_project",
        "get_comp",
        "get_layer",
        "get_property",
        "describe_command",
        "list_effects",
        "list_fonts",
        "list_controls",
        "get_develop",
        "query_photos",
    }
)
_PICTURES = (
    "photocraft",
    "vectorcraft",
    "effectcraft",
    "designcraft",
    "lightcraft",
)  # their work is looked at before it is called done
# These run any command, so a path in their arguments can be either way.
_GENERIC = frozenset({"command_run", "command_batch", "execute", "execute_command", "batch"})
# In EffectCraft a "path" is mostly a property ("transform.opacity", "text/sourceText"): there a
# generic command's path is a file only when it is written like one.
_A_FILE_PATH = re.compile(
    r"^(/|~|assets/|renders/)|\.\.|\.(ecprojx?|mp4|mov|webm|mkv|avi|gif|png|jpe?g|webp|tiff?|exr|tga|svg|pdf|"
    r"psd|ai|wav|aiff?|mp3|flac|ogg|m4a|json|lottie|aepx?|xml|fcpxml|otio|edl|srt|txt|py)$",
    re.IGNORECASE,
)

# Ganjalf's own step: the app needs three calls and arithmetic for it, which small models get wrong.
_FIT_PAGE = {
    "name": "fit_page",
    "description": "Resize the page (artboard) to the drawing, with a margin on every side.",
    "inputSchema": {"properties": {"margin": {"type": "number"}}},
}

_RENDER_VIDEO = {
    "name": "render_video",
    "description": (
        "Render a composition to a video file (.mp4, .webm, .mov or .gif). Sound still playing at "
        "the end fades out, unless sound_end is 'cut' (a loop)."
    ),
    "inputSchema": {
        "properties": {
            "path": {"type": "string"},
            "comp": {"type": "any"},
            "sound_end": {"type": "fade|cut"},
        },
        "required": ["path"],
    },
}
_TEXT_BLOCK = {
    "name": "text_block",
    "description": (
        "Put styled text on a page, or with 'id' replace a text block that is there (same place "
        "unless you give rect): one entry per line or paragraph, each with its own size, colour "
        "and alignment. 'right' is text set at the right edge of the same line (a price, a page "
        "number, a time). Says how much did not fit."
    ),
    "inputSchema": {
        "properties": {
            "id": {"type": "number"},
            "page": {"type": "number, first is 1"},
            "rect": {"type": "[left, top, right, bottom] on the page, points"},
            "paragraphs": {
                "type": "[{text, right?, size?, color? '#rrggbb', bold?, italic?, font?, align? "
                "left|center|right|justify, space_after?, leader? '.'}]"
            },
        },
        "required": ["paragraphs"],
    },
}
_BOX = {
    "name": "box",
    "description": "Put a coloured rectangle or ellipse on a page: a background, a band, a line.",
    "inputSchema": {
        "properties": {
            "page": {"type": "number, first is 1"},
            "rect": {"type": "[left, top, right, bottom] on the page, points"},
            "color": {"type": "'#rrggbb'"},
            "shape": {"type": "rectangle|ellipse"},
        },
        "required": ["rect", "color"],
    },
}
_CENTER = {
    "name": "center_layers",
    "description": (
        "Put the exact middle of each layer (text, shape, picture) at one point, the composition's "
        "centre by default; it then also scales and turns around its middle. Do this right after "
        "making the layers, before animating them."
    ),
    "inputSchema": {
        "properties": {
            "layers": {"type": "list of layer names or ids"},
            "at": {"type": "[x, y]"},
        },
        "required": ["layers"],
    },
}
_CLOSING = {
    "name": "closing",
    "description": (
        "Add an animated closing card after the end of the open composition, which gets longer by "
        "'seconds': the picture crosses to a plain background, then logo, title and line come in, "
        "stay to be read and fade out with the music. Do it last, before render_video. Doing it "
        "again replaces the card."
    ),
    "inputSchema": {
        "properties": {
            "title": {"type": "string, the name to remember"},
            "line": {"type": "string, what to do or where: address, site, date, thanks"},
            "logo": {"type": "path of a picture of the project"},
            "seconds": {"type": "number, 3.5 if not given"},
            "background": {"type": "'#rrggbb'"},
            "color": {"type": "'#rrggbb', the texts"},
            "accent": {"type": "'#rrggbb', the thin line"},
            "font": {"type": "string"},
        },
    },
}
_VIDEO_FORMATS = {".mp4": "h264", ".webm": "webm", ".mov": "prores", ".gif": "gif"}

APPS: dict[str, dict] = {
    "soundcraft": {
        "about": (
            "audio editing and mixing: tracks, clips, effects, volume, export; also plays a melody, "
            "jingle, bells or rhythm written note by note"
        ),
        "list": "list_commands",
        "project": (".scraft", "open_session", "save_session", {"replace": True}),
        "tips": (
            "Find effects (compressor, reverb, eq...) and volume commands with action 'commands' and "
            "run them with execute. It "
            "also plays notes you write: right for an exact melody, a jingle, bells or a rhythm, "
            "while a whole piece in a style is creative_generate's (kind music). In a new_session: "
            "execute event.tempo {bpm}; track.new {kind: 'instrument', name, instrument: "
            "'subtractive_synth' (default) or 'drum_synth' (pitch 36 kick, 38 snare, 42 hat)}; "
            "midi.new_clip {track, start: 0, end}, end in samples; then one batch with calls "
            "[{command: 'midi.note_add', params: {clip, pitch, start_ticks, length_ticks, "
            "velocity}}], 60 is middle C and a beat is 960 ticks. Ids count up from 1 in the order "
            "things are made, tracks and clips together. The sound is mix.instrument_param {track, "
            "param, value}: osc1_wave and osc2_wave (0 saw, 1 square, 2 sine, 3 triangle), "
            "osc2_semitones, osc_mix, cutoff, amp_attack, amp_decay, amp_sustain, amp_release, "
            "level. A small bell: both waves 2, osc2_semitones 19, osc_mix 30, amp_attack 1, "
            "amp_decay 900, amp_sustain 0. mix.insert {track, plugin: 'plate_reverb'} adds space."
        ),
        "writes": frozenset({"save_session", "bounce_mix"}),
        "tools": (
            "list_commands",
            "execute",
            "batch",
            "inspect_session",
            "new_session",
            "open_session",
            "save_session",
            "import_audio",
            "bounce_mix",
        ),
        "headless": False,
    },
    "photocraft": {
        "about": "photo and raster image editing: layers, filters, adjustments, text, export",
        "list": "command_list",
        "project": (".pcraft", "doc_open", "doc_save", {}),
        "tips": (
            "Size a placed logo or picture for the canvas (a main element usually fills a third to "
            "two thirds of it) and pick colours that stand out from the background."
        ),
        "writes": frozenset({"doc_save", "doc_export", "doc_export_layers"}),
        "tools": (
            "command_list",
            "command_run",
            "command_batch",
            "doc_new",
            "doc_open",
            "doc_place",
            "doc_inspect",
            "doc_select",
            "doc_save",
            "doc_export",
            "doc_export_layers",
            "render_preview",
        ),
        "headless": True,
    },
    "vectorcraft": {
        "about": "vector drawing: logos, icons, illustrations, shapes, text, SVG/PDF export",
        "list": "command_list",
        "project": (".vectorcraft", "open_file", "save_file", {}),
        "writes": frozenset({"save_file", "export"}),
        "tools": (
            "command_list",
            "command_run",
            "command_batch",
            "doc_inspect",
            "inspect_document",
            "draw_shape",
            "draw_path",
            "set_paint",
            "add_text",
            "apply_effect",
            "pathfinder",
            "transform",
            "undo",
            "redo",
            "open_file",
            "save_file",
            "export",
            "render_preview",
        ),
        "own": (_FIT_PAGE,),
        "tips": (
            "A new document is a 612x792 page. Before exporting a logo, icon or illustration use "
            "fit_page, so the page ends around the drawing. Shapes get a black outline unless "
            "stroke is 'none'. To centre text on a shape: point text with justify center and x at "
            "the shape's centre. Exports are made for use elsewhere: SVG text becomes shapes "
            "(outlineText false keeps it as text), PNG has no background unless you draw one or "
            "give options {background: 'white'}."
        ),
        "headless": True,
    },
    "effectcraft": {
        "about": "motion graphics: animated titles, logo animations, effects, short video renders",
        "list": "list_commands",
        "project": (".ecproj", "open_project", "save_project", {}),
        "writes": frozenset({"save_project", "render_video"}),
        "tools": (
            "list_commands",
            "describe_command",
            "execute_command",
            "batch",
            "get_project",
            "get_comp",
            "get_layer",
            "get_property",
            "set_property",
            "add_keyframe",
            "add_effect",
            "list_effects",
            "list_fonts",
            "render_preview",
            "open_project",
            "save_project",
        ),
        "own": (_RENDER_VIDEO, _CENTER, _CLOSING),
        "properties": frozenset({"get_layer", "get_property", "set_property", "add_keyframe"}),
        "tips": (
            "Start with execute_command comp.new {width, height, frameRate, duration, background}, "
            "then layer.newText {text, size, fill, position}, layer.newSolid, or a picture "
            "(PNG, JPEG, SVG): file.import {paths}, then layer.addItem {item, position, duration}. "
            "Give each layer a name when you make it: every later step of the same call can use the "
            "name as layer. When a layer shows: layer.timing {layers, in, out} in seconds. Text starts at its position instead of being centred on it: use center_layers {layers, "
            "at} for exact placing, never pixels guessed from a picture. "
            "Animate with add_keyframe, e.g. path transform/opacity, keys [{time, value}]. "
            "A film with a story or a message (an ad, a trailer, a greeting, a presentation) must "
            "not stop at its last picture: give it closing {title, line, logo} and count its "
            "seconds in the length asked for. A logo animation, a loop, a countdown or a background "
            "does not need it. Finish with render_video."
        ),
        "headless": True,
    },
    "designcraft": {
        "about": "page layout: flyers, brochures, posters, menus, multi-page documents, PDF export",
        "list": "list_commands",
        "project": (".designcraft", "open_document", "save_document", {}),
        "writes": frozenset({"save_document", "export_png"}),
        "tools": (
            "list_commands",
            "execute",
            "batch",
            "inspect_document",
            "get_story",
            "set_story_text",
            "new_document",
            "open_document",
            "save_document",
            "place_image",
            "render_page",
            "export_png",
        ),
        "preview": "render_page",
        "own": (_TEXT_BLOCK, _BOX),
        "tips": (
            "Sizes are in points (A4 is 595x842, A5 420x595). Start with new_document {width, "
            "height, pages, margins}, then box for backgrounds, place_image {path, page, rect} for pictures and "
            "text_block for all text. Plan each page before drawing: one large title, clear groups, "
            "even margins, the content spread over the whole page. Look at every page with "
            "render_page {page}; the first page is 1 everywhere. To change a text, text_block with its "
            "id; to remove something, edit.clear {ids: [id]}. inspect_document gives the "
            "ids, transform.set {ids: [id], x, y, width, height} moves or resizes. PDF: a step "
            'with tool execute and arguments {"command": "file.exportPdf", "params": {"path": "flyer.pdf"}}.'
        ),
        "headless": True,
    },
    "lightcraft": {
        "about": "photo developing: exposure, colour, white balance, crop, presets, raw files",
        "list": "command_list",
        "project": None,  # its edits live in one library per Creative Studio project
        "writes": frozenset({"export"}),
        "tools": (
            "command_list",
            "command_run",
            "command_batch",
            "doc_inspect",
            "render_preview",
            "import",
            "query_photos",
            "select_photos",
            "list_controls",
            "get_develop",
            "set_develop",
            "apply_preset",
            "crop",
            "export",
        ),
        # The rest of import copies or moves files around.
        "only": {"import": frozenset({"paths", "album"})},
        "tips": (
            "import {paths} a photo once, then set_develop {values: {'light.exposure': 0.5}} (ids "
            "from list_controls) and export {path}. Edits are kept: later calls find the photo with "
            "query_photos and choose it with select_photos."
        ),
        "headless": True,
        "roots": False,  # it has no such options: the sandbox alone confines it
    },
}

TOOL = {
    "type": "function",
    "function": {
        "name": "creative_suite",
        "description": (
            "Draw, design and edit images and audio with the real creative apps of this Creative "
            "Studio project, using their own tools, instead of writing SVG or image code. "
            + " ".join(f"{name}: {spec['about']}." for name, spec in APPS.items())
            + " First action 'tools' (the app's tools and their arguments), then 'commands' with a "
            "query to find command ids for the generic execute/command_run tools, then 'run' with "
            "steps [{tool, arguments}]. The app is closed after each call, and its work is saved by "
            "itself as an editable project (result 'project'): to change it later, pass that as "
            "'project' and send only the new steps. Export what the user asked for in the same "
            "'run'. If a step fails, do not write the others again: action 'fix' with only the corrected "
            "step goes on from there. Paths are relative to the project; "
            f"saved and exported files go under {OUTPUT}/ (a bare file name lands there). Files in "
            "assets/source are the user's originals: read them, never write them. No network."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "app": {"type": "string", "enum": list(APPS)},
                "action": {"type": "string", "enum": ["tools", "commands", "run", "fix"]},
                "query": {
                    "type": "string",
                    "description": "commands: words in English, e.g. 'gaussian blur'; none: the families of commands",
                },
                "project": {
                    "type": "string",
                    "description": (
                        "run: the editable project to continue (from an earlier result), or a short "
                        "name for a new one"
                    ),
                },
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool": {"type": "string"},
                            "arguments": {"type": "object"},
                        },
                        "required": ["tool"],
                    },
                    "description": f"run: up to {MAX_STEPS} calls, in order; stops at the first error",
                },
            },
            "required": ["app", "action"],
        },
    },
}


def _project_path(workdir: str, given: str, *, app: str, write: Optional[bool]) -> str:
    """The absolute path for a path argument, inside the project; writes only under OUTPUT.

    ``write`` None: a file that does not exist yet is one to be written.
    """
    root = Path(workdir)
    text = given.strip()
    if not os.path.isabs(text):
        normal = text.replace("\\", "/")
        here, under = (root / normal).exists(), f"{OUTPUT}/{normal}"
        if write is None:
            write = not here and not (root / under).exists()
        if not here and not normal.startswith("assets/") and (write or (root / under).exists()):
            text = under
    elif write is None:
        write = not os.path.exists(text)
    full = paths.resolve(workdir, text, write = bool(write), app = app)
    base = os.path.join(workdir, *(OUTPUT.split("/") if write else ()))
    if full != base and not full.startswith(base + os.sep):
        where = f"saved files go under {OUTPUT}/" if write else "only project files can be used"
        raise CapabilityError(f"{given}: {where}")
    return full


def _checked(
    value: Any,
    workdir: str,
    *,
    app: str,
    tool_name: str,
    key: str = "",
) -> Any:
    """``value`` with every path argument checked and made absolute, however deeply it is nested."""
    if isinstance(value, dict):
        return {
            k: _checked(v, workdir, app = app, tool_name = tool_name, key = str(k))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_checked(v, workdir, app = app, tool_name = tool_name, key = key) for v in value]
    # A "path" can also be a list of points or of layer indexes: only text is a file.
    if not isinstance(value, str) or not value.strip():
        return value
    lowered = key.lower()
    named = lowered in _FILE_KEYS or lowered.endswith(("path", "dir"))
    if not named and lowered not in _MAYBE_KEYS:
        return value
    if tool_name in APPS[app].get("properties", ()):
        return value
    generic = tool_name in _GENERIC
    if generic and app == "effectcraft" and not _A_FILE_PATH.search(value.strip()):
        return value
    if (generic or not named) and not _LOOKS_LIKE_FILE.search(value):
        return value
    write: Optional[bool] = tool_name in APPS[app]["writes"]
    # Previews and the like can also keep their picture: only what opens a file needs it to exist.
    if generic or not (write or re.search("open|import|place", tool_name)):
        write = None
    return _project_path(workdir, value, app = app, write = write)


def _usable(app: str) -> tuple[str, ...]:
    return (*APPS[app]["tools"], *(own["name"] for own in APPS[app].get("own", ())))


class StepRefused(CapabilityError):
    """A step that may not run, found before any of them did."""

    def __init__(self, step: int, why: str) -> None:
        super().__init__(why)
        self.step = step


def check_steps(app: str, steps: Any, workdir: str) -> list[tuple[str, dict]]:
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        given = f", not {len(steps)}" if isinstance(steps, list) and steps else ""
        raise CapabilityError(f"steps must be a list of 1 to {MAX_STEPS} calls{given}")
    out = []
    for number, step in enumerate(steps, 1):
        try:
            out.append(_check_step(app, step, workdir))
        except CapabilityError as exc:
            raise StepRefused(number, str(exc)) from None
    return out


def _check_step(app: str, step: Any, workdir: str) -> tuple[str, dict]:
    spec = APPS[app]
    if not isinstance(step, dict) or set(step) - {"tool", "arguments"}:
        raise CapabilityError("each step is {tool, arguments}")
    name, arguments = _as_meant(app, step.get("tool"), step.get("arguments") or {})
    usable = _usable(app)
    if name not in usable:
        raise CapabilityError(f"{app} has no tool {name!r} here; use one of: {', '.join(usable)}")
    if not isinstance(arguments, dict):
        raise CapabilityError(f"the arguments of {name} must be an object")
    extra = sorted(set(arguments) - spec.get("only", {}).get(name, set(arguments)))
    if extra:
        raise CapabilityError(f"{name} does not take {', '.join(extra)} here")
    if app == "lightcraft" and name == "export":
        if not (arguments.get("path") or arguments.get("dir")):
            raise CapabilityError("export needs a path")
    return name, _checked(arguments, workdir, app = app, tool_name = name)


def _output_dir(workdir: str) -> Path:
    directory = Path(workdir).joinpath(*OUTPUT.split("/"))
    directory.mkdir(parents = True, exist_ok = True)
    if directory.resolve() != directory:
        raise CapabilityError(f"{OUTPUT} is linked")
    return directory


def _cli(app: str) -> str:
    checked = install.verify(app)
    if not checked.get("intact"):
        raise CapabilityError(
            f"{app} is not installed or changed after install; the user installs it in Creative "
            "Studio, Applications"
        )
    return checked["cli"]


def open_session(
    app: str,
    workdir: str,
    directory: Path,
    cli: str = "",
) -> mcp.Session:
    """The app, started in its sandbox without network, able to write only in ``directory``."""
    cli = cli or _cli(app)
    args = [cli, "mcp"]
    if APPS[app]["headless"]:
        args.append("--headless")
    if APPS[app].get("roots", True):
        args += ["--automation-read-root", workdir, "--automation-write-root", str(directory)]
    if APPS[app]["project"] is None:
        library = Path(workdir, *launch.APP_ENV_DIR.split("/"), app, "library")
        library.parent.mkdir(parents = True, exist_ok = True)
        args += ["--library", str(library)]
    launched = launch.start(
        args,
        workdir,
        app = app,
        read_only = (install.folder(app),),
        gpu = False,
        timeout = _RUN_SECONDS,
        offline = True,
    )
    try:
        return mcp.Session(launched, timeout = 30)
    except BaseException:
        launched.close()
        raise


def _offered(app: str, session: mcp.Session) -> list[dict]:
    found = session.request("tools/list", {}, 60).get("tools") or []
    return [tool for tool in found if tool.get("name") in APPS[app]["tools"]]


def _kind(spec: Any) -> str:
    """An argument's type as a few words: its choices, or how many of what a list holds."""
    if not isinstance(spec, dict):
        return "any"
    choices = spec.get("enum")
    if isinstance(choices, list) and choices:
        return "|".join(str(c) for c in choices if c is not None)[:160]
    kind = spec.get("type")
    if kind is None:
        options = [_kind(o) for o in spec.get("anyOf") or spec.get("oneOf") or []]
        return " or ".join(dict.fromkeys(o for o in options if o != "null"))[:160] or "any"
    names = [k for k in (kind if isinstance(kind, list) else [kind]) if k != "null"]
    if "array" in names:
        inside = _kind(spec.get("items"))
        count = spec.get("minItems")
        exact = f"{count} " if count and count == spec.get("maxItems") else ""
        names[names.index("array")] = f"list of {exact}{inside}"
    return " or ".join(names) or "any"


def _describe(tool: dict, *, full: bool = False) -> dict:
    schema = tool.get("inputSchema") or {}
    required = set(schema.get("required") or [])
    arguments = {}
    for name, spec in (schema.get("properties") or {}).items():
        kind = _kind(spec)
        about = (
            " ".join(str(spec.get("description") or "").split()) if isinstance(spec, dict) else ""
        )
        arguments[name + ("*" if name in required else "")] = (
            f"{kind}: {about[:140]}" if full and about else kind
        )
    return {
        "tool": tool.get("name"),
        "what": " ".join(str(tool.get("description") or "").split())[:200],
        "arguments": arguments,
    }


def _commands(listed: Any) -> list[dict]:
    items = listed.get("commands") if isinstance(listed, dict) else listed
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def _matches(listed: Any, query: str) -> Any:
    """The commands that fit the words best; without words, the families of commands there are."""
    items = _commands(listed)
    if not items:
        return str(listed)[:4000]
    words = query.lower().split()
    if not words:
        families: dict[str, int] = {}
        for item in items:
            family = str(item.get("id")).split(".")[0]
            families[family] = families.get(family, 0) + 1
        return {"families": families, "next": "search with one of these, or with words, as query"}
    scored = []
    for item in items:
        name = f"{item.get('id')} {item.get('label')}".lower()
        rest = str(item.get("params") or "").lower()
        # One word in the name outweighs all of them in the description.
        score = sum((10 if word in name else 1 if word in rest else 0) for word in words)
        if score:
            scored.append((-score, len(name), item))
    scored.sort(key = lambda entry: entry[:2])
    found = []
    for index, (_, _, item) in enumerate(scored[:25]):
        room = 900 if index < 6 else 160
        found.append(
            {
                k: (v[:room] if isinstance(v, str) else v)
                for k, v in item.items()
                if k in ("id", "label", "params")
            }
        )
    return {"matching": len(scored), "commands": found}


def _plugins(session: mcp.Session, query: str) -> dict:
    """SoundCraft's effects and instruments that fit the words: they are no commands, so a search
    for "compressor" found nothing and the work went on without one."""
    listed, _ = session.call("execute", {"command": "engine.plugins", "params": {}}, timeout = 60)
    items = [item for item in listed if isinstance(item, dict)] if isinstance(listed, list) else []
    words = query.lower().split()

    def fits(item: dict) -> bool:
        name = " ".join(str(item.get(k) or "") for k in ("id", "name", "category")).lower()
        return any(word in name for word in words)

    def one(param: dict) -> str:
        choices = param.get("choices") or []
        if choices:
            return ", ".join(f"{index} {name}" for index, name in enumerate(choices))
        lowest, highest, usual = (param.get(k) for k in ("min", "max", "default"))
        unit = str(param.get("unit") or "")
        return f"{lowest:g} to {highest:g} {'' if unit == 'None' else unit}".strip() + (
            f", usually {usual:g}"
        )

    found = [item for item in items if fits(item)]
    if not found:
        return {"plugins": [item.get("id") for item in items]} if items and not words else {}
    shown = [
        {
            "id": item.get("id"),
            "use": "mix.instrument {track, plugin, params}"
            if item.get("instrument")
            else "mix.insert {track, plugin, params}",
            "params": {
                param.get("id"): one(param)
                for param in item.get("params") or []
                if all(isinstance(param.get(k), (int, float)) for k in ("min", "max", "default"))
            },
        }
        for item in found[:4]
    ]
    return {"plugins": shown}


def _runner(app: str) -> tuple[str, str]:
    """The app's tool that runs a command by id, and what it calls the id."""
    tools = APPS[app]["tools"]
    for name, key in (
        ("execute_command", "command"),
        ("command_run", "id"),
        ("execute", "command"),
    ):
        if name in tools:
            return name, key
    raise CapabilityError(f"{app} runs no commands")


def _commands_told(app: str) -> dict[str, str]:
    """The commands the tips speak of, by their last name: "file.exportPdf" is called "exportPdf"."""
    told = re.findall(r"(?<![\w./])[a-z]+\.[a-zA-Z]+(?= \{|\")", APPS[app]["tips"])
    return {one.rsplit(".", 1)[1].lower(): one for one in told if not _LOOKS_LIKE_FILE.search(one)}


def _as_meant(app: str, name: Any, arguments: Any) -> tuple[Any, Any]:
    """A command named as a tool, or a tool named as a command, is what the step says it is."""
    runner, key = _runner(app)
    usable = _usable(app)
    if isinstance(name, str) and name not in usable:
        name = _commands_told(app).get(name.replace("_", "").lower(), name)
    if isinstance(name, str) and name not in usable and "." in name and isinstance(arguments, dict):
        inner = arguments.get("params")
        return runner, {key: name, "params": inner if isinstance(inner, dict) else arguments}
    if name == runner and isinstance(arguments, dict):
        given = arguments.get(key) or arguments.get("command") or arguments.get("id")
        params = arguments.get("params") or {}
        if given in usable and given != runner and isinstance(params, dict):
            return given, params
        if isinstance(given, str) and key not in arguments:
            return runner, {key: given, "params": params}
    return name, arguments


def _help(app: str, session: mcp.Session, name: str, arguments: dict) -> str:
    """What the failed step should have looked like, from the app's own descriptions."""
    try:
        runner, key = _runner(app)
        if name != runner:
            for tool in _offered(app, session):
                if tool.get("name") == name:
                    return f"{name} takes: {json.dumps(_describe(tool, full = True)['arguments'])[:2500]}"
            for own in APPS[app].get("own", ()):
                if own["name"] == name:
                    return f"{name} takes: {json.dumps(_describe(own)['arguments'])[:1500]}"
            return ""
        items = _commands(session.call(APPS[app]["list"], {}, timeout = 60)[0])
        given = str(arguments.get(key) or "")
        for item in items:
            if item.get("id") == given:
                return f"{given} takes: {str(item.get('params'))[:1500]}"
        ids = [str(item.get("id")) for item in items]
        near = difflib.get_close_matches(given, ids, 5, 0.5)
        words = " ".join(re.split(r"[^a-z]+", re.sub(r"([A-Z])", r" \1", given).lower())).strip()
        found = _matches(items, words) if words else {}
        near += [c["id"] for c in found.get("commands", [])[:8] if c["id"] not in near]
        return f"there is no command {given}; similar ones: {', '.join(near)}" if near else ""
    except Exception:  # noqa: BLE001 - the app's own message is still there
        return ""


# The steps after a failed one, per project and app, until the next call that works.
_waiting: dict[tuple[str, str], dict] = {}


def _files(directory: Path) -> dict[Path, int]:
    return {
        item: item.stat().st_mtime_ns
        for item in directory.rglob("*")
        if item.is_file() and not item.is_symlink()
    }


def _project_file(app: str, given: str, steps: list[tuple[str, dict]]) -> str:
    """The editable project of a run, relative to the project folder; "" for an app with a library."""
    if APPS[app]["project"] is None:
        return ""
    ext = APPS[app]["project"][0]
    name = given.strip().replace("\\", "/").rsplit("/", 1)[-1]
    if not name:
        exported = [a.get("path") for t, a in steps if t in APPS[app]["writes"]]
        name = next(
            (Path(path).stem for path in exported if isinstance(path, str)),
            f"{app}-{time.strftime('%Y%m%d-%H%M%S')}",
        )
    if name.lower().endswith(ext):
        name = name[: -len(ext)]
    name = re.sub(r"[^\w .-]+", "-", name).strip(" .-")[:80] or app
    return f"{OUTPUT}/{name}{ext}"


def _preview(directory: Path, workdir: str, images: list[bytes]) -> str:
    saved = ""
    for index, data in enumerate(images, 1):
        target = directory / f"preview-{time.time_ns()}-{index}.png"
        target.write_bytes(data)
        saved = paths.project_relative(workdir, str(target))
    return saved


# Large enough for any drawing: the app takes a side of 16,383.
_WHOLE = {"x": -8000, "y": -8000, "width": 16000, "height": 16000}


def _fit_page(session: mcp.Session, arguments: dict) -> dict:
    """VectorCraft's page around the art on it, plus a margin (default 6% of the longer side). The app fits it
    to what already touches the page: a diagram wider than the first 612 points came out cut on the right."""

    def place(page: dict) -> None:
        params = {"index": 0, **{key: page[key] for key in _WHOLE}}
        session.call("command_run", {"id": "artboard.setProps", "params": params}, timeout = 60)

    found, _ = session.call("inspect_document", {}, timeout = 60)
    before = found["artboards"][0]
    if len(found["artboards"]) == 1:  # with more pages, what is outside this one is another's
        place(_WHOLE)
    try:
        session.call("command_run", {"id": "artboard.fitToArt", "params": {"index": 0}}, timeout = 60)
    except mcp.McpError:  # nothing is drawn
        place(before)
        raise
    found, _ = session.call("inspect_document", {}, timeout = 60)
    page = found["artboards"][0]
    margin = arguments.get("margin")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not 0 <= margin <= 5000:
        margin = round(0.06 * max(page["width"], page["height"]), 1)
    sized = {
        "x": page["x"] - margin,
        "y": page["y"] - margin,
        "width": page["width"] + 2 * margin,
        "height": page["height"] + 2 * margin,
    }
    place(sized)
    return sized


def _page_corner(session: mcp.Session, page: Any) -> tuple[int, float, float]:
    """(spread, x, y) of a page's top left corner; facing pages share one spread."""
    number = page if isinstance(page, int) and not isinstance(page, bool) else 1
    found, _ = session.call("inspect_document", {}, timeout = 60)
    for spread in found.get("spreads") or []:
        for one in spread.get("pages") or []:
            if one.get("index") == number - 1:
                return spread["index"], one["bounds"][0], one["bounds"][1]
    raise mcp.McpError(f"there is no page {number}: the first one is 1 of {found.get('pageCount')}")


def _need_rect(rect: Any) -> None:
    if (
        not isinstance(rect, list)
        or len(rect) != 4
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in rect)
        or rect[2] <= rect[0]
        or rect[3] <= rect[1]
    ):
        raise mcp.McpError("rect is [left, top, right, bottom], right and bottom being larger")


def _on_page(session: mcp.Session, arguments: dict, content: str, **more: Any) -> dict:
    rect = arguments.get("rect")
    _need_rect(rect)
    spread, x, y = _page_corner(session, arguments.get("page"))
    placed = [rect[0] + x, rect[1] + y, rect[2] + x, rect[3] + y]
    params = {"spread": spread, "rect": placed, "content": content, **more}
    return _execute(session, "frame.create", params)


def _execute(session: mcp.Session, command: str, params: dict) -> Any:
    return session.call("execute", {"command": command, "params": params}, timeout = 60)[0]


def _swatch(session: mcp.Session, colour: Any) -> str:
    if not isinstance(colour, str) or not re.fullmatch(r"#?[0-9a-fA-F]{6}", colour.strip()):
        raise mcp.McpError(f"a colour is written '#rrggbb', not {colour!r}")
    value = "#" + colour.strip().lstrip("#").lower()
    try:
        made = _execute(session, "swatch.create", {"name": f"c{value[1:]}", "color": value})
        return made["name"]
    except mcp.McpError:  # it is there from an earlier step
        return f"c{value[1:]}"


def _box(session: mcp.Session, arguments: dict) -> dict:
    fill = _swatch(session, arguments.get("color"))
    shape = "ellipse" if arguments.get("shape") == "ellipse" else "rectangle"
    made = _on_page(session, arguments, "unassigned", shape = shape)
    _execute(session, "object.fill", {"ids": [made["id"]], "swatch": fill})
    _execute(session, "object.stroke", {"ids": [made["id"]], "swatch": "[None]"})
    return {"id": made["id"]}


def _place_image(session: mcp.Session, arguments: dict) -> tuple[Any, list[bytes]]:
    """A picture placed like a box and a text: by its page and rect, whole and in the middle of it."""
    given = dict(arguments)
    page, rect = given.pop("page", None), given.pop("rect", None)
    if rect is not None:
        _need_rect(rect)
        left, top, right, bottom = rect
        width, height = right - left, bottom - top
        ratio = _ratio(given.get("path"))
        if ratio and width / ratio > height:
            left, width = left + (width - height * ratio) / 2, height * ratio
        elif ratio:
            top += (height - width / ratio) / 2
        given = {**given, "x": left, "y": top, "width": width}
    spread, x, y = _page_corner(session, page)
    given = {**given, "spread": spread, "x": given.get("x", 0) + x, "y": given.get("y", 0) + y}
    return session.call("place_image", given, timeout = 120)


def _ratio(path: Any) -> float:
    """Width over height as the picture is seen; 0 where it cannot be told, a drawing for one."""
    from PIL import Image, ImageOps
    try:
        with Image.open(path) as picture:
            width, height = ImageOps.exif_transpose(picture).size
        return width / height
    except Exception:  # noqa: BLE001 - the app may read what Pillow does not
        return 0.0


def _text_block(session: mcp.Session, arguments: dict) -> dict:
    """A text frame with its styles, or nothing: a block that fails half way is taken away."""
    old = arguments.get("id")
    if old is not None:
        arguments = {**_place(session, old), **arguments}
    made: dict = {}
    try:
        out = _write_block(session, arguments, made)
    except mcp.McpError:
        if made:
            _execute(session, "edit.clear", {"ids": [made["id"]]})
        raise
    if old is not None:
        _execute(session, "edit.clear", {"ids": [old]})
    return out


def _place(session: mcp.Session, item: Any) -> dict:
    """The page and rect of an object, as text_block takes them."""
    found, _ = session.call("inspect_document", {}, timeout = 60)
    for spread in found.get("spreads") or []:
        for one in spread.get("items") or []:
            if one.get("id") != item:
                continue
            left, top, right, bottom = one["bounds"]
            pages = spread["pages"]
            page = next((p for p in pages if p["bounds"][0] <= left < p["bounds"][2]), pages[0])
            x, y = page["bounds"][:2]
            return {"page": page["index"] + 1, "rect": [left - x, top - y, right - x, bottom - y]}
    raise mcp.McpError(f"there is no object with id {item}")


def _crossing_texts(session: mcp.Session) -> list[str]:
    """Text frames that lie on each other, which nobody wants on a page."""
    try:
        found, _ = session.call("inspect_document", {}, timeout = 60)
        out = []
        for spread in found.get("spreads") or []:
            texts = [
                (item["id"], item["bounds"])
                for item in spread.get("items") or []
                if item.get("story") is not None and not item.get("hidden")
            ]
            for index, (one, a) in enumerate(texts):
                for two, b in texts[index + 1 :]:
                    wide = min(a[2], b[2]) - max(a[0], b[0])
                    high = min(a[3], b[3]) - max(a[1], b[1])
                    if wide > 3 and high > 3:
                        out.append(
                            f"text blocks {one} and {two} overlap by {high:.0f} pt: move one"
                        )
        return out[:8]
    except (mcp.McpError, KeyError, TypeError, AttributeError):
        return []


def _write_block(session: mcp.Session, arguments: dict, made: dict) -> dict:
    given = arguments.get("paragraphs")
    if isinstance(given, str):
        given = [given]
    if not isinstance(given, list) or not given:
        raise mcp.McpError("paragraphs is a list of {text, size, color, bold, align, ...}")
    lines = [{"text": item} if isinstance(item, str) else item for item in given]
    if any(not isinstance(line, dict) or not isinstance(line.get("text"), str) for line in lines):
        raise mcp.McpError("each paragraph needs a text")
    texts = []
    for line in lines:
        text = " ".join(line["text"].split())
        texts.append(f"{text}\t{line['right']}" if line.get("right") not in (None, "") else text)
    made.update(_on_page(session, arguments, "text", text = "\n".join(texts)))
    width = arguments["rect"][2] - arguments["rect"][0]
    at, warnings = 0, []
    for line, text in zip(lines, texts):
        size = len(text.encode("utf-8"))
        where = {"story": made["story"], "anchor": at, "focus": at + size}
        at += size + 1
        if not size:
            continue
        _execute(session, "text.select", where)
        letters: dict[str, Any] = {}
        if isinstance(line.get("size"), (int, float)):
            letters["size"] = line["size"]
        if line.get("color"):
            letters["fill"] = _swatch(session, line["color"])
        if isinstance(line.get("font"), str):
            letters["fontFamily"] = line["font"]
        style = " ".join(n for n, k in (("Bold", "bold"), ("Italic", "italic")) if line.get(k))
        if style:
            letters["fontStyle"] = style
        if letters:
            said = _execute(session, "type.char", {"attrs": letters})
            warnings += (said or {}).get("warnings") or []
        block: dict[str, Any] = {"hyphenate": False}
        if line.get("align") in ("left", "center", "right", "justify"):
            block["align"] = line["align"]
        if isinstance(line.get("space_after"), (int, float)):
            block["spaceAfter"] = line["space_after"]
        if "\t" in text:
            stop = {"position": width - 1, "align": "right"}
            if line.get("leader"):
                stop["leader"] = str(line["leader"])[:8]
            block.update(tabs = [stop], align = "left")
        _execute(session, "type.para", {"attrs": block})
    story, _ = session.call("get_story", {"story": made["story"]}, timeout = 60)
    out = {"id": made["id"], "story": made["story"], "lines": story.get("lines")}
    if story.get("overset") is not None:
        out["does_not_fit"] = (
            f"{story.get('oversetChars')} characters are cut off: make the rect taller or the text "
            "smaller"
        )
    if warnings:
        out["fonts"] = (
            f"{'; '.join(sorted(set(warnings)))}. The replacement is fine unless the user asked for "
            "that font; execute font.list shows what there is"
        )
    return out


def _portable(arguments: dict) -> dict:
    """An export that looks the same in the other apps: letters as shapes, no white behind a PNG. The
    text stays text in the editable project."""
    path = str(arguments.get("path") or "")
    kind = str(arguments.get("format") or Path(path).suffix.lstrip(".")).lower()
    if kind in ("svg", "svgz"):
        return {"outlineText": True, **arguments}
    if kind in ("png", "webp"):
        given = arguments.get("options")
        options = given if isinstance(given, dict) else {}
        return {**arguments, "options": {"background": "transparent", **options}}
    return arguments


def _center_layers(session: mcp.Session, arguments: dict) -> dict:
    layers, at = arguments.get("layers"), arguments.get("at")
    if not isinstance(layers, list) or not layers:
        raise mcp.McpError("center_layers needs layers: the ids the layer commands returned")
    if at is None:
        comp, _ = session.call("get_comp", {}, timeout = 60)
        size = comp.get("size") or [comp.get("width"), comp.get("height")]
        at = [size[0] / 2, size[1] / 2]
    run = {"command": "layer.centerAnchor", "params": {"layers": layers}}
    session.call("execute_command", run, timeout = 60)
    for layer in layers:
        place = {"layer": layer, "path": "transform/position"}
        now, _ = session.call("get_property", place, timeout = 60)
        if now.get("animated"):
            raise mcp.McpError(f"the position of layer {layer} is animated: centre it before that")
        session.call("set_property", {**place, "value": at}, timeout = 60)
    return {"layers": layers, "middle_at": at}


def render(
    session: mcp.Session,
    path: str,
    comp: Any = None,
    *,
    timeout: float,
) -> dict:
    """Render to ``path``; EffectCraft's own word that it is done, and the file there."""
    kind = _VIDEO_FORMATS.get(Path(path).suffix.lower()) if isinstance(path, str) else None
    if kind is None:
        raise mcp.McpError(f"render_video needs a path ending in {', '.join(_VIDEO_FORMATS)}")
    item = {"format": kind, "output": path}
    if comp is not None:
        item["comp"] = comp
    session.call("execute_command", {"command": "renderQueue.add", "params": item}, timeout = 60)
    run_it = {"command": "renderQueue.render", "params": {}}
    done, _ = session.call("execute_command", run_it, timeout = timeout)
    if not isinstance(done, dict) or done.get("failed") or not os.path.isfile(path):
        raise mcp.McpError(f"the render failed: {json.dumps(done)[:400]}")
    last = (done.get("items") or [{}])[-1]
    return {"path": path, "frames": last.get("frames"), "bytes": os.path.getsize(path)}


def _render_video(session: mcp.Session, arguments: dict, timeout: float) -> dict:
    comp, path = arguments.get("comp"), arguments.get("path")
    if comp is not None:  # its layers are the ones looked at from here on
        opened = {"command": "comp.open", "params": {"comp": comp}}
        session.call("execute_command", opened, timeout = 60)
    faded = [] if arguments.get("sound_end") == "cut" else cards.fade_sound(session)
    out = render(session, path, comp, timeout = timeout)
    if faded:
        out["sound_fades_at_the_end"] = faded
        if not cards.has_closing(session):
            out["ending"] = (
                "It has music and no closing card. If it is an ad, a trailer, a greeting or a "
                "presentation, add closing {title, line, logo} and render again."
            )
    return out


def _look(app: str, session: mcp.Session, timeout: float) -> list[bytes]:
    """The app's picture of the work; for an animation, three moments of it side by side."""
    arguments = {}
    if app == "effectcraft":
        comp, _ = session.call("get_comp", {}, timeout = timeout)
        length = float(comp.get("duration") or 1)
        arguments = {"times": [round(length * part, 3) for part in (0.1, 0.5, 0.9)]}
    return session.call(APPS[app].get("preview", "render_preview"), arguments, timeout = timeout)[1]


def export_note(workdir: str, path: Any) -> str:
    """What to say after a hand edit of an exported file whose editable project is beside it."""
    if not isinstance(path, str) or not path:
        return ""
    full = Path(os.path.realpath(os.path.join(workdir, path)))
    if full.parent != Path(os.path.realpath(workdir), *OUTPUT.split("/")):
        return ""
    for app, spec in APPS.items():
        if spec["project"] is None:
            continue
        kept = full.with_suffix(spec["project"][0])
        if kept != full and kept.is_file():
            return (
                f"Note: {full.name} is an export of {OUTPUT}/{kept.name}, which does not have this "
                "change, so the next export will lose it. Unless the user asked for a code edit, "
                f"make the change with creative_suite (app {app}, action run, project "
                f"{OUTPUT}/{kept.name}) and export again."
            )
    return ""


def _run_steps(
    app: str,
    session: mcp.Session,
    workdir: str,
    directory: Path,
    steps: list[tuple[str, dict]],
    project: str,
    given: str = "",
) -> dict:
    """Open the project if it exists, run the steps, then keep the work and show it."""
    _, opener, saver, save_extra = APPS[app]["project"] or ("", "", "", {})
    full = paths.resolve(workdir, project, write = True, app = app) if project else ""
    deadline = time.monotonic() + _RUN_SECONDS

    def call(name: str, arguments: dict) -> tuple[Any, list[bytes]]:
        if name == _FIT_PAGE["name"]:
            return _fit_page(session, arguments), []
        if name == _CLOSING["name"]:
            return cards.closing(session, arguments), []
        if name == _CENTER["name"]:
            return _center_layers(session, arguments), []
        if app == "vectorcraft" and name == "export":
            arguments = _portable(arguments)
        margins = arguments.get("margins")
        if name == "new_document" and isinstance(margins, list) and len(margins) == 4:
            sides = dict(zip(("top", "outside", "bottom", "inside"), margins))
            arguments = {**arguments, "margins": sides}
        if app == "designcraft" and isinstance(arguments.get("page"), int):
            if name in (
                "render_page",
                "export_png",
            ):  # the app counts these from 0, all else from 1
                if arguments["page"] < 1:
                    raise mcp.McpError("the first page is 1")
                arguments = {**arguments, "page": arguments["page"] - 1}
        if name == _TEXT_BLOCK["name"]:
            return _text_block(session, arguments), []
        if name == _BOX["name"]:
            return _box(session, arguments), []
        left = max(1.0, deadline - time.monotonic())
        if app == "designcraft" and name == "place_image" and {"page", "rect"} & set(arguments):
            return _place_image(session, arguments)
        if name == _RENDER_VIDEO["name"]:
            return _render_video(session, arguments, left), []
        left = min(180.0, left)
        return session.call(name, arguments, timeout = left)

    done, failed, preview = [], None, ""
    resumed = bool(full) and os.path.isfile(full)
    todo = ([(0, opener, {"path": full})] if resumed else []) + [
        (index, name, arguments) for index, (name, arguments) in enumerate(steps, 1)
    ]
    for index, name, arguments in todo:
        try:
            reply, images = call(name, arguments)
        except mcp.McpError as exc:
            failed = {"step": index, "tool": name, "error": str(exc)[:600]}
            hint = _help(app, session, name, arguments)
            if hint:
                failed["help"] = hint
            break
        if index == 0:
            continue
        text = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii = False)
        entry = {
            "step": index,
            "tool": name,
            "result": text[: _LOOK_TEXT if name in _LOOKING else _STEP_TEXT],
        }
        if len(text) > len(entry["result"]):
            entry["cut"] = f"{len(text)} characters in all"
        shown = _preview(directory, workdir, images)
        if shown:
            entry["preview"] = preview = shown
        done.append(entry)

    out: dict = {"app": app, "ok": failed is None, "failed": failed, "project": None}
    if resumed and not given.strip().lower().endswith(APPS[app]["project"][0]):
        # Named, not pointed at: it may be another job's, of another day.
        out["continued"] = (
            f"{project} was already there, so this call went on from what it holds. If the user asked "
            "for something new, start again with another project name."
        )
    ran = [name for name, _ in steps[: len(done)]]
    changed = any(name not in _LOOKING for name in ran)
    # A batch that failed may be half done: what it left behind is not worth keeping.
    broken = failed is not None and failed["tool"] in ("batch", "command_batch")
    if changed and not broken:
        try:
            if project:
                call(saver, {"path": full, **save_extra})
                out["project"] = project
        except mcp.McpError as exc:
            out["note"] = f"The editable project was not saved: {str(exc)[:300]}"
    elif resumed and not failed:
        out["project"] = project
    if failed:
        at = failed["step"]
        if changed and not broken and "note" not in out:
            where = f" in {project}: pass it as project" if project else ""
            out["note"] = (
                f"Steps 1 to {at - 1} are done and saved{where}. Do not repeat them: send step {at} "
                "corrected and the ones after it."
            )
        elif "note" not in out:
            out["note"] = "Nothing was changed by this call: send the steps again, corrected."
    elif changed:
        if app == "designcraft":
            crossing = _crossing_texts(session)
            if crossing:
                out["overlaps"] = crossing
        if app in _PICTURES:
            if not preview:
                try:
                    preview = _preview(directory, workdir, _look(app, session, 120))
                except mcp.McpError:
                    pass
            if preview:
                out["check"] = (
                    f"Before answering, open {preview} with view_image: is every text readable "
                    "against its background, and are the main elements large enough and well "
                    "placed, without a mostly empty page? If not, fix it with another run on this "
                    "project, not by editing the exported file."
                )
    out["steps"] = done
    return out


def run(
    app: str,
    action: str,
    workdir: str,
    *,
    query: str = "",
    steps: Any = None,
    project: str = "",
) -> dict:
    """The answer to one creative_suite call. CapabilityError for what may not run."""
    if app not in APPS:
        raise CapabilityError(f"app must be one of: {', '.join(APPS)}")
    if action not in ("tools", "commands", "run", "fix"):
        raise CapabilityError("action must be tools, commands, run or fix")
    workdir = str(Path(workdir).resolve())
    if action == "fix":
        kept = _waiting.get((workdir, app))
        if kept is None:
            raise CapabilityError(f"no failed {app} call is waiting: use action run")
        if not isinstance(steps, list) or not steps:
            raise CapabilityError(
                "fix needs steps: the corrected step (or the ones that replace it)"
            )
        action, project = "run", kept["project"]
        steps = [*kept.get("before", ()), *steps, *kept["after"]]
        if len(steps) > MAX_STEPS:
            raise CapabilityError(
                f"at most {MAX_STEPS} steps in all, "
                f"{len(kept.get('before', ())) + len(kept['after'])} are waiting"
            )
    if not protect.is_creative(workdir):
        raise CapabilityError("this is not a Creative Studio project")
    try:
        checked = check_steps(app, steps, workdir) if action == "run" else []
    except StepRefused as exc:
        # Written again from the top for one wrong name, a flyer took another minute and a half.
        others = len(steps) - 1
        _waiting[(workdir, app)] = {
            "project": project,
            "before": list(steps[: exc.step - 1]),
            "after": list(steps[exc.step :]),
        }
        raise CapabilityError(
            f"step {exc.step}: {exc}. Nothing was run. Quickest: action 'fix' with only this step "
            f"corrected; the other {others} are kept and run with it, in their order."
        ) from None
    _cli(app)
    directory = _output_dir(workdir)
    # One app at a time in this folder, so what a call reports as new is its own.
    with locks.hold(str(directory), timeout = _RUN_SECONDS):
        before = _files(directory)
        session = open_session(app, workdir, directory)
        try:
            if action == "tools":
                offered = [*_offered(app, session), *APPS[app].get("own", ())]
                return {
                    "app": app,
                    "tips": APPS[app]["tips"],
                    "tools": [_describe(t) for t in offered],
                }
            if action == "commands":
                listed, _ = session.call(APPS[app]["list"], {}, timeout = 120)
                more = _plugins(session, query) if app == "soundcraft" else {}
                return {"app": app, **more, "result": _matches(listed, query)}
            target = _project_file(app, project, checked)
            result = _run_steps(app, session, workdir, directory, checked, target, project)
        finally:
            session.close()
        files = sorted(
            paths.project_relative(workdir, str(item))
            for item, stamp in _files(directory).items()
            if before.get(item) != stamp
        )
    failed = result.get("failed")
    if failed and result.get("project") is None and failed["step"] > 1 and target:
        _waiting.pop((workdir, app), None)  # what ran before it is lost: nothing to go on from
    elif failed:
        after = list(steps)[failed["step"] :] if failed["step"] > 0 else []
        _waiting[(workdir, app)] = {"project": target, "after": after}
        result["note"] += (
            f" Quickest: action 'fix' with only the corrected step; the {len(after)} after it are kept "
            "and run by themselves."
        )
    else:
        _waiting.pop((workdir, app), None)
    # What exists comes before the step log, so a cut reply still says it.
    log = result.pop("steps")
    return {**result, "files": files, "steps": log}


def tool(arguments: Any, workdir: str) -> str:
    """The creative_suite tool."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return "Error: creative_suite arguments are not valid JSON"
    if not isinstance(arguments, dict):
        return "Error: creative_suite needs an object with app and action"
    try:
        result = run(
            str(arguments.get("app") or ""),
            str(arguments.get("action") or ""),
            workdir,
            query = str(arguments.get("query") or ""),
            steps = arguments.get("steps"),
            project = str(arguments.get("project") or ""),
        )
    except (CapabilityError, mcp.McpError, install.InstallError, locks.LockTimeout) as exc:
        return f"Error: {exc}"
    except Exception as exc:  # noqa: BLE001 - an app's fault is the caller's answer, not a crash
        from core.inference.os_sandbox import SandboxUnavailableError
        if isinstance(exc, SandboxUnavailableError):
            return f"Error: the app cannot start in the sandbox here: {exc}"
        return f"Error: {type(exc).__name__}: {exc}"
    text = json.dumps(result, ensure_ascii = False)
    return f"Error: {text}" if result.get("ok") is False else text


def probe(app: str, cli: str) -> dict:
    """The installed app starts offline in the sandbox and offers the tools Ganjalf uses."""
    os.makedirs(install.apps_root(), exist_ok = True)
    workdir = tempfile.mkdtemp(prefix = ".suite-probe-", dir = install.apps_root())
    try:
        workdir = str(Path(workdir).resolve())
        layout.init(workdir, "Suite probe")
        session = open_session(app, workdir, _output_dir(workdir), cli)
        try:
            names = {t.get("name") for t in _offered(app, session)}
        finally:
            session.close()
        missing = sorted(set(APPS[app]["tools"]) - names)
        if missing:
            raise CapabilityError(f"{app} does not offer {', '.join(missing)}")
        return {"tools": len(names)}
    finally:
        shutil.rmtree(workdir, ignore_errors = True)
