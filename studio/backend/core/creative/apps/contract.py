# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the capability contract every creative app adapter follows.

A caller asks for a capability by name with plain parameters, and gets the same result whatever app
served it. Adding an app means writing an adapter for the capabilities it can serve; the caller does
not change. Version 1 is what a short promo needs; later versions add capabilities, never change these.
Version 2 (M6) adds ``timeline.inspect``, which the quality checks read. Version 3 adds
independent specialization operations; no change to the timeline contract.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from core.media.project import TITLE_STYLES

VERSION = 3

# capability -> (what it does, kind). The kind drives permissions: "write" stays in the project,
# "export" makes a deliverable (asked for in Ask mode, as every tool is).
CAPABILITIES: dict[str, tuple[str, str]] = {
    "timeline.import_otio": (
        "Load an OTIO timeline of the project into the app's own project file",
        "write",
    ),
    "timeline.export_otio": ("Write the app project's timeline as OTIO in the project", "write"),
    "timeline.edit": ("Change the app project: titles over clips", "write"),
    "frame.render": ("Render one frame of the app project to a PNG in the project", "write"),
    "media.export": ("Export the app project as a film in the project", "export"),
    "timeline.inspect": (
        "Read the app project's timeline: its length and frame, the clips, and each title with the "
        "rectangle it is drawn in",
        "read",
    ),
    "audio.mix": (
        "Mix project audio tracks into a new WAV and editable session; register_asset for imported originals and generated music",
        "write",
    ),
    "photo.sharpen": (
        "Sharpen a project image non-destructively; save a project and PNG copy; optional register_asset",
        "write",
    ),
    "graphics.title_card": (
        "Create a transparent title PNG and editable composition; optional register_asset",
        "write",
    ),
    # Only an app with a window on the desktop (FilmCraft through the desktop bridge).
    "app.screenshot": ("A screenshot of the app's window, as a PNG in the project", "write"),
    "app.state": ("What the app's window has open, and whether it has unsaved changes", "read"),
}
DESKTOP_ONLY = ("app.screenshot", "app.state")
EDIT_OPS = ("title",)
EXPORT_FORMATS = {"h264": ".mp4"}


class CapabilityError(ValueError):
    """A capability call that cannot run, in words for the caller."""


@dataclass
class Result:
    ok: bool
    capability: str
    app: str
    outputs: list[str] = field(default_factory = list)
    warnings: list[str] = field(default_factory = list)
    details: dict = field(default_factory = dict)
    error: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "capability": self.capability,
            "app": self.app,
            "outputs": self.outputs,
            "warnings": self.warnings,
            "details": self.details,
            "error": self.error,
            "contract": VERSION,
        }

    def text(self) -> str:
        """The tool result an agent reads."""
        if not self.ok:
            return f"Error: {self.capability} with {self.app} did not run: {self.error}"
        head = f"{self.capability} done with {self.app}."
        made = f" Wrote: {', '.join(self.outputs)}." if self.outputs else ""
        notes = (" Note: " + " ".join(self.warnings)) if self.warnings else ""
        # The timeline is read-only structured evidence, not merely a success
        # acknowledgement. QC consumes it internally; agents need the same data.
        if self.capability == "timeline.inspect" and isinstance(self.details.get("timeline"), dict):
            return (
                head
                + made
                + notes
                + "\nTimeline: "
                + json.dumps(self.details["timeline"], ensure_ascii = False)
            )
        if (
            self.capability in ("audio.mix", "photo.sharpen", "graphics.title_card")
            and self.details
        ):
            return (
                head + made + notes + "\nEvidence: " + json.dumps(self.details, ensure_ascii = False)
            )
        return head + made + notes


def _text(
    params: dict,
    key: str,
    default: Optional[str] = None,
) -> Optional[str]:
    value = params.get(key, default)
    if value is not None and not isinstance(value, str):
        raise CapabilityError(f"{key} must be text")
    return value


def check(capability: str, params: Any) -> dict:
    """The parameters, checked and with their defaults. CapabilityError says what is wrong."""
    if capability not in CAPABILITIES:
        raise CapabilityError(
            f"unknown capability {capability!r}; known: {', '.join(CAPABILITIES)}"
        )
    if not isinstance(params, dict):
        raise CapabilityError("params must be an object")
    if capability in ("audio.mix", "photo.sharpen", "graphics.title_card"):
        from . import specialty
        return specialty.check(capability, params)
    out: dict = {"project": _text(params, "project")}
    allowed = {"project"}
    if capability == "timeline.import_otio":
        allowed |= {"otio", "replace"}
        out["otio"] = _text(params, "otio", "timeline/main.otio")
        out["replace"] = bool(params.get("replace", False))
    elif capability == "timeline.export_otio":
        allowed |= {"otio", "replace"}
        out["otio"] = _text(params, "otio")
        if not out["otio"]:
            raise CapabilityError("otio is the .otio file to write, inside the project")
        out["replace"] = bool(params.get("replace", False))
    elif capability == "timeline.edit":
        allowed |= {"ops"}
        ops = params.get("ops")
        if not isinstance(ops, list) or not ops or len(ops) > 100:
            raise CapabilityError("ops must be a list of 1 to 100 operations")
        checked = []
        for index, op in enumerate(ops):
            if not isinstance(op, dict) or op.get("op") not in EDIT_OPS:
                raise CapabilityError(f"ops[{index}].op must be one of {', '.join(EDIT_OPS)}")
            unknown = set(op) - {"op", "clip", "text", "title_style"}
            if unknown:
                raise CapabilityError(
                    f"ops[{index}] unknown parameters: {', '.join(sorted(unknown))}"
                )
            clip = op.get("clip")
            if not isinstance(clip, int) or isinstance(clip, bool) or clip < 0:
                raise CapabilityError(
                    f"ops[{index}].clip must be the clip's index on the picture track"
                )
            text = op.get("text")
            if not isinstance(text, str) or not text.strip() or len(text) > 300:
                raise CapabilityError(f"ops[{index}].text must be 1 to 300 characters")
            item = {"op": "title", "clip": clip, "text": text.strip()}
            if "title_style" in op:
                if op["title_style"] not in TITLE_STYLES:
                    raise CapabilityError(f"ops[{index}].title_style must be outline or contrast")
                item["title_style"] = op["title_style"]
            checked.append(item)
        out["ops"] = checked
    elif capability == "frame.render":
        allowed |= {"seconds", "out"}
        seconds = params.get("seconds", 0)
        if (
            not isinstance(seconds, (int, float))
            or isinstance(seconds, bool)
            or not 0 <= seconds <= 4 * 3600
        ):
            raise CapabilityError("seconds must be a time in the film, from 0")
        out["seconds"] = float(seconds)
        out["out"] = _text(params, "out", "qc/frame.png")
        if not out["out"].lower().endswith(".png"):
            raise CapabilityError("out must be a .png file")
    elif capability == "media.export":
        allowed |= {"out", "format", "hardware_encoding"}
        out["hardware_encoding"] = bool(params.get("hardware_encoding", False))
        fmt = _text(params, "format", "h264")
        if fmt not in EXPORT_FORMATS:
            raise CapabilityError(f"format must be one of {', '.join(EXPORT_FORMATS)}")
        out["format"] = fmt
        out["out"] = _text(params, "out", "renders/main" + EXPORT_FORMATS[fmt])
        if not out["out"].lower().endswith(EXPORT_FORMATS[fmt]):
            raise CapabilityError(f"out must end with {EXPORT_FORMATS[fmt]}")
    elif capability == "timeline.inspect":
        pass
    elif capability == "app.screenshot":
        allowed |= {"out"}
        out["out"] = _text(params, "out", "qc/desktop.png")
        if not out["out"].lower().endswith(".png"):
            raise CapabilityError("out must be a .png file")
    unknown = sorted(set(params) - allowed - {"app"})
    if unknown:
        raise CapabilityError(f"unknown parameters: {', '.join(unknown)}")
    return out
