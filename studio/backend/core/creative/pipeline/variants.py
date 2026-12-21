# SPDX-License-Identifier: AGPL-3.0-only
"""Independent draft sequences from an approved storyboard; never a certified delivery."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from core.creative import assets, layout, otio
from core.creative.apps import paths, service
from core.media import project as media

from . import assemble, human_review, state


class VariantError(ValueError):
    pass


def render(workdir: str, sequence: str, format: str) -> dict:
    """Create one immutable-name draft bundle using an approved frame size and existing assets."""
    if not isinstance(sequence, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", sequence):
        raise VariantError(
            "sequence must be 1–40 lowercase letters, digits, hyphens or underscores"
        )
    doc, _, _ = layout.read(workdir)
    board = state.phase(doc, "storyboard")
    if board.get("status") != "done" or (board.get("approved") or {}).get(
        "fingerprint"
    ) != state.fingerprint(doc):
        raise VariantError("approve the current storyboard before creating a variant")
    formats = {f"{w}x{h}": (w, h) for w, h in assemble.frame_sizes(doc)}
    aliases = {"16:9": "1280x720", "9:16": "720x1280", "1:1": "1080x1080"}
    if not isinstance(format, str) or aliases.get(format, format) not in formats:
        raise VariantError(f"format must be approved in the brief: {', '.join(formats)}")
    format = aliases.get(format, format)
    for scene in doc.get("scenes") or []:
        if scene.get("voice_text") and not state.asset_by_id(doc, scene.get("voice_asset") or ""):
            raise VariantError(
                f"scene {scene['id']} needs its voice take before rendering a variant"
            )
    try:
        human_review.verified_voice_consent(workdir)
        app = service.choose_timeline(workdir)
        prefix = f"renders/variants/{sequence}"
        directory = Path(paths.resolve(workdir, prefix, write = True, app = app))
        if paths.project_relative(workdir, str(directory)) != prefix:
            raise VariantError("variant path must not be redirected")
        output = f"{prefix}/draft.mp4"
        raw = assemble.media_project(workdir, doc, size = formats[format], output = output)
        parsed = media.parse(raw)
        if (parsed.width, parsed.height) != formats[format]:
            raise VariantError("the format must have even width and height for H.264")
        timeline = otio.from_media(raw, {}, otio_dir = prefix)
    except (
        human_review.ReviewError,
        service.CapabilityError,
        media.ProjectError,
        assemble.AssemblyError,
        otio.OtioError,
    ) as exc:
        raise VariantError(str(exc)) from exc

    directory.parent.mkdir(parents = True, exist_ok = True)
    try:
        directory.mkdir()
    except FileExistsError as exc:
        raise VariantError("that sequence already exists; choose a different name") from exc
    manifest = {
        "sequence": sequence,
        "size": format,
        "app": app,
        "production": human_review.production_digest(doc),
        "status": "building",
        "qc": "not_reviewed",
        "timeline": f"{prefix}/timeline.otio",
        "media": f"{prefix}/timeline.media.json",
        "project": f"{prefix}/edit.{'fcproj' if app == 'filmcraft' else 'json'}",
    }

    def save() -> None:
        # The directory name is reserved exclusively above. Replace metadata atomically.
        temporary = directory / "manifest.tmp"
        temporary.write_text(
            json.dumps(manifest, ensure_ascii = False, indent = 2) + "\n", encoding = "utf-8"
        )
        os.replace(temporary, directory / "manifest.json")

    try:
        save()
        (directory / "timeline.media.json").write_text(
            json.dumps(raw, ensure_ascii = False, indent = 2) + "\n", encoding = "utf-8"
        )
        otio.write(str(directory / "timeline.otio"), timeline)
        for capability, params in (
            (
                "timeline.import_otio",
                {"otio": manifest["timeline"], "project": manifest["project"], "replace": False},
            ),
            ("media.export", {"project": manifest["project"], "out": output}),
        ):
            result = service.run(capability, params, workdir, app = app)
            if not result.ok:
                raise VariantError(f"{capability}: {result.error}")
        current, _, _ = layout.read(workdir)
        if human_review.production_digest(current) != manifest["production"]:
            raise VariantError("the project changed during rendering; this sequence is not ready")
        # Consent may have changed during export. Never label that draft ready.
        human_review.verified_voice_consent(workdir)
        rendered = directory / "draft.mp4"
        if not rendered.is_file() or not rendered.stat().st_size:
            raise VariantError("the engine did not produce a movie")
        manifest.update(status = "draft", film = output, sha256 = assets.sha256_of(str(rendered)))
        save()
        return manifest
    except Exception as exc:
        manifest.update(status = "failed", error = str(exc))
        save()
        raise VariantError(str(exc)) from exc
