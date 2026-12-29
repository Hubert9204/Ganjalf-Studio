# SPDX-License-Identifier: AGPL-3.0-only
"""Narrow, headless capabilities of the non-timeline Craft apps.

No arbitrary command ids or output paths are accepted. Each operation has its own new
directory, project and exported media. The upstream MCP server is confined by BOTH the
OS sandbox and its own read/write roots. A capability is ready only after a sandboxed
synthetic smoke run and validation of the actual output.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import struct
import tempfile
import wave
import zlib
from pathlib import Path
from typing import Any

from .. import assets, layout, schema
from . import install, launch, locks, mcp, paths
from .contract import CapabilityError, Result

APP_CAPABILITIES = {
    "soundcraft": "audio.mix",
    "photocraft": "photo.sharpen",
    "effectcraft": "graphics.title_card",
}
CAPABILITY_APPS = {cap: app for app, cap in APP_CAPABILITIES.items()}
NEEDS = {
    "soundcraft": {"new_session", "execute", "import_audio", "bounce_mix", "save_session"},
    "photocraft": {"doc_open", "command_run", "doc_save", "doc_export"},
    "effectcraft": {"execute_command", "save_project", "render_frame"},
}
_AUDIO = (".wav", ".aiff", ".aif", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".caf")
_IMAGE = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp", ".ppm", ".pcraft", ".psd")


def _number(value: Any, label: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise CapabilityError(f"{label} must be a number from {low:g} to {high:g}")
    return float(value)


def _file(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 1024:
        raise CapabilityError(f"{label} must be a project media path")
    return value


def check(capability: str, params: dict) -> dict:
    name = params.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", name):
        raise CapabilityError("name must be 1–40 lowercase letters, digits, hyphens or underscores")
    register_asset = params.get("register_asset", False)
    if type(register_asset) is not bool:
        raise CapabilityError("register_asset must be a boolean")
    out = {"name": name, "register_asset": register_asset}
    if capability == "audio.mix":
        seconds = _number(params.get("seconds"), "seconds", 0.1, 600)
        tracks = params.get("tracks")
        if not isinstance(tracks, list) or not 1 <= len(tracks) <= 8:
            raise CapabilityError("tracks must contain 1–8 audio inputs")
        result = []
        for track in tracks:
            if not isinstance(track, dict) or set(track) - {"file", "gain_db", "at"}:
                raise CapabilityError("each track needs file, optional gain_db and at")
            at = _number(track.get("at", 0), "at", 0, seconds)
            if at >= seconds:
                raise CapabilityError("track starts after the end of the mix")
            result.append(
                {
                    "file": _file(track.get("file"), "track.file"),
                    "gain_db": _number(track.get("gain_db", 0), "gain_db", -60, 6),
                    "at": at,
                }
            )
        out.update(seconds = seconds, tracks = result)
    elif capability == "photo.sharpen":
        out.update(
            file = _file(params.get("file"), "file"),
            amount = _number(params.get("amount", 80), "amount", 1, 100),
        )
    elif capability == "graphics.title_card":
        text = params.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 160:
            raise CapabilityError("text must contain 1–160 characters")
        for key in ("width", "height"):
            value = params.get(key, 720 if key == "width" else 480)
            if not isinstance(value, int) or isinstance(value, bool) or not 64 <= value <= 1920:
                raise CapabilityError(f"{key} must be an integer from 64 to 1920")
            out[key] = value
        out.update(
            text = text.strip(), font_size = _number(params.get("font_size", 48), "font_size", 10, 160)
        )
    else:
        raise CapabilityError(f"unknown specialty capability {capability}")
    extra = set(params) - set(out) - {"app"}
    if extra:
        raise CapabilityError(f"unknown parameters: {', '.join(sorted(extra))}")
    return out


def _source(workdir: str, given: str, app: str, suffixes: tuple[str, ...]) -> str:
    root = Path(workdir).resolve()
    full = Path(
        paths.resolve(workdir, given, write = False, app = app, suffixes = suffixes, must_exist = True)
    )
    raw = root / given
    # Specialty adapters only use project media, not ambient folders or linked inputs.
    try:
        rel = full.relative_to(root)
    except ValueError:
        raise CapabilityError("specialty inputs must be project media") from None
    if tuple(rel.parts[:2]) not in (("assets", "source"), ("assets", "generated")):
        raise CapabilityError("specialty inputs must be in assets/source or assets/generated")
    if raw.absolute() != full or not full.is_file() or full.stat().st_nlink != 1:
        raise CapabilityError("specialty input is linked or not a regular file")
    return str(full)


def _output_dir(workdir: str, app: str, name: str) -> Path:
    root = Path(workdir).resolve()
    directory = root / "assets" / "generated" / (app + "-" + name)
    checked = Path(paths.resolve(str(root), str(directory), write = True, app = app))
    if checked != directory or directory.parent.resolve() != directory.parent:
        raise CapabilityError("generated output path is linked")
    try:
        directory.mkdir()
    except FileExistsError:
        raise CapabilityError("that output name already exists; choose a different name") from None
    return directory


def _png_size(file: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(file) as image:
        if image.format != "PNG":
            raise CapabilityError("the app did not create a PNG")
        size = image.size
        image.verify()
        return size


def _verify_output(file: Path) -> None:
    if (
        file.resolve() != file
        or not file.is_file()
        or file.stat().st_nlink != 1
        or not file.stat().st_size
    ):
        raise CapabilityError(f"app did not produce regular output {file.name}")


def _may_be_mixed(workdir: str, asset: dict, rel: str) -> bool:
    from ..pipeline import approvals

    if asset.get("kind") != "audio":
        return False
    if asset.get("origin") == "source":
        return rel.startswith("assets/source/")
    # What the project file says of a sound proves nothing: a voice could be written down as music.
    return approvals.is_own_music(workdir, assets.sha256_of(os.path.join(workdir, rel)))


def _registered_inputs(workdir: str, app: str, sources: list[str]) -> list[dict]:
    """Bind the inputs to existing project assets before running an opt-in registration.

    Audio registration deliberately accepts only imported originals and the music made here,
    known to the server by its bytes. Other generated audio may contain a saved voice and needs
    consent-aware lineage before it may be reused as a new mix asset. Rendering a standalone,
    unregistered mix is unchanged.
    """
    doc, _, _ = layout.read(workdir)
    records = []
    for source in sources:
        rel = paths.project_relative(workdir, source)
        matches = [a for a in doc["assets"] if a.get("path") == rel]
        if len(matches) != 1:
            raise CapabilityError(f"register_asset needs a uniquely registered input: {rel}")
        asset = matches[0]
        if app == "soundcraft" and not _may_be_mixed(workdir, asset, rel):
            raise CapabilityError(
                "register_asset for audio.mix currently needs imported audio originals or music made "
                "here with creative_generate (what was made before 29 December 2026 is not known: generate it "
                "again, or mix without register_asset); generated voice mixes need consent-aware lineage"
            )
        if app == "photocraft" and asset.get("kind") != "image":
            raise CapabilityError(f"registered input is not an image: {rel}")
        _verify_output(Path(source))
        digest = assets.sha256_of(source)
        if digest != asset.get("sha256"):
            raise CapabilityError(f"registered input changed: {rel}")
        records.append({"id": asset["id"], "path": rel, "sha256": digest})
    return records


def _register_result(workdir: str, result: Result, params: dict, inputs: list[dict]) -> dict:
    """Append one verified asset; never attach it to a scene or replace a delivery."""
    from ..pipeline import state

    root = Path(workdir)
    project, output = (root / rel for rel in result.outputs)
    for artifact in (project, output):
        _verify_output(artifact)
    st = output.stat()
    digest = assets.sha256_of(str(output))
    project_digest = assets.sha256_of(str(project))
    clean_params = {k: v for k, v in params.items() if k != "register_asset"}
    if result.app == "soundcraft":
        clean_params["tracks"] = [
            {**track, "file": item["path"]} for track, item in zip(params["tracks"], inputs)
        ]
    elif result.app == "photocraft":
        clean_params["file"] = inputs[0]["path"]

    def append(doc):
        for item in inputs:
            current = state.asset_by_id(doc, item["id"])
            source = root / item["path"]
            _verify_output(source)
            if (
                not current
                or current.get("path") != item["path"]
                or current.get("sha256") != item["sha256"]
                or assets.sha256_of(str(source)) != item["sha256"]
                or (
                    result.app == "soundcraft" and not _may_be_mixed(workdir, current, item["path"])
                )
            ):
                raise CapabilityError(f"input changed during operation: {item['path']}")
        if any(a.get("path") == result.outputs[1] for a in doc["assets"]):
            raise CapabilityError("this output is already registered")
        _verify_output(output)
        _verify_output(project)
        if (
            assets.sha256_of(str(output)) != digest
            or assets.sha256_of(str(project)) != project_digest
        ):
            raise CapabilityError("the app result changed before registration")
        entry = {
            "id": assets._asset_id(doc, result.app + "-" + params["name"]),  # noqa: SLF001
            "path": result.outputs[1],
            "origin": "generated",
            "kind": "audio" if result.app == "soundcraft" else "image",
            "sha256": digest,
            "bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "added": schema.now(),
            "by": "creative_app",
            "processing": {
                "app": result.app,
                "version": install.PINNED[result.app]["version"],
                "capability": result.capability,
                "params": clean_params,
                "inputs": inputs,
                "editable": result.outputs[0],
                "editable_sha256": project_digest,
                "evidence": result.details,
            },
        }
        doc["assets"].append(entry)
        return entry

    # Serialize registrations from multiple specialists; state.update also checks
    # for edits since the manifest was read, and retries rather than overwriting.
    with locks.hold(layout.path_of(workdir)):
        return state.update(workdir, append)


def _session(cli: str, workdir: str, app: str, directory: Path) -> mcp.Session:
    args = [cli, "mcp"]
    if app != "soundcraft":
        args += ["--headless"]
    args += ["--automation-read-root", workdir, "--automation-write-root", str(directory)]
    launched = launch.start(
        args, workdir, app = app, read_only = (install.folder(app),), gpu = False, timeout = 120
    )
    try:
        return mcp.Session(launched, timeout = 30)
    except BaseException:
        launched.close()
        raise


def execute(app: str, cli: str, workdir: str, params: dict) -> Result:
    capability = APP_CAPABILITIES[app]
    workdir = str(Path(workdir).resolve())
    sources = []
    if app == "soundcraft":
        sources = [_source(workdir, track["file"], app, _AUDIO) for track in params["tracks"]]
    elif app == "photocraft":
        sources = [_source(workdir, params["file"], app, _IMAGE)]
    inputs = _registered_inputs(workdir, app, sources) if params.get("register_asset") else []
    directory = _output_dir(workdir, app, params["name"])
    session = _session(cli, workdir, app, directory)
    try:
        missing = NEEDS[app] - set(session.tools())
        if missing:
            raise CapabilityError(f"{app} does not expose {', '.join(sorted(missing))}")

        def call(tool: str, arguments: dict):
            return session.call(tool, arguments, timeout = 120)[0]

        details = {}
        if app == "soundcraft":
            project, output = directory / "mix.scraft", directory / "mix.wav"
            call("new_session", {"name": "Ganjalf mix"})
            for i, (track, source) in enumerate(zip(params["tracks"], sources)):
                name = f"Track {i + 1}"
                call("execute", {"command": "track.new", "params": {"count": 1, "name": name}})
                call(
                    "import_audio", {"path": source, "track": name, "at": {"seconds": track["at"]}}
                )
                call(
                    "execute",
                    {"command": "mix.volume", "params": {"track": name, "db": track["gain_db"]}},
                )
            reply = call(
                "bounce_mix",
                {
                    "path": str(output),
                    "start": {"seconds": 0},
                    "end": {"seconds": params["seconds"]},
                    "bit_depth": "16",
                    "normalize": False,
                },
            )
            call("save_session", {"path": str(project)})
            _verify_output(output)
            with wave.open(str(output), "rb") as audio:
                actual = audio.getnframes() / audio.getframerate()
                if abs(actual - params["seconds"]) > 0.05:
                    raise CapabilityError("audio mix duration differs from the request")
                details.update(seconds = actual, channels = audio.getnchannels())
            if isinstance(reply, dict):
                details.update(
                    {
                        k: v
                        for k, v in reply.items()
                        if k in ("peak_db", "lufs", "true_peak_db")
                        and isinstance(v, (int, float))
                        and math.isfinite(v)
                    }
                )
        elif app == "photocraft":
            project, output = directory / "image.pcraft", directory / "image.png"
            call("doc_open", {"path": sources[0]})
            call(
                "command_run",
                {"id": "filter.sharpen.smartSharpen", "params": {"amount": params["amount"]}},
            )
            call("doc_save", {"path": str(project)})
            call("doc_export", {"path": str(output), "format": "png"})
            _verify_output(output)
            details["size"] = _png_size(output)
        else:
            project, output = directory / "title.ecproj", directory / "title.png"
            call(
                "execute_command",
                {
                    "command": "comp.new",
                    "params": {
                        "name": "Title",
                        "width": params["width"],
                        "height": params["height"],
                        "frameRate": 30,
                        "duration": 1,
                    },
                },
            )
            call(
                "execute_command",
                {
                    "command": "layer.newText",
                    "params": {
                        "text": params["text"],
                        "size": params["font_size"],
                        "fill": "#ffffff",
                        "box": [
                            params["width"] * 0.1,
                            params["height"] * 0.25,
                            params["width"] * 0.8,
                            params["height"] * 0.5,
                        ],
                    },
                },
            )
            call("save_project", {"path": str(project)})
            call(
                "render_frame",
                {
                    "comp": "Title",
                    "time": 0,
                    "max_side": max(params["width"], params["height"]),
                    "path": str(output),
                    "inline": False,
                    "transparent": True,
                },
            )
            _verify_output(output)
            details["size"] = _png_size(output)
            if details["size"] != (params["width"], params["height"]):
                raise CapabilityError("title image size differs from the request")
        _verify_output(project)
        result = Result(
            True,
            capability,
            app,
            outputs = [paths.project_relative(workdir, str(p)) for p in (project, output)],
            details = details,
        )
    finally:
        session.close()
    if params.get("register_asset"):
        entry = _register_result(workdir, result, params, inputs)
        if app == "soundcraft":  # of originals and of music made here: nobody's voice either
            from ..pipeline import approvals
            approvals.record_music(workdir, entry["sha256"])
        result.details = {
            **result.details,
            "asset_id": entry["id"],
            "asset_sha256": entry["sha256"],
        }
        result.warnings.append(
            "Asset registered, not assigned to a scene. Existing QC evidence and variant drafts may be stale."
        )
    return result


def _fixture_png(file: Path) -> None:
    """A tiny nonuniform RGB image, without extra dependencies."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    rows = b"".join(
        b"\0" + bytes(v for i in range(32) for v in (i * 8, j * 8, 120 + (i % 3) * 14))
        for j in range(32)
    )
    file.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _reported_version(banner: str) -> str:
    """Extract the first full version, not the last word of a build banner.

    Some pinned CLIs append their platform, architecture, commit or build date.
    Preserve prerelease/build suffixes so an unpinned version is not accepted
    just because it starts with the expected release number.
    """
    match = re.search(
        r"(?<![\w.])v?(\d+\.\d+\.\d+(?:-[\w.-]+)?(?:\+[\w.-]+)?)(?![\w.])",
        banner,
    )
    return match.group(1) if match else ""


def probe(app: str, cli: str) -> dict:
    """Probe the actual version, and execute exactly the supported capability on synthetic inputs."""
    os.makedirs(install.apps_root(), exist_ok = True)
    workdir = tempfile.mkdtemp(prefix = ".specialty-probe-", dir = install.apps_root())
    try:
        code, out, err = launch.run(
            [cli, "--version"],
            workdir,
            app = app,
            read_only = (install.folder(app),),
            timeout = 30,
        )
        version = _reported_version(out)
        if code != 0 or version != install.PINNED[app]["version"]:
            raise CapabilityError(
                f"expected version {install.PINNED[app]['version']}, exit {code}, "
                f"got {version or (err or out).strip()[-200:]}"
            )
        layout.init(workdir, "Synthetic specialty probe")
        root = Path(workdir)
        if app == "soundcraft":
            file = root / "assets/source/tone.wav"
            with wave.open(str(file), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                w.writeframes(
                    struct.pack("<1600h", *(int(8000 * math.sin(i * 0.1)) for i in range(1600)))
                )
            args = {
                "name": "probe",
                "seconds": 0.1,
                "tracks": [{"file": "assets/source/tone.wav", "gain_db": -6}],
            }
        elif app == "photocraft":
            _fixture_png(root / "assets/source/probe.png")
            args = {"name": "probe", "file": "assets/source/probe.png", "amount": 30}
        else:
            args = {"name": "probe", "text": "QA", "width": 320, "height": 160, "font_size": 30}
        result = execute(app, cli, workdir, check(APP_CAPABILITIES[app], args))
        media = root / result.outputs[-1]
        if app == "soundcraft":
            with wave.open(str(media), "rb") as audio:
                if not any(audio.readframes(audio.getnframes())):
                    raise CapabilityError("synthetic mix is silent")
        else:
            from PIL import Image, ImageChops
            with Image.open(media) as image:
                if app == "photocraft":
                    with Image.open(root / "assets/source/probe.png") as original:
                        if (
                            image.size != original.size
                            or ImageChops.difference(
                                image.convert("RGB"), original.convert("RGB")
                            ).getbbox()
                            is None
                        ):
                            raise CapabilityError("synthetic photo was not sharpened")
                else:
                    alpha = image.convert("RGBA").getchannel("A").getextrema()
                    if alpha[0] != 0 or alpha[1] == 0:
                        raise CapabilityError("synthetic title lacks text or transparency")
        return {"version": version, "evidence": result.details}
    finally:
        shutil.rmtree(workdir, ignore_errors = True)
