# SPDX-License-Identifier: AGPL-3.0-only
"""Independent sequences of the film in another shape, from an approved storyboard. Each one is
measured and looked at by itself (its report is in its own folder): what was found of the main film says
nothing of a picture cut to another shape. Only a certified one is delivered."""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
from pathlib import Path

from core.creative import assets, layout, otio
from core.creative.apps import paths, service
from core.creative.apps.ffmpeg import Ffmpeg
from core.media import project as media

from . import approvals, assemble, human_review, qc, state


class VariantError(ValueError):
    pass


_SEQUENCE = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MANIFEST_LIMIT = 64 * 1024
_ALIASES = {"16:9": "1280x720", "9:16": "720x1280", "1:1": "1080x1080"}
WHOLE_SUBJECT = (
    "The film was cut to another shape: in every scene the main subject is inside the frame, and its face "
    "or the thing the scene is about is not cut away at an edge. What is wider than the frame by nature (a "
    "tray, a shop window, a crowd, a view) may go beyond it, as long as a good part of it is seen whole"
)


# What a shape may need of its own. The words and the pictures are the approved ones, in every shape.
ONLY_HERE = ("card", "look", "motion", "title_style")


def adjusted(doc: dict, scenes: list | None) -> tuple[dict, dict]:
    """``doc`` with what this shape alone has different, and that by scene. The project keeps its own: a darker card
    for the vertical film changed the main one too, which had to be made again (seen live, for an hour)."""
    from . import specialists

    doc, only = copy.deepcopy(doc), {}
    for given in scenes or []:
        given = dict(given) if isinstance(given, dict) else {}
        name = str(given.pop("id", None) or given.pop("scene", None) or "")
        scene = state.scene_by_id(doc, name)
        if scene is None:
            raise VariantError(f"scenes: there is no scene {name!r}")
        # A card over a picture shows the picture, whatever its background: a card of a plain colour
        # is that card without it. No picture is ever put in the place of another.
        plain = "asset" in given and not given["asset"] and bool(scene.get("card"))
        if plain:
            del given["asset"]
        unknown = sorted(set(given) - set(ONLY_HERE))
        if unknown or not (given or plain):
            raise VariantError(
                f"scenes: of {name} a variant can change only {', '.join(ONLY_HERE)}"
                + (f", not {', '.join(unknown)}" if unknown else "")
                + (
                    '. "asset": "" is allowed, and shows its card on the plain background colour'
                    if scene.get("card")
                    else ""
                )
            )
        words = given["card"] if isinstance(given.get("card"), dict) else {}
        if any(words.get(key, old) != old for key, old in _words_of(scene).items()):
            raise VariantError(f"scenes: the words of {name} are the ones the user approved")
        try:
            clean = {key: specialists.appearance(scene, key, value) for key, value in given.items()}
        except specialists.SceneError as exc:
            raise VariantError(f"scenes: {name}: {exc}") from exc
        if plain:
            clean.update(asset = None, prompt = None)
        scene.update(clean)
        only[name] = {**only.get(name, {}), **clean}
    return doc, only


def _words_of(scene: dict) -> dict:
    return {key: (scene.get("card") or {}).get(key) for key in ("title", "line", "logo")}


def _valid_sequence(sequence: str) -> bool:
    return isinstance(sequence, str) and _SEQUENCE.fullmatch(sequence) is not None


def _directory(workdir: str, sequence: str) -> Path:
    if not _valid_sequence(sequence):
        raise VariantError("invalid sequence name")
    return Path(workdir).resolve() / "renders" / "variants" / sequence


def _regular(path: Path) -> bool:
    """Do not serve symlinks, linked parents or outside hard links as project media."""
    try:
        return path.resolve(strict = True) == path and path.is_file() and path.stat().st_nlink == 1
    except (OSError, RuntimeError):
        return False


def _manifest(directory: Path) -> dict:
    file = directory / "manifest.json"
    if not _regular(file):
        raise VariantError("sequence manifest is missing or linked")
    try:
        with file.open("rb") as handle:
            raw = handle.read(_MANIFEST_LIMIT + 1)
        if len(raw) > _MANIFEST_LIMIT:
            raise VariantError("sequence manifest is too large")
        manifest = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise VariantError("sequence manifest is invalid") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("sequence") != directory.name
        or manifest.get("app") not in service.DEFAULT_ORDER
        or manifest.get("status") not in ("building", "draft", "failed")
        or manifest.get("framing", "contain") not in media.FRAMINGS
        or not isinstance(manifest.get("size"), str)
        or not re.fullmatch(r"[0-9]{2,4}x[0-9]{2,4}", manifest["size"])
        or not isinstance(manifest.get("production"), str)
        or not _SHA256.fullmatch(manifest["production"])
    ):
        raise VariantError("sequence manifest is invalid")
    return manifest


def _declared_movie(directory: Path, manifest: dict) -> Path:
    film = directory / "draft.mp4"
    if (
        manifest["status"] != "draft"
        or manifest.get("film") != f"renders/variants/{directory.name}/draft.mp4"
        or not isinstance(manifest.get("sha256"), str)
        or not _SHA256.fullmatch(manifest["sha256"])
        or not _regular(film)
    ):
        raise VariantError("sequence movie is not available")
    return film


# Draft folders being rendered by this process.
_rendering: set[str] = set()


def catalog(workdir: str, doc: dict) -> list[dict]:
    """Metadata for the owner UI; never trust a manifest-provided path to a movie."""
    root = Path(workdir).resolve() / "renders" / "variants"
    try:
        if root.resolve(strict = True) != root or not root.is_dir():
            return []
        directories = sorted(root.iterdir(), key = lambda path: path.name)
    except (OSError, RuntimeError):
        return []
    production = human_review.production_digest(doc)
    entries = []
    for directory in directories:
        if not _valid_sequence(directory.name):
            continue
        try:
            manifest = _manifest(directory)
        except VariantError:
            continue
        item = {key: manifest[key] for key in ("sequence", "size", "app", "status")}
        # A render cut short by a restart leaves "building" behind: say so, not that it still runs.
        interrupted = item["status"] == "building" and str(directory) not in _rendering
        if interrupted:
            item.update(
                status = "failed",
                error = "interrupted before it finished; render it again with a new sequence name",
            )
        # The manifest is a file agents can edit: "passed" is what the server itself recorded.
        item.update(
            framing = manifest.get("framing", "contain"),
            qc = quality_of(workdir, manifest, production),
            stale = production != manifest["production"],
            preview = False,
        )
        if manifest["status"] == "failed" and isinstance(manifest.get("error"), str):
            item["error"] = manifest["error"][:1000]
        try:
            film = _declared_movie(directory, manifest)
            item.update(
                preview = True,
                bytes = film.stat().st_size,
                sha256 = manifest["sha256"],
                film = f"renders/variants/{directory.name}/draft.mp4",
            )
        except (VariantError, OSError):
            pass
        entries.append(item)
    return entries


def name_for(
    workdir: str,
    sequence: str | None,
    format: str,
    framing: str,
    only: dict | None = None,
) -> str:
    """The sequence asked for; without one, the shape's own name, and the next number when that draft
    is finished or was made from something else."""
    if sequence:
        return sequence
    size = re.fullmatch(r"(\d+)x(\d+)", str(_ALIASES.get(format, format)))
    width, height = (int(size[1]), int(size[2])) if size else (16, 9)
    base = "vertical" if height > width else "square" if height == width else "wide"
    number, name = 1, base
    while _directory(workdir, name).exists():
        found = finished(workdir, name, format, framing, only)
        if found is not None and found.get("qc") in ("not_reviewed", "incomplete"):
            break  # only its review is missing
        number += 1
        name = f"{base}-{number}"
    return name


def size_of(format: str) -> tuple[int, int] | None:
    """The frame a format names; None when it names none. It need not be one of the brief's: the user
    approved the pictures, the words and the music, which a variant does not change. Asked for a vertical
    copy of a finished film, the director had to write the brief again, and the user to approve again."""
    wanted = _ALIASES.get(format, format) if isinstance(format, str) else ""
    sizes = assemble.frame_sizes({"brief": {"formats": [wanted]}})
    return next((s for s in sizes if f"{s[0]}x{s[1]}" == wanted.replace(" ", "")), None)


def deliver(workdir: str, sequence: str, name: str) -> str:
    """Copy the certified bytes into deliver/variants/, and only those."""
    doc, _, _ = layout.read(workdir)
    source = preview_file(workdir, sequence)
    manifest = _manifest(source.parent)
    if quality_of(workdir, manifest, human_review.production_digest(doc)) != "passed":
        raise VariantError("this variant has no valid quality control: it is not delivered")
    human_review.verified_voice_consent(workdir)
    folder = Path(paths.resolve(workdir, "deliver/variants", write = True, app = "ffmpeg"))
    if paths.project_relative(workdir, str(folder)) != "deliver/variants":
        raise VariantError("deliver/variants must not be redirected")
    folder.mkdir(parents = True, exist_ok = True)
    number = 1
    while (folder / f"{name}-{manifest['size']}-v{number}.mp4").exists():
        number += 1
    target = folder / f"{name}-{manifest['size']}-v{number}.mp4"
    partial = target.with_suffix(".part")
    try:
        shutil.copyfile(source, partial)
        if assets.sha256_of(str(partial)) != manifest["sha256"]:
            raise VariantError("the delivered copy differs from the checked one")
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok = True)
    out = f"deliver/variants/{target.name}"

    def record(doc: dict) -> None:
        st = target.stat()
        doc.setdefault("assets", []).append(
            {
                "id": assets._asset_id(doc, target.stem),  # noqa: SLF001
                "path": out,
                "origin": "render",
                "kind": "video",
                "sha256": manifest["sha256"],
                "bytes": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "added": state.now(),
                "by": f"director (variant {sequence})",
            }
        )

    state.update(workdir, record)
    return out


def quality_of(workdir: str, manifest: dict, production: str) -> str:
    """passed, failed, incomplete, or not_reviewed."""
    certificate = manifest.get("certificate")
    if (
        isinstance(certificate, dict)
        and certificate.get("sha256") == manifest.get("sha256")
        and certificate.get("manifest") == production
        and approvals.variant_recorded(workdir, manifest["sequence"], certificate)
    ):
        return "passed"
    said = manifest.get("qc")
    return said if said in ("failed", "incomplete") else "not_reviewed"


def finished(
    workdir: str,
    sequence: str,
    format: str,
    framing: str,
    only: dict | None = None,
) -> dict | None:
    """The manifest of a draft that needs no new render: only its review is missing."""
    try:
        manifest = _manifest(_directory(workdir, sequence))
        preview_file(workdir, sequence)
    except VariantError:
        return None
    doc, _, _ = layout.read(workdir)
    same = (
        manifest["size"] == _ALIASES.get(format, format)
        and manifest.get("framing", "contain") == framing
        and (manifest.get("only_here") or {}) == (only or {})
        and manifest["production"] == human_review.production_digest(doc)
    )
    return manifest if same else None


def _pictured(doc: dict, scene: dict) -> list:
    """Which picture of a scene was looked at, and which part of it."""
    asset = state.asset_by_id(doc, scene.get("asset") or "") or {}
    return [
        asset.get("sha256") or asset.get("path"),
        scene.get("start") or 0,
        scene.get("duration_seconds"),
    ]


def known_focus(workdir: str, doc: dict, size: tuple[int, int]) -> dict:
    """By scene, where a draft of this shape already found the subject of the same picture ([] when it has
    none). Asked again it is never quite the same, so a new draft moved the cut of scenes nobody had
    touched, and they had to be reviewed from the beginning. Not one whose cut was then found wrong."""
    root = Path(workdir).resolve() / "renders" / "variants"
    drafts = []
    try:
        for directory in root.iterdir():
            if _valid_sequence(directory.name):
                try:
                    drafts.append(
                        ((directory / "manifest.json").stat().st_mtime_ns, _manifest(directory))
                    )
                except (OSError, VariantError):
                    continue
    except OSError:
        return {}
    pictured = {scene.get("id"): _pictured(doc, scene) for scene in doc.get("scenes") or []}
    known: dict = {}
    for _, manifest in sorted(drafts, key = lambda draft: draft[0]):
        focus = manifest.get("focus")
        if manifest["size"] != f"{size[0]}x{size[1]}" or not isinstance(focus, dict):
            continue
        for name, entry in focus.items():
            if not isinstance(entry, dict) or entry.get("of") != pictured.get(name):
                continue
            known.pop(name, None)
            points = entry.get("at")
            if not entry.get("cut") and isinstance(points, list) and all(map(_point, points)):
                known[name] = [tuple(point) for point in points]
    return known


def _point(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
        and value[0] >= 0
        and 0 <= value[1] <= 1
        and 0 <= value[2] <= 1
    )


def note_cut(workdir: str, sequence: str, frames: list[str] | None) -> None:
    """The review says a subject is cut away: its place is looked for again next time. ``frames``: where, as
    the sheets name them; None when it does not say."""
    directory = _directory(workdir, sequence)
    manifest = _manifest(directory)
    for name, entry in (manifest.get("focus") or {}).items():
        if frames is None or f"scene {name}" in frames:
            entry["cut"] = True
    _save(directory, manifest)


def note_quality(
    workdir: str,
    sequence: str,
    qc: str,
    certificate: dict | None = None,
) -> None:
    directory = _directory(workdir, sequence)
    manifest = _manifest(directory)
    manifest["qc"] = qc
    manifest.pop("certificate", None)
    if certificate:
        manifest["certificate"] = certificate
        approvals.record_variant(workdir, sequence, certificate)
    _save(directory, manifest)


def _save(directory: Path, manifest: dict) -> None:
    temporary = directory / "manifest.tmp"
    temporary.write_text(
        json.dumps(manifest, ensure_ascii = False, indent = 2) + "\n", encoding = "utf-8"
    )
    os.replace(temporary, directory / "manifest.json")


def preview_file(workdir: str, sequence: str) -> Path:
    """Resolve and verify exactly the bytes reported by a completed draft."""
    directory = _directory(workdir, sequence)
    manifest = _manifest(directory)
    film = _declared_movie(directory, manifest)
    try:
        if assets.sha256_of(str(film)) != manifest["sha256"]:
            raise VariantError("sequence movie changed after rendering")
    except OSError as exc:
        raise VariantError("sequence movie is unavailable") from exc
    return film


def render(
    workdir: str,
    sequence: str,
    format: str,
    framing: str = "contain",
    focus: dict | None = None,
    scenes: list | None = None,
) -> dict:
    """Create one immutable-name draft bundle in another frame size, from the approved storyboard and assets.
    ``focus``: by scene, where its subject is, for a cover that follows it ([]: it has none). ``scenes``: see
    ``adjusted``."""
    if not _valid_sequence(sequence):
        raise VariantError(
            "sequence must be 1–40 lowercase letters, digits, hyphens or underscores"
        )
    try:
        framing = media.parse_framing(framing)
    except media.ProjectError as exc:
        raise VariantError(str(exc)) from exc
    doc, _, _ = layout.read(workdir)
    if not approvals.storyboard_approved(workdir, doc):
        raise VariantError("approve the current storyboard before creating a variant")
    size = size_of(format)
    if size is None:
        raise VariantError("format must be a frame size like '1080x1920', or 9:16, 1:1, 16:9")
    if max(size) > media.MAX_SIDE:
        raise VariantError(f"the format is larger than {media.MAX_SIDE}")
    if size[0] % 2 or size[1] % 2:
        raise VariantError("the format must have even width and height for H.264")
    format = f"{size[0]}x{size[1]}"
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
        shown, only = adjusted(doc, scenes)
        raw = assemble.media_project(
            workdir,
            shown,
            size = size,
            output = output,
            run = Ffmpeg(workdir)._run,
            framing = framing,
            focus = {k: v for k, v in focus.items() if v} if focus and framing == "cover" else None,
        )
        if framing != "contain":
            raw["framing"] = framing
        parsed = media.parse(raw)
        if (parsed.width, parsed.height) != size:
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
        "framing": framing,
        "app": app,
        "production": human_review.production_digest(doc),
        "status": "building",
        "qc": "not_reviewed",
        "timeline": f"{prefix}/timeline.otio",
        "media": f"{prefix}/timeline.media.json",
        "project": f"{prefix}/edit.{'fcproj' if app == 'filmcraft' else 'json'}",
    }

    if only:
        manifest["only_here"] = only
    if focus and framing == "cover":
        manifest["follows"] = sorted(k for k, v in focus.items() if v)
        by_name = {scene.get("id"): scene for scene in doc.get("scenes") or []}
        manifest["focus"] = {
            name: {"of": _pictured(doc, by_name[name]), "at": [list(point) for point in points]}
            for name, points in focus.items()
            if name in by_name
        }

    def save() -> None:
        # The directory name is reserved exclusively above. Replace metadata atomically.
        _save(directory, manifest)

    _rendering.add(str(directory.resolve()))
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
        try:
            # The same loudness as the main film; what remains wrong is measured by its own check.
            qc.master_audio(workdir, output, qc.rules_for(doc, Ffmpeg(workdir)._run)[0])
        except qc.QcError as exc:
            manifest["mastering"] = str(exc)[:300]
        manifest.update(status = "draft", film = output, sha256 = assets.sha256_of(str(rendered)))
        save()
        return manifest
    except Exception as exc:
        manifest.update(status = "failed", error = str(exc))
        save()
        raise VariantError(str(exc)) from exc
    finally:
        _rendering.discard(str(directory.resolve()))
