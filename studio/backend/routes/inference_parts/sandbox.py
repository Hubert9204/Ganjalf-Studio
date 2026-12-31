# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Sandbox file serving (/sandbox/{session_id}/...): list, open, reveal, upload and serve.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.

# =====================================================================

# Sandbox file serving  (/sandbox/{session_id}/{filename})
# =====================================================================

_SANDBOX_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    # `nosniff` pins the type either way, so serve .avif as an image.
    ".avif": "image/avif",
    # `.svg` stays OUT: a model-chosen inline SVG would be same-origin script execution.
}


def _sandbox_dir_for(session_id: str, create: bool = True) -> str:
    """create=False resolves the path without creating it, so read-only lookups leave no directory."""
    from core.inference.tools import get_sandbox_workdir, resolve_sandbox_workdir

    resolver = get_sandbox_workdir if create else resolve_sandbox_workdir
    return os.path.realpath(resolver(session_id))


# Taken from the snapshot walk so the card never advertises a file this route refuses.
from core.inference.tools import (
    _INTERNAL_SANDBOX_FILES,
    _MAX_SANDBOX_PATH_SEGMENTS,
    _MAX_SNAPSHOT_DIRS,
    _MAX_SNAPSHOT_FILES,
    _servable_segment,
    _user_path_parts,
)
from utils.paths.path_utils import is_appledouble_metadata


def _contained_sandbox_path(session_id: str, filename: str) -> tuple[str, str]:
    """Containment is decided by the realpath, not the string, so an escaping symlink is refused."""
    parts = [part for part in filename.replace("\\", "/").split("/") if part not in ("", ".")]
    if not parts or len(_user_path_parts(parts)) > _MAX_SANDBOX_PATH_SEGMENTS:
        raise HTTPException(status_code = 404, detail = "Not found")
    for part in parts:
        # os.path.join drops the prefix on an absolute segment or drive; realpath check backs this.
        if part == ".." or os.path.isabs(part) or os.path.splitdrive(part)[0]:
            raise HTTPException(status_code = 404, detail = "Not found")
        if not _re.fullmatch(r"[^/\\\x00-\x1f]{1,255}", part):
            raise HTTPException(status_code = 404, detail = "Not found")
    sandbox_dir = _sandbox_dir_for(session_id, create = False)
    # The lexical check above is the cheap refusal; this one knows the real scratch dir.
    if len(_user_path_parts(parts, sandbox_dir)) > _MAX_SANDBOX_PATH_SEGMENTS:
        raise HTTPException(status_code = 404, detail = "Not found")
    file_path = os.path.realpath(os.path.join(sandbox_dir, *parts))
    if file_path != sandbox_dir and not file_path.startswith(sandbox_dir + os.sep):
        raise HTTPException(
            status_code = status.HTTP_403_FORBIDDEN,
            detail = "Access denied",
        )
    return sandbox_dir, file_path


class _PartialListing(list):
    """A listing that stopped at a cap or found no folder: a name it lacks may still exist."""


def _sandbox_listing_names(sandbox_dir: str) -> "list[str]":
    """Bounded like the snapshot walk, so an unpacked archive cannot turn a listing into a crawl."""
    names: "list[str]" = []
    visited = 0
    for base, dirs, entries in os.walk(sandbox_dir):
        visited += 1
        if visited > _MAX_SNAPSHOT_DIRS:
            return _PartialListing(names)
        relative = base[len(sandbox_dir) :].strip(os.sep)
        depth = len(_user_path_parts(relative.split(os.sep) if relative else []))
        # Depth 0 is the sandbox itself, whose files are one segment, hence the minus one; drop segments the route would refuse so the two walks agree
        dirs[:] = (
            []
            if depth >= _MAX_SANDBOX_PATH_SEGMENTS - 1
            else [d for d in sorted(dirs) if not d.startswith(".") and _servable_segment(d)]
        )
        for entry in sorted(entries):
            # Mirrors the snapshot, dotfiles included; bookkeeping is hidden only in the sandbox root.
            if base == sandbox_dir and entry in _INTERNAL_SANDBOX_FILES:
                continue
            if not _servable_segment(entry):
                continue
            path = os.path.join(base, entry)
            try:
                if not os.path.isfile(path) or os.path.islink(path):
                    continue
            except OSError:
                continue
            if is_appledouble_metadata(Path(path)):
                continue
            names.append(os.path.relpath(path, sandbox_dir).replace(os.sep, "/"))
            if len(names) >= _MAX_SNAPSHOT_FILES:
                return _PartialListing(names)
    return names


def _sandbox_listing(sandbox_dir: str) -> "list[dict]":
    """Name, size and mtime for everything this chat's tools left behind."""
    files = []
    if not os.path.isdir(sandbox_dir):
        return _PartialListing()
    names = _sandbox_listing_names(sandbox_dir)
    for name in names:
        path = os.path.join(sandbox_dir, name)
        try:
            stat = os.stat(path)
        except OSError:
            continue
        files.append(
            {
                "name": name,
                "size": stat.st_size,
                "modified": int(stat.st_mtime),
                "inline": os.path.splitext(name)[1].lower() in _SANDBOX_MEDIA_TYPES,
            }
        )
    return _PartialListing(files) if isinstance(names, _PartialListing) else files


@router.get("/sandbox/{session_id}")
async def list_sandbox_files(
    session_id: str,
    request: Request,
    token: Optional[str] = None,
    session: Optional[str] = None,
):
    """Where this chat's files are, and what is in there.

    The path answers "where did my file go"; before this the only way to find
    one was to search the filesystem by hand.
    """
    await _authenticate_header_or_query(request, token)

    from starlette.concurrency import run_in_threadpool

    def _resolve_and_list() -> "tuple[str, list[dict]]":
        # The query form allows ids with a slash; ASGI decodes %2F before route matching.
        sandbox_dir = _sandbox_dir_for(session or session_id, create = False)
        if not os.path.isdir(sandbox_dir):
            # The legacy-tree background move can race resolve; one more resolve finds it.
            sandbox_dir = _sandbox_dir_for(session or session_id, create = False)
        return sandbox_dir, _sandbox_listing(sandbox_dir)

    # Resolving scans the root; keep it off the event loop for slow filesystems.
    sandbox_dir, files = await run_in_threadpool(_resolve_and_list)
    # complete: a file an earlier answer names and this list lacks has been deleted.
    complete = not isinstance(files, _PartialListing)
    return {"path": sandbox_dir, "files": files, "complete": complete}


@router.api_route("/sandbox-archive/{session_id}", methods = ["GET", "HEAD"])
async def download_sandbox_archive(
    session_id: str,
    request: Request,
    token: Optional[str] = None,
    session: Optional[str] = None,
    name: str = "",
):
    """The whole folder of this chat or project as a ZIP (core/sandbox_archive.py)."""
    await _authenticate_header_or_query(request, token)

    from starlette.concurrency import run_in_threadpool

    from core import sandbox_archive

    def _resolve() -> str:
        for _ in range(2):  # the move of an older tree can race the first look
            folder = _sandbox_dir_for(session or session_id, create = False)
            if os.path.isdir(folder):
                return folder
        raise HTTPException(status_code = 404, detail = "Not found")

    folder = await run_in_threadpool(_resolve)
    if (session or session_id).startswith("project-"):
        from core.devices import sync as device_sync
        await run_in_threadpool(device_sync.refresh, session or session_id)
    called = _re.sub(r'[\x00-\x1f/\\\\:*?"<>|]+', "-", name).strip(" .-")[:80] or "ganjalf"
    headers = {
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
        # The bytes go out as they are made: a proxy that waits for all of them would give up.
        "X-Accel-Buffering": "no",
        "Content-Disposition": f"attachment; filename=\"ganjalf.zip\"; filename*=UTF-8''{_urlquote(called)}.zip",
    }
    if request.method == "HEAD":
        return Response(status_code = 200, media_type = "application/zip", headers = headers)
    return StreamingResponse(
        sandbox_archive.stream(folder, _INTERNAL_SANDBOX_FILES),
        media_type = "application/zip",
        headers = headers,
    )


def _sandbox_regular_file(session_id: str, filename: str) -> tuple[str, str]:
    """(sandbox_dir, contained path) of a regular (not linked) file in the sandbox, or a 404."""
    import stat as _stat

    sandbox_dir, path = _contained_sandbox_path(session_id, filename)
    try:
        entry = os.lstat(path)
    except OSError:
        raise HTTPException(status_code = 404, detail = "Not found") from None
    if not _stat.S_ISREG(entry.st_mode):
        raise HTTPException(status_code = 404, detail = "Not found")
    return sandbox_dir, path


def _unmoved_sandbox_file(root: str, path: str) -> str:
    """``path`` resolved, if it still names the same file under ``root``; a link swapped in since
    the check is refused, since a reveal hands the file manager a name."""
    try:
        real = os.path.realpath(path)
        expected = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
        actual = os.path.relpath(real, os.path.realpath(root))
    except ValueError:
        raise FileNotFoundError(path) from None
    if expected != actual or actual.startswith(os.pardir) or not os.path.isfile(real):
        raise FileNotFoundError(path)
    return real


@router.post("/sandbox/{session_id}/open")
async def open_sandbox_file(
    session_id: str,
    request: Request,
    file: str,
    token: Optional[str] = None,
    session: Optional[str] = None,
):
    """Open one of this chat's sandbox files with the OS default app.

    Like reveal, this is the backend host's desktop, so it only means anything in
    the desktop app. Only document and media types open: the files are
    model-written, and a script or app would run rather than be viewed.
    """
    await _authenticate_header_or_query(request, token)
    # It launches an app on the host's desktop, like the library and model reveals.
    account_access.require_installation_owner()

    from pathlib import Path

    from starlette.concurrency import run_in_threadpool

    from utils.paths.path_utils import open_in_default_app

    root, path = await run_in_threadpool(_sandbox_regular_file, session or session_id, file)
    try:
        await run_in_threadpool(open_in_default_app, Path(path), Path(root))
    except PermissionError:
        raise HTTPException(
            status_code = 415, detail = "This kind of file does not open outside Ganjalf"
        ) from None
    except FileNotFoundError:
        raise HTTPException(status_code = 404, detail = "Not found") from None
    except Exception:
        logger.error(f"Failed to open sandbox file {path}", exc_info = True)
        raise HTTPException(status_code = 500, detail = "Failed to open the file") from None
    return {"status": "ok"}


@router.post("/sandbox/{session_id}/reveal")
async def reveal_sandbox_dir(
    session_id: str,
    request: Request,
    token: Optional[str] = None,
    session: Optional[str] = None,
    file: Optional[str] = None,
):
    """Open this chat's sandbox directory in the OS file manager.

    With ``file``, that file is selected in its folder instead.

    The file manager is the backend host's, so this only means anything when the
    backend runs on the user's own machine, which is the desktop app.
    """
    await _authenticate_header_or_query(request, token)
    # Like open: it drives the host's desktop, so only its owner may.
    account_access.require_installation_owner()

    from starlette.concurrency import run_in_threadpool

    if file:
        from pathlib import Path

        from utils.paths.path_utils import reveal_in_file_manager

        root, path = await run_in_threadpool(_sandbox_regular_file, session or session_id, file)
        try:
            real = await run_in_threadpool(_unmoved_sandbox_file, root, path)
            await run_in_threadpool(reveal_in_file_manager, Path(real))
        except FileNotFoundError:
            raise HTTPException(status_code = 404, detail = "Not found") from None
        except Exception:
            logger.error(f"Failed to reveal sandbox file {path}", exc_info = True)
            raise HTTPException(status_code = 500, detail = "Failed to open file manager") from None
        return {"status": "ok", "path": path}

    def _resolve_existing() -> "str | None":
        sandbox_dir = _sandbox_dir_for(session or session_id, create = False)
        if not os.path.isdir(sandbox_dir):
            # One more resolve: the legacy move can race resolve.
            sandbox_dir = _sandbox_dir_for(session or session_id, create = False)
        return sandbox_dir if os.path.isdir(sandbox_dir) else None

    # Resolving scans the sandbox root, so it stays off the event loop.
    sandbox_dir = await run_in_threadpool(_resolve_existing)
    if sandbox_dir is None:
        raise HTTPException(status_code = 404, detail = "This chat has no folder yet")

    from pathlib import Path

    from utils.paths.path_utils import reveal_in_file_manager

    try:
        # expect_dir: a tool replacing its sandbox with a file would otherwise reveal the root.
        await run_in_threadpool(reveal_in_file_manager, Path(sandbox_dir), expect_dir = True)
    except FileNotFoundError:
        # Distinguish a vanished sandbox from a missing file manager (xdg-open).
        if os.path.isdir(sandbox_dir):
            logger.error(f"Failed to reveal sandbox {sandbox_dir}", exc_info = True)
            raise HTTPException(status_code = 500, detail = "Failed to open file manager")
        raise HTTPException(status_code = 404, detail = "This chat has no folder yet")
    except Exception:
        logger.error(f"Failed to reveal sandbox {sandbox_dir}", exc_info = True)
        raise HTTPException(status_code = 500, detail = "Failed to open file manager")
    return {"status": "ok", "path": sandbox_dir}


@router.post("/sandbox/{session_id}/upload")
async def upload_sandbox_file(
    session_id: str,
    file: UploadFile = File(...),
    overwrite: bool = Form(False),
    path: Optional[str] = Form(None, max_length = 1024),
    session: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
):
    """Put one file into this chat's sandbox folder, where its tools read and write.

    Saved at the folder's root under the file's own name, or at ``path``, a relative one, for a
    file of a folder that is copied whole. A taken name is a 409 unless
    ``overwrite``, so a second upload never silently replaces what a tool wrote.
    """
    from starlette.concurrency import run_in_threadpool

    from core.inference.tools import SandboxUploadExists, save_sandbox_upload
    from utils.upload_limits import SANDBOX_UPLOAD_MAX_BYTES
    from core import guest_space

    guest_space.check_upload()
    path = path if isinstance(path, str) else None  # a direct caller may leave it out

    def _chunks():
        total = 0
        while chunk := file.file.read(1 << 20):
            total += len(chunk)
            if total > SANDBOX_UPLOAD_MAX_BYTES:
                raise HTTPException(status_code = 413, detail = f"{file.filename} is too large")
            yield chunk

    try:
        saved = await run_in_threadpool(
            save_sandbox_upload, session or session_id, file.filename, _chunks(), overwrite, path
        )
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = f"{exc}") from None
    except SandboxUploadExists as exc:
        raise HTTPException(status_code = 409, detail = f"{exc} already exists") from None
    except OSError:
        logger.error("Failed to save a sandbox upload", exc_info = True)
        raise HTTPException(status_code = 500, detail = "Could not save the file") from None
    return saved


@router.api_route("/sandbox/{session_id}/{filename:path}", methods = ["GET", "HEAD"])
async def serve_sandbox_file(
    session_id: str,
    filename: str,
    request: Request,
    token: Optional[str] = None,
    session: Optional[str] = None,
):
    """
    Serve a file a tool call created in this chat's sandbox.

    Images keep their real media type and render inline. Everything else is an
    opaque attachment: the model picks these filenames, so an inline text/html
    or image/svg+xml would be same-origin script execution. nosniff plus a
    Content-Disposition filename is what makes serving them safe.

    Accepts auth via an Authorization header or a query token. Unsloth uses an
    authenticated fetch and object URL; query auth remains for older clients.
    """
    # ── Authentication (header or query param) ──────────────────
    await _authenticate_header_or_query(request, token)

    # ── Filename sanitization + path containment ────────────────
    import stat as _stat

    from starlette.concurrency import run_in_threadpool

    safe_filename = os.path.basename(filename)

    # Runs in a worker like the listing: resolving the sandbox and opening the file both touch disk.
    def _open_checked() -> "tuple[int, int]":
        _dir, path = _contained_sandbox_path(session or session_id, filename)
        if not os.path.isfile(path):
            # The legacy move can rename the tree after resolve; retry once.
            _dir, path = _contained_sandbox_path(session or session_id, filename)
        try:
            # O_NOFOLLOW: tool code can plant a link between the check and the open.
            handle = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except OSError:
            raise HTTPException(status_code = 404, detail = "Not found") from None
        try:
            info = os.fstat(handle)
            # Re-check containment against the open descriptor, or a swapped parent link escapes.
            _dir, again = _contained_sandbox_path(session or session_id, filename)
            checked = os.stat(again)
            if not _stat.S_ISREG(info.st_mode) or (checked.st_dev, checked.st_ino) != (
                info.st_dev,
                info.st_ino,
            ):
                raise HTTPException(status_code = 404, detail = "Not found")
        except BaseException:
            os.close(handle)
            raise
        return handle, info.st_size

    handle, size = await run_in_threadpool(_open_checked)
    head_only = getattr(request, "method", "GET").upper() == "HEAD"
    if head_only:
        # FastAPI adds no HEAD to GET routes; nothing is read since artifacts can be huge.
        os.close(handle)

    ext = os.path.splitext(safe_filename)[1].lower()
    media_type = _SANDBOX_MEDIA_TYPES.get(ext)
    headers = {
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
    }
    if media_type is None:
        media_type = "application/octet-stream"
        # RFC 5987: ASCII fallback plus UTF-8 form, so "ventas año.csv" saves.
        ascii_name = safe_filename.encode("ascii", "replace").decode("ascii").replace('"', "_")
        quoted = _urlquote(safe_filename)
        headers["Content-Disposition"] = (
            f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quoted}"
        )

    headers["Content-Length"] = str(size)
    if head_only:
        return Response(status_code = 200, media_type = media_type, headers = headers)

    def _read():
        # Exactly Content-Length: another call can still append to this file.
        remaining = size
        with os.fdopen(handle, "rb") as opened:
            while remaining > 0:
                chunk = opened.read(min(64 * 1024, remaining))
                if not chunk:
                    return
                remaining -= len(chunk)
                yield chunk

    return StreamingResponse(_read(), media_type = media_type, headers = headers)
