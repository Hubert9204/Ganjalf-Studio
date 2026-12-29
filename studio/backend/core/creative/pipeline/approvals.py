# SPDX-License-Identifier: AGPL-3.0-only
"""What the pipeline's gates rest on, recorded where an agent cannot write.

creative.json says where a project stands and stays readable and editable by hand, but the agents
edit files of the project, so what it claims opens nothing by itself:

* the request shown to the user (which storyboard, which code),
* the user's approval of a storyboard,
* quality control's certificate of a draft, the one delivery copies.

Each is also recorded in the account database when the server itself grants it. A project copied to
another machine, or approved before this record existed, is shown for approval again.

Limit: a chat with Full access to the computer can write any file, this database included.
"""

from __future__ import annotations

import hashlib
import json
import os

from storage import creative_db

from . import state

REQUEST = "storyboard_request"
APPROVAL = "storyboard_approval"
CERTIFICATE = "qc_certificate"


def _digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys = True, ensure_ascii = False).encode("utf-8")
    ).hexdigest()


def project_id(workdir: str):
    return creative_db.project_for_workdir(os.path.realpath(workdir))


def _recorded(workdir: str, kind: str, digest: str) -> bool:
    pid = project_id(workdir)
    return bool(pid) and creative_db.seal_digest(pid, kind) == digest


def _record(workdir: str, kind: str, digest: str) -> None:
    pid = project_id(workdir)
    if pid:
        creative_db.set_seal(pid, kind, digest)


def withdraw(workdir: str) -> None:
    """A new storyboard, or changes asked: whatever was granted before no longer stands."""
    pid = project_id(workdir)
    if pid:
        creative_db.clear_seals(pid, REQUEST, APPROVAL, CERTIFICATE)


def record_request(workdir: str, request: dict) -> None:
    _record(workdir, REQUEST, _digest([request.get("fingerprint"), request.get("code_sha")]))


def request_recorded(workdir: str, request: dict) -> bool:
    return _recorded(
        workdir, REQUEST, _digest([request.get("fingerprint"), request.get("code_sha")])
    )


def record_approval(workdir: str, fingerprint: str) -> None:
    _record(workdir, APPROVAL, fingerprint)


def storyboard_approved(workdir: str, doc: dict) -> bool:
    """The user approved exactly this storyboard, and Ganjalf saw them do it."""
    board = state.phase(doc, "storyboard")
    fingerprint = state.fingerprint(doc)
    return (
        board.get("status") == "done"
        and (board.get("approved") or {}).get("fingerprint") == fingerprint
        and _recorded(workdir, APPROVAL, fingerprint)
    )


def record_certificate(workdir: str, certificate: dict) -> None:
    _record(workdir, CERTIFICATE, _digest(certificate))


def certificate_recorded(workdir: str, certificate: dict) -> bool:
    return _recorded(workdir, CERTIFICATE, _digest(certificate))


def record_music(workdir: str, sha256: str) -> None:
    """Music, or a sound, that Ganjalf itself made here: these very bytes, which are nobody's voice."""
    _record(workdir, f"music:{sha256[:32]}", sha256)


def is_own_music(workdir: str, sha256: str) -> bool:
    return bool(sha256) and _recorded(workdir, f"music:{sha256[:32]}", sha256)


def _seen(frames: str, rule: str) -> str:
    return f"seen:{frames[:32]}:{_digest(rule)[:32]}"


def record_seen(workdir: str, frames: str, rule: str) -> None:
    """The reviewer looked at exactly these frames and the rule held."""
    _record(workdir, _seen(frames, rule), frames)


def already_seen(workdir: str, frames: str, rule: str) -> bool:
    return _recorded(workdir, _seen(frames, rule), frames)


def record_variant(workdir: str, sequence: str, certificate: dict) -> None:
    _record(workdir, f"{CERTIFICATE}:{sequence}", _digest(certificate))


def variant_recorded(workdir: str, sequence: str, certificate: dict) -> bool:
    return _recorded(workdir, f"{CERTIFICATE}:{sequence}", _digest(certificate))
