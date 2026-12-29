# SPDX-License-Identifier: AGPL-3.0-only
"""An owner can supply evidence for unverified (never failed) requirements of an exact draft.

The request and owner's evidence live in the account database, not in agent-editable
creative.json. A changed draft, report or production manifest invalidates the request.
The machine's original verdict remains in the combined report.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets

from core.creative import assets, layout
from storage import creative_db

from . import approvals, state


class ReviewError(ValueError):
    pass


def _makes_the_film(doc: dict) -> list:
    """Every asset but the films the project itself has delivered: one more of those changes nothing of
    what the others were made from."""
    used = {scene.get("asset") for scene in doc.get("scenes") or []}
    return [
        a
        for a in doc.get("assets") or []
        if a.get("id") in used
        or a.get("origin") != "render"
        or not str(a.get("path") or "").startswith("deliver/")
    ]


def production_digest(doc: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            {
                "brief": doc.get("brief"),
                "style": doc.get("style"),
                "scenes": doc.get("scenes"),
                "assets": _makes_the_film(doc),
                "music": (doc.get("timeline") or {}).get("music"),
            },
            sort_keys = True,
            ensure_ascii = False,
        ).encode()
    ).hexdigest()


project_id = approvals.project_id


def _path(workdir: str, rel: str) -> str:
    root = os.path.realpath(workdir)
    path = os.path.join(root, *rel.split("/"))
    if (
        os.path.commonpath((root, path)) != root
        or os.path.realpath(path) != path
        or not os.path.isfile(path)
    ):
        raise ReviewError("The reviewed project file is missing or linked")
    return path


def _report(workdir: str) -> tuple[dict, str]:
    with open(_path(workdir, "qc/report.json"), "rb") as handle:
        raw = handle.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ReviewError("The quality report is too large")
    report = json.loads(raw)
    if not isinstance(report, dict):
        raise ReviewError("Invalid quality report")
    return report, hashlib.sha256(raw).hexdigest()


def _unverified(report: dict) -> list[dict]:
    visual = report.get("visual_review") or {}
    if not isinstance(visual, dict):
        return []
    checks = visual.get("checks") or []
    rules = report.get("rules_to_check_by_eye") or []
    if (
        not isinstance(checks, list)
        or not isinstance(rules, list)
        or any(
            not isinstance(c, dict)
            or type(c.get("id")) is not int
            or not isinstance(c.get("reason"), str)
            for c in checks
        )
    ):
        return []
    if (
        report.get("film") != "renders/draft.mp4"
        or report.get("technical_passed") is not True
        or report.get("passed") is not False
        or report.get("defects") != 0
        or visual.get("status") != "incomplete"
        or not checks
        or len(checks) != len(rules)
        or {c.get("id") for c in checks} != set(range(1, len(rules) + 1))
        or any(c.get("status") not in ("passed", "unverified") for c in checks)
    ):
        return []
    return [
        {"id": c["id"], "rule": rules[c["id"] - 1], "reason": c["reason"]}
        for c in checks
        if c["status"] == "unverified"
    ]


def seal(workdir: str, report: dict, draft_sha: str, manifest: str) -> bool:
    pid = project_id(workdir)
    pending = _unverified(report)
    if not pid or not pending:
        return False
    try:
        saved, report_sha = _report(workdir)
        if saved != report or assets.sha256_of(_path(workdir, "renders/draft.mp4")) != draft_sha:
            return False
        doc, _, _ = layout.read(workdir)
        if production_digest(doc) != manifest:
            return False
    except (OSError, ValueError):
        return False
    creative_db.set_qc_review(
        pid,
        secrets.token_hex(32),
        {
            "draft_sha": draft_sha,
            "manifest": manifest,
            "report_sha": report_sha,
            "pending": pending,
            "machine_verdict": report["visual_review"],
        },
    )
    return True


def current(workdir: str, *, verify_draft: bool = True):
    """Return a sealed candidate and its report. Invalidated candidates never grant approval."""
    pid = project_id(workdir)
    candidate = creative_db.qc_review(pid) if pid else None
    if not candidate:
        return None
    try:
        doc, _, _ = layout.read(workdir)
        if not approvals.storyboard_approved(workdir, doc) or candidate[
            "manifest"
        ] != production_digest(doc):
            return None
        report, report_sha = _report(workdir)
        if report_sha != candidate["report_sha"] or _unverified(report) != candidate["pending"]:
            return None
        if (
            verify_draft
            and assets.sha256_of(_path(workdir, "renders/draft.mp4")) != candidate["draft_sha"]
        ):
            return None
    except (OSError, ValueError):
        return None
    return candidate, report


def attest(workdir: str, token: str, evidence: dict[int, str]) -> dict:
    from utils.account_context import current_account

    account = current_account()
    if account.via_api_key or not account.is_owner:
        raise ReviewError("Only the project owner in the app can supply human evidence")
    found = current(workdir)
    if not found or found[0]["token"] != token or found[0].get("evidence"):
        raise ReviewError("The review changed or is already answered; refresh the report")
    candidate, _ = found
    if set(evidence) != {item["id"] for item in candidate["pending"]}:
        raise ReviewError("Supply evidence for every unverified rule, only those rules")
    clean = {str(key): value.strip() for key, value in evidence.items()}
    if any(not value or len(value) > 2000 for value in clean.values()):
        raise ReviewError("Every rule needs non-empty, specific evidence (at most 2000 characters)")
    if not creative_db.attest_qc_review(project_id(workdir), token, clean):
        raise ReviewError("The review changed; refresh the report")
    return {"token": token, "evidence": clean}


def preview(workdir: str, token: str) -> str:
    found = current(workdir)
    if not found or found[0]["token"] != token:
        raise ReviewError("The reviewed draft changed; refresh the report")
    return _path(workdir, "renders/draft.mp4")


def combined(candidate: dict, report: dict) -> dict:
    evidence = candidate["evidence"]
    report["human_review"] = {
        "token": candidate["token"],
        "draft_sha": candidate["draft_sha"],
        "manifest": candidate["manifest"],
        "decided_at": candidate["decided_at"],
        "evidence": evidence,
        "machine_verdict": report["visual_review"],
    }
    report["visual_review"] = _merged_visual(candidate)
    report["passed"] = True
    return report


def _merged_visual(candidate: dict) -> dict:
    evidence = candidate["evidence"]
    visual = candidate["machine_verdict"]
    return {
        "status": "passed",
        "checks": [
            {**c, "status": "passed", "review_source": "human", "reason": evidence[str(c["id"])]}
            if c["status"] == "unverified"
            else dict(c, review_source = "model")
            for c in visual["checks"]
        ],
    }


def delivery_valid(workdir: str, certificate: dict) -> bool:
    human = certificate.get("human_review")
    pid = project_id(workdir)
    candidate = creative_db.qc_review(pid) if pid else None
    if not human:
        if (
            candidate
            and candidate["draft_sha"] == certificate.get("sha256")
            and candidate["manifest"] == certificate.get("manifest")
        ):
            return False  # cannot strip the owner-evidence metadata from a sealed request
        return not any(
            c.get("review_source") == "human"
            for c in certificate.get("visual_review", {}).get("checks", [])
        )
    return bool(
        candidate
        and candidate.get("evidence")
        and candidate["token"] == human.get("token")
        and candidate["draft_sha"] == certificate.get("sha256") == human.get("draft_sha")
        and candidate["manifest"] == certificate.get("manifest") == human.get("manifest")
        and candidate["evidence"] == human.get("evidence")
        and candidate["decided_at"] == human.get("decided_at")
        and candidate["machine_verdict"] == human.get("machine_verdict")
        and _merged_visual(candidate) == certificate.get("visual_review")
    )


def _known_music(workdir: str, asset: dict) -> bool:
    """An imported original, or bytes the server itself made or mixed."""
    path = str(asset.get("path") or "")
    if asset.get("origin") == "source" and path.startswith("assets/source/"):
        return True
    try:
        return approvals.is_own_music(workdir, assets.sha256_of(_path(workdir, path)))
    except (OSError, ReviewError):
        return False


def voice_consent_request(workdir: str, *, verify_files: bool = False) -> dict | None:
    """Saved local voice permission is separate from the model's evaluation of a film.

    Bind approval to the actual takes used by this project, not the voice's display
    name alone, nor any claim written by an agent in the manifest or chat: what a take was made
    with comes from the account's database, and from the manifest only for takes older than that.
    """
    doc, _, _ = layout.read(workdir)
    pid = project_id(workdir)
    known = creative_db.voice_takes(pid) if pid else []
    cloned = any(take["selection"] for take in known)
    takes = {}
    for scene in doc.get("scenes") or []:
        asset = state.asset_by_id(doc, scene.get("voice_asset") or "") or {}
        if not asset.get("path"):
            continue
        generation = asset.get("generation") or {}
        claimed = (generation.get("params") or {}).get("voice")
        selection = claimed if generation.get("route") == "local" else None
        if not creative_db.is_saved_voice(selection):
            selection = None
        marks = {asset.get("sha256")}
        if cloned:
            try:  # the file itself: the manifest may name another
                marks.add(assets.sha256_of(_path(workdir, asset["path"])))
            except (OSError, ReviewError):
                pass
        same = [take for take in known if take["sha256"] in marks or take["path"] == asset["path"]]
        selection = next((take["selection"] for take in same if take["selection"]), selection)
        if selection is None and cloned and not same:
            # Cut or converted from who knows what, where a saved voice has been used.
            selection = "unrecorded"
        if selection is None:
            continue
        item = {
            "id": asset["id"],
            "path": asset["path"],
            "sha256": asset.get("sha256"),
            "selection": selection,
            "model": generation.get("model"),
            "ledger": generation.get("ledger"),
        }
        if verify_files and (
            not item["sha256"] or assets.sha256_of(_path(workdir, item["path"])) != item["sha256"]
        ):
            raise ReviewError("A saved voice take is missing or changed; verify the project assets")
        takes[item["id"]] = item
    music = state.asset_by_id(
        doc, ((doc.get("timeline") or {}).get("music") or {}).get("asset") or ""
    )
    if cloned and music and not _known_music(workdir, music):
        # Mixed by hand, where a saved voice has been used: it may be in there, whatever the manifest says.
        takes[music["id"]] = {
            "id": music["id"],
            "path": music.get("path"),
            "sha256": music.get("sha256"),
            "selection": "unrecorded",
            "model": None,
            "ledger": None,
        }
    if not takes:
        return None
    items = sorted(takes.values(), key = lambda item: item["id"])
    scope = hashlib.sha256(
        json.dumps(items, sort_keys = True, ensure_ascii = False).encode()
    ).hexdigest()
    if not pid:
        raise ReviewError("Register the creative project before authorizing a saved voice")
    decided_at = creative_db.voice_consent(pid, scope)
    return {
        "scope": scope,
        "selections": sorted({item["selection"] for item in items}),
        "takes": len(items),
        "decided_at": decided_at,
        "answered": decided_at is not None,
    }


def attest_voice_consent(workdir: str, scope: str) -> dict:
    from utils.account_context import current_account

    account = current_account()
    if account.via_api_key or not account.is_owner:
        raise ReviewError("Only the project owner in the app can authorize use of a saved voice")
    request = voice_consent_request(workdir, verify_files = True)
    if not request or request["scope"] != scope:
        raise ReviewError("The saved voice takes changed; refresh the project")
    decided_at = creative_db.record_voice_consent(project_id(workdir), scope)
    return {**request, "decided_at": decided_at, "answered": True}


def verified_voice_consent(workdir: str) -> dict | None:
    request = voice_consent_request(workdir, verify_files = True)
    if request and not request["answered"]:
        raise ReviewError("Authorize use of the recorded saved voice takes in Quality & delivery")
    return request
