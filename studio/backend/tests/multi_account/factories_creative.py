"""Creative Studio routes (routes/creative.py) in the account matrix.

They are owner-only: any other account gets 403 before the project id is read, and the owner's
creative projects are folders on the owner's machine. Their behaviour is covered by
tests/test_ganjalf_creative.py (test_only_the_owner_in_the_app_changes_a_creative_project and
test_creative_media_and_quality_from_app) and, for
the generation routes (M5), tests/test_ganjalf_creative_generation.py
(test_the_generation_routes_are_the_owners_alone).
"""

# New QC routes carry attestations and an exact draft, so they also exercise the
# full real-account matrix (not just mocked owner checks in the Creative tests).
import hashlib
import json

from .factory_base import Factory, call_seeder, seeder

_TOKEN = "a" * 64
_TAKE = b"synthetic matrix voice"
_DRAFT = "matrix synthetic reviewed draft"
_TAKE_PATH = "assets/generated/matrix-take.wav"
_TAKE_HASH = hashlib.sha256(_TAKE).hexdigest()
_TAKE_INFO = {
    "id": "matrix-take",
    "path": _TAKE_PATH,
    "sha256": _TAKE_HASH,
    "selection": "saved:Matrix voice",
    "model": "chatterbox",
    "ledger": 1,
}
_SCOPE = hashlib.sha256(
    json.dumps([_TAKE_INFO], sort_keys = True, ensure_ascii = False).encode()
).hexdigest()


@seeder("creative-reviewed-draft")
def seed_reviewed_draft(account) -> dict[str, str]:
    from core.creative import assets, layout
    from core.creative.pipeline import approvals, director, human_review, qc, state
    from storage import creative_db, studio_db
    from utils.account_context import run_as

    params = call_seeder("project", account, "right")
    pid = params["project_id"]

    def seed():
        folder = studio_db.ensure_chat_project_workspace(pid)["sandboxPath"]
        layout.init(folder, "Matrix reviewed draft")
        creative_db.register(pid, folder)
        director.set_brief(folder, {"goal": "Test", "duration_seconds": 3})
        director.set_storyboard(
            folder,
            {"scenes": [{"duration_seconds": 3, "prompt": "Landscape", "voice_text": "Ciao"}]},
            [],
        )
        from pathlib import Path

        root = Path(folder)
        (root / _TAKE_PATH).write_bytes(_TAKE)
        doc, sha, _ = layout.read(folder)
        doc["assets"].append(
            {
                "id": _TAKE_INFO["id"],
                "path": _TAKE_PATH,
                "sha256": _TAKE_HASH,
                "origin": "generated",
                "kind": "audio",
                "generation": {
                    "route": "local",
                    "model": "chatterbox",
                    "ledger": 1,
                    "params": {"voice": _TAKE_INFO["selection"], "language": "it", "text": "Ciao"},
                },
            }
        )
        doc["scenes"][0]["voice_asset"] = _TAKE_INFO["id"]
        # Seed an existing stored approval for the isolation fixture, including
        # accounts that cannot use Creative Studio. Do not impersonate an owner.
        board = state.phase(doc, "storyboard")
        board.pop("approval_request", None)
        board["approved"] = {
            "at": "2026-01-01",
            "by": "fixture",
            "fingerprint": state.fingerprint(doc),
        }
        state.set_status(board, "done", "seeded fixture")
        layout.write(folder, doc, expect = sha)
        # The gates believe only what Ganjalf itself recorded, not what creative.json says.
        approvals.record_approval(folder, state.fingerprint(doc))
        draft = root / "renders/draft.mp4"
        draft.write_text(_DRAFT, encoding = "utf-8")
        report = {
            "film": "renders/draft.mp4",
            "checked_at": "2026-01-01",
            "passed": False,
            "technical_passed": True,
            "defects": 0,
            "warnings": 0,
            "findings": [],
            "facts": {},
            "rules_to_check_by_eye": ["Check source"],
            "visual_review": {
                "status": "incomplete",
                "checks": [
                    {
                        "id": 1,
                        "rule": "Check source",
                        "status": "unverified",
                        "reason": "Needs owner evidence",
                    }
                ],
            },
        }
        qc._write_report(folder, report)
        assert human_review.seal(
            folder, report, assets.sha256_of(str(draft)), human_review.production_digest(doc)
        )
        candidate = creative_db.qc_review(pid)
        creative_db.set_qc_review(
            pid,
            _TOKEN,
            {
                key: value
                for key, value in candidate.items()
                if key not in ("token", "evidence", "decided_at")
            },
        )
        assert human_review.voice_consent_request(folder)["scope"] == _SCOPE

    run_as(account, seed)
    return params


@seeder("creative-variant")
def seed_variant(account) -> dict[str, str]:
    from pathlib import Path

    from core.creative import assets, layout
    from core.creative.pipeline import human_review
    from storage import creative_db, studio_db
    from utils.account_context import run_as

    params = call_seeder("project", account, "right")
    pid = params["project_id"]

    def seed():
        folder = studio_db.ensure_chat_project_workspace(pid)["sandboxPath"]
        doc, _, _ = layout.init(folder, "Matrix variant")
        creative_db.register(pid, folder)
        root = Path(folder) / "renders/variants/matrix"
        root.mkdir(parents = True, exist_ok = True)
        film = root / "draft.mp4"
        film.write_text(_DRAFT, encoding = "utf-8")
        (root / "manifest.json").write_text(
            json.dumps(
                {
                    "sequence": "matrix",
                    "size": "720x1280",
                    "app": "ffmpeg",
                    "status": "draft",
                    "production": human_review.production_digest(doc),
                    "film": "renders/variants/matrix/draft.mp4",
                    "sha256": assets.sha256_of(str(film)),
                }
            ),
            encoding = "utf-8",
        )

    run_as(account, seed)
    return {**params, "sequence": "matrix"}


_QC_OWNER = {
    "right": (403,),
    "wrong": (403,),
    "reason": "Creative Studio belongs to the owner, even when a non-owner has a matching project ID.",
    "absent": _DRAFT,
}
FACTORIES = {
    "routes.creative:GET:/projects/{project_id}/variants/{sequence}/file": Factory(
        "creative-variant", **_QC_OWNER
    ),
    "routes.creative:GET:/projects/{project_id}/qc/draft": Factory(
        "creative-reviewed-draft", query = {"token": _TOKEN}, **_QC_OWNER
    ),
    "routes.creative:POST:/projects/{project_id}/qc/evidence": Factory(
        "creative-reviewed-draft",
        {"token": _TOKEN, "evidence": {"1": "Synthetic source checked"}},
        **_QC_OWNER,
    ),
    "routes.creative:POST:/projects/{project_id}/qc/voice-consent": Factory(
        "creative-reviewed-draft", {"scope": _SCOPE, "authorize": True}, **_QC_OWNER
    ),
}

_OWNER_ONLY = (
    "owner-only: other accounts get 403 before the id is read; tests/test_ganjalf_creative.py"
)

SKIPPED: dict[str, str] = {
    f"routes.creative:{method}:{path}": _OWNER_ONLY
    for method, path in (
        ("POST", "/projects/{project_id}"),
        ("GET", "/projects/{project_id}"),
        ("PATCH", "/projects/{project_id}"),
        ("POST", "/projects/{project_id}/originals"),
        ("POST", "/projects/{project_id}/originals/verify"),
        ("GET", "/projects/{project_id}/changes"),
        ("GET", "/projects/{project_id}/assets/{asset_id}/file"),
        ("GET", "/projects/{project_id}/qc"),
        ("POST", "/projects/{project_id}/timeline/from-media"),
        ("POST", "/projects/{project_id}/apps/run"),
        ("GET", "/projects/{project_id}/desktop"),
        ("PUT", "/projects/{project_id}/desktop"),
        ("POST", "/projects/{project_id}/desktop/start"),
        ("POST", "/projects/{project_id}/desktop/stop"),
        ("GET", "/projects/{project_id}/generation/settings"),
        ("PUT", "/projects/{project_id}/generation/settings"),
        ("POST", "/projects/{project_id}/generation/estimate"),
        ("POST", "/projects/{project_id}/generation/run"),
        ("GET", "/projects/{project_id}/generation/confirmations"),
        ("POST", "/projects/{project_id}/generation/confirmations/{confirmation_id}"),
        ("GET", "/projects/{project_id}/pipeline"),
        ("POST", "/projects/{project_id}/pipeline/approve"),
    )
}
