"""Creative Studio routes (routes/creative.py) in the account matrix.

They are owner-only: any other account gets 403 before the project id is read, and the owner's
creative projects are folders on the owner's machine. Their behaviour is covered by
tests/test_ganjalf_creative.py (test_only_the_owner_in_the_app_changes_a_creative_project and
test_creative_media_and_quality_from_app) and, for
the generation routes (M5), tests/test_ganjalf_creative_generation.py
(test_the_generation_routes_are_the_owners_alone).
"""

FACTORIES: dict = {}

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
