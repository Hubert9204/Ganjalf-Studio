# SPDX-License-Identifier: AGPL-3.0-only

from .factory_base import Factory, seeder

ANSWER = "answer-report-matrix-sentinel"
# The owner reads and closes every account's reports: that is what they are for.
_OWNER_SEES = "reports are addressed to the installation owner"


@seeder("answer-report")
def seed_answer_report(account) -> dict[str, str]:
    from storage import answer_reports
    given = {"kind": "wrong", "answer": ANSWER, "question": "q", "note": "n"}
    return {"report_id": answer_reports.add(account, given, "test")["id"]}


FACTORIES = {
    "routes.answer_reports:PATCH:/{report_id}": Factory(
        "answer-report", {"state": "fixed"}, fragment = ANSWER, owner = (200,), reason = _OWNER_SEES
    ),
    "routes.answer_reports:DELETE:/{report_id}": Factory(
        "answer-report", success = 204, owner = (204,), reason = _OWNER_SEES
    ),
} | {
    f"routes.answer_reports:{method}:/{{report_id}}/case": Factory(
        "answer-report",
        body,
        right = (403,),
        wrong = (403,),
        owner = (200,),
        reason = "owner-only: other accounts get 403 before the id is read; the owner runs the cases",
    )
    for method, body in (("GET", None), ("PUT", {"question": "q", "must": ["n"]}))
}

SKIPPED: dict[str, str] = {}
