# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: an answer reported as wrong, seen by who runs this installation (storage/answer_reports.py)."""

import asyncio
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field

from auth.authentication import get_current_subject
from auth.storage import list_accounts
from storage import answer_reports
from utils.account_context import current_account, is_owner_context
from utils.ganjalf_update import version_with_commit

router = APIRouter(dependencies = [Depends(get_current_subject)])


class ReportRequest(BaseModel):
    kind: Literal["wrong", "source", "formula", "unit", "tool", "language", "other"]
    note: str = Field("", max_length = 4_000)
    expected: str = Field("", max_length = 4_000)
    question: str = Field("", max_length = 200_000)
    answer: str = Field(..., min_length = 1, max_length = 1_000_000)
    model: str = Field("", max_length = 300)


class StateRequest(BaseModel):
    state: Literal["open", "fixed"]


class CaseRequest(BaseModel):
    question: str = Field(..., min_length = 1, max_length = 20_000)
    must: list[str] = Field(default_factory = list, max_length = 20)
    mustNot: list[str] = Field(default_factory = list, max_length = 20)


def _missing() -> HTTPException:
    return HTTPException(status_code = 404, detail = "Report not found")


@router.get("")
def list_reports():
    return {"reports": answer_reports.listed(current_account())}


@router.post("", status_code = status.HTTP_201_CREATED)
async def add_report(payload: ReportRequest):
    account = current_account()

    def add() -> dict:
        return answer_reports.add(account, payload.model_dump(), version_with_commit())

    try:
        report = await asyncio.to_thread(add)
    except answer_reports.TooMany:
        raise HTTPException(
            status_code = 409, detail = "Too many reports: delete some of the old ones first"
        )
    return {"id": report["id"]}


@router.patch("/{report_id}")
def set_report_state(report_id: str, payload: StateRequest):
    found = answer_reports.set_state(current_account(), report_id, payload.state)
    if found is None:
        raise _missing()
    return found


def _report_for_a_case(report_id: str) -> dict:
    # Only the owner runs cases, and a draft tells which words are the names of accounts.
    if not is_owner_context():
        raise HTTPException(status_code = 403, detail = "Only the owner can make a test case")
    found = answer_reports.get(current_account(), report_id)
    if found is None:
        raise _missing()
    return found


@router.get("/{report_id}/case")
def get_report_case(report_id: str):
    """The case made from a report, or a draft of it, and how it went each time it was run."""
    from core.agent_eval import cases
    from storage import agent_work_db

    report = _report_for_a_case(report_id)
    name = cases.case_id(report_id)
    if report.get("case"):
        return {
            "saved": True,
            "taken": 0,
            "case": cases.exported(report),
            "runs": [
                {
                    "passed": run["passed"],
                    "model": run["model"],
                    "createdAt": run["createdAt"],
                    "version": run["metrics"].get("version"),
                    "missing": run["metrics"].get("missing") or [],
                    "unwanted": run["metrics"].get("unwanted") or [],
                    "undetermined": run["metrics"].get("undetermined") or [],
                    "said": run["metrics"].get("said") or "",
                }
                for run in reversed(agent_work_db.eval_results(task = name))
            ][:20],
        }
    drafted = cases.draft(report, [account["username"] for account in list_accounts()])
    taken = drafted.pop("taken")
    return {
        "saved": False,
        "taken": taken,
        "case": cases.exported({**report, "case": drafted}),
        "runs": [],
    }


@router.put("/{report_id}/case")
def save_report_case(report_id: str, payload: CaseRequest):
    from core.agent_eval import cases

    report = _report_for_a_case(report_id)
    case = {"question": payload.question, "must": payload.must, "mustNot": payload.mustNot}
    try:
        cases.to_task(cases.exported({**report, "case": case}))
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    answer_reports.set_case(current_account(), report_id, case)
    return get_report_case(report_id)


@router.delete("/{report_id}", status_code = status.HTTP_204_NO_CONTENT)
def delete_report(report_id: str):
    if not answer_reports.remove(current_account(), report_id):
        raise _missing()
    return Response(status_code = status.HTTP_204_NO_CONTENT)
