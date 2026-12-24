# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: an answer reported as wrong, seen by who runs this installation (storage/answer_reports.py)."""

import asyncio
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field

from auth.authentication import get_current_subject
from storage import answer_reports
from utils.account_context import current_account
from utils.studio_version import get_studio_version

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


def _missing() -> HTTPException:
    return HTTPException(status_code = 404, detail = "Report not found")


@router.get("")
def list_reports():
    return {"reports": answer_reports.listed(current_account())}


@router.post("", status_code = status.HTTP_201_CREATED)
async def add_report(payload: ReportRequest):
    account = current_account()

    def add() -> dict:
        return answer_reports.add(account, payload.model_dump(), get_studio_version())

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


@router.delete("/{report_id}", status_code = status.HTTP_204_NO_CONTENT)
def delete_report(report_id: str):
    if not answer_reports.remove(current_account(), report_id):
        raise _missing()
    return Response(status_code = status.HTTP_204_NO_CONTENT)
