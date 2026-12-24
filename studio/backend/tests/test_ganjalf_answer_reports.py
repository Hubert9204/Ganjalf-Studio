# SPDX-License-Identifier: AGPL-3.0-only
"""Reported answers: kept on this computer, seen by who wrote them and by the owner."""

from __future__ import annotations

import pytest

from storage import answer_reports
from utils.account_context import OWNER, AccountContext

ALICE = AccountContext("alice-id", "alice")
BOB = AccountContext("bob-id", "bob")


@pytest.fixture(autouse = True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    return tmp_path


def _add(account, **more):
    given = {
        "kind": "formula",
        "question": "f?",
        "answer": "f = 1/RC",
        "note": "manca 2 pi",
        **more,
    }
    return answer_reports.add(account, given, "GitHub main")


def test_a_report_holds_what_a_test_needs(home):
    report = _add(ALICE, expected = "1/(2 pi RC)", model = "qwen")
    (found,) = answer_reports.listed(OWNER)
    assert found == report
    assert (found["question"], found["answer"], found["expected"]) == (
        "f?",
        "f = 1/RC",
        "1/(2 pi RC)",
    )
    assert (found["version"], found["model"], found["username"]) == ("GitHub main", "qwen", "alice")
    assert [p.name for p in (home / "answer-reports").iterdir()] == [f"{report['id']}.json"]


def test_the_owner_sees_all_and_the_others_their_own():
    hers, his = _add(ALICE), _add(BOB)
    assert {r["id"] for r in answer_reports.listed(OWNER)} == {hers["id"], his["id"]}
    assert [r["id"] for r in answer_reports.listed(BOB)] == [his["id"]]
    assert answer_reports.set_state(BOB, hers["id"], "fixed") is None
    assert answer_reports.remove(BOB, hers["id"]) is False
    assert answer_reports.set_state(OWNER, hers["id"], "fixed")["state"] == "fixed"
    assert answer_reports.remove(OWNER, hers["id"]) is True
    assert answer_reports.listed(ALICE) == []


@pytest.mark.parametrize("report_id", ["../../auth", "x", "", "A" * 32])
def test_an_id_is_never_a_path(report_id):
    assert answer_reports.get(OWNER, report_id) is None


def test_long_texts_are_cut_and_an_account_cannot_fill_the_disk(monkeypatch):
    assert len(_add(ALICE, answer = "x" * 100_000)["answer"]) == 60_000
    monkeypatch.setattr(answer_reports, "MOST_PER_ACCOUNT", 1)
    with pytest.raises(answer_reports.TooMany):
        _add(ALICE)
    _add(BOB)


def test_a_damaged_file_does_not_hide_the_others(home):
    good = _add(ALICE)
    (home / "answer-reports" / f"{'0' * 32}.json").write_text("{", encoding = "utf-8")
    assert [r["id"] for r in answer_reports.listed(OWNER)] == [good["id"]]
