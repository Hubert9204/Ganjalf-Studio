# SPDX-License-Identifier: AGPL-3.0-only
"""A reported answer becomes a case that can be asked again: nothing copied by hand, nothing personal."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.agent_eval import __main__ as cli, cases, runner
from core.plugins import agents, supervisor
from routes import agent_work, answer_reports as routes
from storage import agent_work_db as db, answer_reports
from utils.account_context import OWNER, AccountContext, bind_account, reset_account

SERVER = ("http://127.0.0.1:1", None)
ALICE = AccountContext("alice-id", "alicerossi")


@pytest.fixture(autouse = True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(routes, "list_accounts", lambda: [{"username": "alicerossi"}])


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(routes.router, prefix = "/r")
    app.include_router(agent_work.router, prefix = "/a")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    return TestClient(app)


def reported(**more):
    given = {
        "kind": "formula",
        "question": "Frequenza di taglio con R = 1 kΩ e C = 100 nF?",
        "answer": "10 kHz",
        "expected": "1,59 kHz",
        **more,
    }
    return answer_reports.add(ALICE, given, "GitHub main")


@pytest.mark.parametrize(
    "written, left",
    [
        ("scrivi a mario.rossi@example.org subito", "scrivi a [email] subito"),
        ("chiamami al +39 333 123 4567 o al 333 1234567", "chiamami al [phone] o al [phone]"),
        ("IBAN IT60 X054 2811 1010 0000 0123 456", "IBAN [iban]"),
        ("codice RSSMRA85T10A562S", "codice [tax code]"),
        ("matricola s123456, aula 3", "matricola [number], aula 3"),
        ("Mi chiamo Mario Rossi e studio", "Mi chiamo [name] e studio"),
        ("sono AliceRossi", "sono [name]"),
        ("apri /home/mario/tesi/cap1.tex", "apri <path>"),
        ("password=supersegreta12", "password=<redacted>"),
    ],
)
def test_what_is_personal_does_not_reach_the_draft(written, left):
    text, taken = cases.without_personal_data(written, ["alicerossi"])
    assert (text, taken > 0) == (left, True)


@pytest.mark.parametrize(
    "question",
    [
        "Una trave di 3200 mm con 12 500 N, E = 210000 MPa: quanto cede?",
        "f = 1/(2*pi*R*C) con R = 1000000 ohm; risultato 0,000 159 Hz?",
        "Converti 333.123.456 Pa in bar e 3.141592653589 rad in gradi",
        "Un motore da 1450 giri/min, 7,5 kW, 400 V, 50 Hz: coppia?",
    ],
)
def test_the_numbers_of_a_question_stay(question):
    assert cases.without_personal_data(question) == (question, 0)


@pytest.mark.parametrize(
    "answer, wanted, found",
    [
        ("La frequenza è **1,59 kHz**.", "1.59 kHz", True),
        ("vale $1{,}59\\,\\text{kHz}$", "1,59kHz", True),
        ("circa 11,59 kHz", "1,59 kHz", False),
        ("circa 1,591 kHz", "1,59 kHz", False),
        ("sono 1.59 kHz.", "1,59 kHz", True),
        ("2·10³ N", "2*10^3 N", True),
        ("2·103 N", "2*10^3 N", False),
        ("$2 \\cdot 10^{3}$ N", "2×10³ N", True),
        ("area 4 m²", "4 m^2", True),
        ("la valvola AISI-316L", "aisi 316", False),
        ("la valvola AISI 316L", "aisi 316l", True),
        ("non lo so: la fonte non basta", "non basta|non è scritto", True),
        ("è 5 V", "5 volt|5 V", True),
        ("tensione 5 VA", "5 V", False),
        ("(-3 °C)", "-3°C", True),
    ],
)
def test_an_answer_says_it_however_it_is_written(answer, wanted, found):
    assert cases.says(answer, wanted) is found


def test_from_the_report_to_the_case_nothing_is_typed_again(client):
    question = "Sono alicerossi, a@b.it. Frequenza di taglio con R = 1 kΩ e C = 100 nF?"
    report = reported(question = question)
    found = client.get(f"/r/{report['id']}/case").json()
    assert found["saved"] is False and found["taken"] == 2
    case = found["case"]
    assert case["question"].startswith("Sono [name], [email]") and case["must"] == ["1,59 kHz"]
    saved = client.put(
        f"/r/{report['id']}/case",
        json = {key: case[key] for key in ("question", "must", "mustNot")},
    )
    assert saved.status_code == 200 and saved.json()["saved"] is True
    # Who asked, and what the model answered, are not in what can be given away.
    text = json.dumps(saved.json()["case"], ensure_ascii = False)
    assert not any(word in text for word in ("alice", "a@b.it", "10 kHz", report["id"]))


def test_a_case_that_checks_nothing_is_refused(client):
    report = reported(expected = "")
    for body in (
        {"question": "f?", "must": [], "mustNot": []},
        {"question": " ", "must": ["1"]},
        {"question": "f?", "must": ["  "]},
        {"question": "f?", "must": [" | "]},
        {"question": "f?", "must": ["y" * 301]},
    ):
        assert client.put(f"/r/{report['id']}/case", json = body).status_code == 400, body
    assert "case" not in answer_reports.get(OWNER, report["id"])


def test_only_the_owner_makes_cases(client):
    from fastapi import HTTPException

    report = reported()
    token = bind_account(ALICE)
    try:
        for call in (
            lambda: routes.get_report_case(report["id"]),
            lambda: routes.save_report_case(
                report["id"], routes.CaseRequest(question = "f?", must = ["1"])
            ),
        ):
            with pytest.raises(HTTPException) as refused:
                call()
            assert refused.value.status_code == 403
    finally:
        reset_account(token)


def test_the_case_is_asked_again_and_says_what_was_missing(client, monkeypatch):
    report = reported()
    body = {"question": report["question"], "must": ["1,59 kHz"], "mustNot": ["10 kHz"]}
    name = client.put(f"/r/{report['id']}/case", json = body).json()["case"]["id"]
    # The last names 10 kHz to deny it: the answer is right. It used to count as wrong.
    answers = iter(["Sono 10 kHz.", "Sono più di 1,59 kHz.", "Sono 1.59 kHz, non 10 kHz."])

    def model(_base, _headers, payload, *_args, **_more):
        assert report["question"] in json.dumps(payload, ensure_ascii = False)
        return {"content": next(answers), "tool_calls": [], "usage": {}}

    monkeypatch.setattr(agents, "_post", model)
    monkeypatch.setattr(supervisor, "_server", lambda: SERVER)
    monkeypatch.setattr(supervisor, "_model_name", lambda: "m")
    monkeypatch.setenv("GANJALF_STUDIO_REVISION", "abcdef12" + "0" * 32)
    started = []
    monkeypatch.setattr(
        "core.inference.background_jobs.start",
        lambda _title, _kind, job: started.append(job) or "started",
    )
    real = runner.run_task
    monkeypatch.setattr(
        runner, "run_task", lambda task, **kw: real(task, **{**kw, "server": SERVER})
    )
    assert client.post("/a/evals", json = {"tasks": ["reported-" + "0" * 12]}).status_code == 400
    reply = client.post("/a/evals", json = {"tasks": [name], "repeats": 3})
    assert reply.status_code == 202 and reply.json()["tasks"] == [name]
    import threading

    said = []
    assert started[0](threading.Event(), said.append, None) == ""
    runs = client.get(f"/r/{report['id']}/case").json()["runs"]
    assert [run["passed"] for run in runs] == [True, False, False]
    assert runs[0]["version"].endswith("abcdef12")  # which code it was: "GitHub main" never changes
    assert (runs[2]["missing"], runs[2]["unwanted"]) == (["1,59 kHz"], ["10 kHz"])
    assert (runs[1]["missing"], runs[1]["unwanted"]) == ([], [])
    assert runs[1]["undetermined"] == ["1,59 kHz"] and "UNDETERMINED" in "".join(said)
    assert runs[1]["said"].startswith("Sono più di 1,59")
    # Reported answers do not change how the models compare in the benchmark.
    assert client.get("/a/evals").json()["comparison"] == {}


def test_a_downloaded_case_runs_from_the_command_line(client, monkeypatch, tmp_path, capsys):
    report = reported()
    body = {"question": report["question"], "must": ["1,59 kHz"]}
    case = client.put(f"/r/{report['id']}/case", json = body).json()["case"]
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case), encoding = "utf-8")
    monkeypatch.setattr(
        agents, "_post", lambda *a, **k: {"content": "1,59 kHz", "tool_calls": [], "usage": {}}
    )
    command = ["run", "--server", SERVER[0], "--model", "m", "--case", str(path)]
    assert cli.main(command) == 0
    assert f"PASS  {case['id']}" in capsys.readouterr().out
    path.write_text(json.dumps({**case, "id": "../x"}), encoding = "utf-8")
    assert cli.main(command) == 2
    assert [r["task"] for r in db.eval_results(task = case["id"])] == [case["id"]]
