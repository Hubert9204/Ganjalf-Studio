# SPDX-License-Identifier: AGPL-3.0-only
"""Regressions from a real long-context engineering iteration."""

import json
from pathlib import Path

import pytest

from core.creative.cad import service
from core.inference import background_jobs, context_window
from core.plugins import agents


@pytest.mark.parametrize(
    "arguments",
    [
        {"agent": "general-purpose", "run_in_background": True},
        {"agent": "general-purpose", "task": " "},
        {"agent": "general-purpose", "task": 42},
        {"tasks": [{"agent": "a", "task": "work"}, {"agent": "b"}]},
        {"tasks": "not JSON", "agent": "a", "task": "work"},
    ],
)
def test_invalid_agent_requests_do_not_start_jobs(monkeypatch, arguments):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid request must not launch work")

    monkeypatch.setattr(agents, "run_agent", unexpected)
    monkeypatch.setattr(background_jobs, "start", unexpected)
    reply = agents.run_agents(arguments, session_id = "unit-v2")
    assert reply.startswith("Error:") and "Nothing was started" in reply


@pytest.mark.parametrize(
    "status", ["invalid", "error", "limit", "no_report", "cancelled", "completed"]
)
def test_background_agent_keeps_the_real_outcome(monkeypatch, status):
    def run_agent(task, *, record, **kwargs):
        record.status = status
        return "agent report"

    def start(command, session, run):
        log = []
        outcome = run(None, log.append, 60)
        assert "agent report" in "".join(log)
        return outcome

    monkeypatch.setattr(agents, "run_agent", run_agent)
    monkeypatch.setattr(agents, "_subagent_stop", lambda *args: None)
    monkeypatch.setattr(background_jobs, "start", start)
    reply = agents.run_agents(
        {"agent": "a", "task": "work", "run_in_background": True},
        session_id = "unit-v2",
    )
    expected = (
        "completed" if status == "completed" else "cancelled" if status == "cancelled" else "failed"
    )
    assert background_jobs.outcome_of(reply)[0] == expected


def test_parallel_reports_are_preserved_but_partial_failure_is_not_success(monkeypatch):
    def run_agent(task, *, record, **kwargs):
        record.status = "completed" if task["agent"] == "a" else "limit"
        return task["agent"] + " report"

    monkeypatch.setattr(agents, "run_agent", run_agent)
    monkeypatch.setattr(agents, "_subagent_stop", lambda *args: None)
    reply = agents.run_agents(
        {"tasks": [{"agent": "a", "task": "one"}, {"agent": "b", "task": "two"}]},
        session_id = "unit-v2",
    )
    assert reply.startswith("Error:")
    assert "b (limit)" in reply and "a report" in reply and "b report" in reply


def test_immediate_background_failure_is_a_tool_error(monkeypatch):
    monkeypatch.setattr(background_jobs, "_jobs", {})
    monkeypatch.setattr(background_jobs, "_next_number", lambda scope: (9876543, False))
    monkeypatch.setattr(background_jobs, "_last_number", 9876542)
    reply = background_jobs.start("agent test", "unit-v2", lambda *args: "Error: no model")
    assert reply.startswith("Error:")
    assert "already ended" in reply
    assert "failed" in reply.lower() or "error" in reply.lower()


def call(body):
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_0",
                "function": {
                    "name": "edit_file",
                    "arguments": json.dumps({"path": "V2/a.py", "new_string": body}),
                },
            }
        ],
    }


def test_history_receipt_is_not_a_payload_and_old_receipts_still_refused():
    thread = [
        call("x" * 8000),
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "content": "Wrote 8000 chars to V2/a.py",
        },
    ]
    fitted = context_window.compact_executed_call_arguments(thread, "call_0")
    args = json.loads(fitted[0]["tool_calls"][0]["function"]["arguments"])
    assert "History only" in args["new_string"]
    assert context_window.compaction_receipt_field(args) == "new_string"
    legacy = {"new_string": args["new_string"].replace(context_window._RECEIPT_ADVICE, "")}
    assert context_window.compaction_receipt_field(legacy) == "new_string"
    assert context_window.compact_executed_call_arguments(fitted, "call_0") == fitted


def test_reused_call_id_does_not_inherit_the_previous_write():
    thread = [
        call("x" * 8000),
        {"role": "tool", "tool_call_id": "call_0", "content": "Wrote 8000 chars to V2/a.py"},
        {"role": "user", "content": "Make another change"},
        call("y" * 8000),
    ]
    fitted = context_window.compact_executed_call_arguments(thread, "call_0")
    args = json.loads(fitted[-1]["tool_calls"][0]["function"]["arguments"])
    assert "already written" not in args["new_string"]


@pytest.fixture
def cad_stub(monkeypatch):
    calls = []

    def run(job, workdir):
        calls.append((job, Path(workdir)))
        if job["action"] == "reference":
            return {"ok": True}
        out = Path(job["out"])
        artifact = out / "part.stl"
        artifact.write_text("test artifact")
        return {"ok": True, "files": [str(artifact)]}

    monkeypatch.setattr(service.install, "installed", lambda: True)
    monkeypatch.setattr(service.protect, "is_creative", lambda workdir: False)
    monkeypatch.setattr(service, "_run", run)
    return calls


def test_cad_build_reference_and_rebuild_are_scoped(tmp_path, cad_stub):
    baseline = tmp_path / "V1"
    baseline.mkdir()
    original = baseline / "original.stl"
    original.write_text("baseline")
    parent = "Unità_V2/cad"
    request = {"name": "piece", "output_dir": parent, "code": "parts = {}"}
    result = service.run("build", str(tmp_path), request)
    assert result["script"] == parent + "/cad-piece/piece.py"
    assert result["files"] == [parent + "/cad-piece/part.stl"]
    assert cad_stub[-1][1] == tmp_path / parent / "cad-piece"
    service.run("build", str(tmp_path), {"name": "piece", "output_dir": parent})
    service.run("reference", str(tmp_path), {"query": "box", "output_dir": parent})
    assert cad_stub[-1][1] == tmp_path / parent
    assert original.read_text() == "baseline"
    assert not (tmp_path / "cad-piece").exists()


@pytest.mark.parametrize(
    "path", ["../V1", "/tmp/bad", "C:/bad", "V2/../V1", "V2/.ganjalf", "NUL", "a."]
)
def test_bad_output_path_is_refused(tmp_path, cad_stub, path):
    reply = service.tool(
        {"action": "build", "name": "piece", "output_dir": path, "code": "1"}, str(tmp_path)
    )
    assert reply.startswith("Error:")
    assert not cad_stub


def test_creative_output_cannot_go_into_sources(tmp_path, cad_stub, monkeypatch):
    monkeypatch.setattr(service.protect, "is_creative", lambda workdir: True)
    reply = service.tool(
        {
            "action": "build",
            "name": "piece",
            "output_dir": "assets/source",
            "code": "1",
        },
        str(tmp_path),
    )
    assert reply.startswith("Error:")
    assert not cad_stub


def test_cad_rejects_existing_linked_output(tmp_path, cad_stub):
    parent = tmp_path / "V2" / "cad-piece"
    parent.mkdir(parents = True)
    original = tmp_path / "original.py"
    original.write_text("unchanged")
    try:
        (parent / "piece.py").hardlink_to(original)
    except OSError:
        pytest.skip("hard links unavailable")
    reply = service.tool(
        {"action": "build", "name": "piece", "output_dir": "V2", "code": "1"}, str(tmp_path)
    )
    assert reply.startswith("Error:") and "hard-linked" in reply
    assert original.read_text() == "unchanged"
    assert not cad_stub


def test_cad_reference_rejects_dangling_cache_link(tmp_path, cad_stub):
    parent = tmp_path / "V2"
    parent.mkdir()
    try:
        (parent / ".ganjalf").symlink_to(tmp_path / "missing", target_is_directory = True)
    except OSError:
        pytest.skip("symbolic links unavailable")
    reply = service.tool({"action": "reference", "query": "box", "output_dir": "V2"}, str(tmp_path))
    assert reply.startswith("Error:") and "linked" in reply
    assert not cad_stub
