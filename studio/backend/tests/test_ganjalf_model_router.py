"""Ganjalf: which loaded model works in which agent role (core/plugins/model_router.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import model_slots, tools
from core.inference.llama_cpp import LlamaCppBackend
from core.inference.orchestrator import routed_slot
from core.plugins import agents, model_router, supervisor
from routes import agent_work, inference as routes
from storage import agent_work_db as db
from utils.account_context import AccountContext, run_as


def llama(name, **fields):
    return SimpleNamespace(
        **{
            "model_identifier": name,
            "hf_variant": "Q4_K_M",
            "is_loaded": True,
            "supports_tools": True,
            "context_length": 65536,
            "effective_parallel_slots": 1,
            "base_url": f"http://{name}",
            "_auth_headers": None,
            **fields,
        }
    )


@pytest.fixture
def models(monkeypatch, tmp_path):
    """A primary model and a second one beside it."""
    small = model_slots.ExtraSlot(llama = llama("small"), orchestrator = None, account = "owner")
    monkeypatch.setattr(routes, "_llama_cpp_backend", llama("big"))
    monkeypatch.setattr(model_slots, "slots", [small])
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(tmp_path))
    return small


def test_the_backend_has_what_the_agents_read_from_it():
    """The sub-agents read `active_model_name`, which a llama.cpp backend never had, so the loaded
    model's recommended sampling was never used."""
    for name in ("model_identifier", "hf_variant", "context_length", "supports_tools", "base_url"):
        assert hasattr(LlamaCppBackend, name), name
    assert hasattr(LlamaCppBackend, "effective_parallel_slots")


def test_without_a_choice_every_role_is_the_chats_model(models):
    assert {model_router.choose(role).model for role in model_router.ROLES} == {"big:Q4_K_M"}
    token = routed_slot.set(models)  # a chat that itself runs on the second model
    try:
        assert model_router.choose("coder").model == "small:Q4_K_M"
    finally:
        routed_slot.reset(token)


def test_a_chosen_model_takes_the_role(models):
    model_router.set_roles({"researcher": "SMALL:Q4_K_M"})
    choice = model_router.choose("researcher")
    assert choice.slot is models and choice.reason == "chosen for this role"
    assert model_router.choose("coder").slot is None
    model_router.set_roles({"researcher": None})
    assert model_router.choose("researcher").slot is None
    with pytest.raises(ValueError, match = "no such role"):
        model_router.set_roles({"boss": "x"})


@pytest.mark.parametrize(
    "fields,role,reason",
    [
        ({"supports_tools": False}, "coder", "cannot call tools"),
        ({"context_length": 2048}, "planner", "too small"),
        ({"is_loaded": False}, "coder", "not loaded"),
    ],
)
def test_a_model_that_cannot_take_the_role_is_replaced_and_the_reason_kept(
    models, fields, role, reason
):
    models.llama = llama("small", **fields)
    model_router.set_roles({role: "small:Q4_K_M"})
    choice = model_router.choose(role)
    assert choice.slot is None and choice.model == "big:Q4_K_M" and reason in choice.reason


def test_a_model_without_tools_can_still_plan(models):
    models.llama = llama("small", supports_tools = False)
    model_router.set_roles({"planner": "small:Q4_K_M"})
    assert model_router.choose("planner").slot is models


def test_the_model_is_held_while_it_works_and_let_go_after(models):
    model_router.set_roles({"coder": "small:Q4_K_M"})
    with model_router.using("coder"):
        assert models.refs == 1 and routes.get_llama_cpp_backend() is models.llama
        assert model_slots.claim_victim(models) is False
    assert models.refs == 0 and routes.get_llama_cpp_backend().model_identifier == "big"
    with pytest.raises(RuntimeError):
        with model_router.using("coder"):
            raise RuntimeError
    assert models.refs == 0


def test_a_model_unloaded_at_the_last_moment_is_not_used(models, monkeypatch):
    stale = model_router.Choice("coder", models, "small:Q4_K_M", "x")
    monkeypatch.setattr(model_router, "choose", lambda role: stale)
    model_slots.slots.remove(models)
    with model_router.using("coder") as choice:
        assert choice.slot is None and "unloaded" in choice.reason
        assert routes.get_llama_cpp_backend().model_identifier == "big"
    assert models.refs == 0


def test_agents_planning_and_review_go_to_their_models(models, monkeypatch):
    asked = []

    def fake_post(
        base_url,
        headers,
        payload,
        timeout,
        cancel_event = None,
    ):
        asked.append((base_url, "schema" if "response_format" in payload else "agent"))
        if "response_format" in payload:
            return {
                "content": '{"tasks": [{"id": "a", "agent": "explore", "task": "look"}]}',
                "tool_calls": [],
            }
        return {"content": "seen\nRESULT: done", "tool_calls": []}

    monkeypatch.setattr(agents, "_post", fake_post)
    model_router.set_roles({"researcher": "small:Q4_K_M"})
    assert "1/1 tasks completed" in supervisor.run_plan({"goal": "g"}, session_id = "s")
    assert asked == [("http://big", "schema"), ("http://small", "agent")]
    (run,) = db.list_traces()
    models_used = [e for e in db.get_trace(run["id"])["events"] if e["kind"] == "model"]
    assert models_used[0]["data"] == {"model": "small:Q4_K_M", "reason": "chosen for this role"}
    assert models_used[0]["name"] == "researcher"


def test_the_loaded_models_recommended_sampling_reaches_the_sub_agent(models, monkeypatch):
    payloads = []

    def fake_post(
        base_url,
        headers,
        payload,
        timeout,
        cancel_event = None,
    ):
        payloads.append(payload)
        return {"content": "ok", "tool_calls": []}

    monkeypatch.setattr(agents, "_post", fake_post)
    monkeypatch.setattr(routes, "_llama_cpp_backend", llama("unsloth/Qwen3-Coder-Next-GGUF"))
    record = agents.AgentRecord()
    agents.run_agent({"agent": "explore", "task": "x"}, session_id = "s", record = record)
    assert (payloads[0]["temperature"], payloads[0]["top_k"]) == (1.0, 40)
    assert record.model == "unsloth/Qwen3-Coder-Next-GGUF"


def test_roles_belong_to_the_account_and_are_set_over_http(models):
    app = FastAPI()
    app.include_router(agent_work.router, prefix = "/a")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    client = TestClient(app)
    answer = client.put("/a/model-roles", json = {"reviewer": "small:Q4_K_M"}).json()
    assert answer["now"]["reviewer"] == {"model": "small:Q4_K_M", "reason": "chosen for this role"}
    assert [m["id"] for m in answer["loaded"]] == ["big:Q4_K_M", "small:Q4_K_M"]
    client.put("/a/model-roles", json = {"coder": "gone"})
    now = client.get("/a/model-roles").json()
    assert (
        now["roles"]["reviewer"] == "small:Q4_K_M" and "not loaded" in now["now"]["coder"]["reason"]
    )
    assert now["problems"] == {
        "planner": None,
        "coder": "not_loaded",
        "researcher": None,
        "reviewer": None,
    }
    assert all(set(m["unfit"]) == set(model_router.ROLES) for m in now["loaded"])
    assert client.put("/a/model-roles", json = {"boss": "x"}).status_code == 422
    alice = AccountContext("acc-alice", "alice")
    assert run_as(alice, model_router.get_roles)["reviewer"] is None


CACHED = "/home/u/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a5"


def test_a_model_from_the_cache_goes_by_its_repository(models, monkeypatch):
    """The folder of a revision is no name to show, and a role given to it was lost at the next one."""
    monkeypatch.setattr(routes, "_llama_cpp_backend", llama(CACHED, hf_variant = "UD-Q4_K_XL"))
    name = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL"
    assert model_router.choose("coder").model == name
    model_router.set_roles({"coder": f"{CACHED.replace('85a5', 'older')}:UD-Q4_K_XL"})
    assert model_router.get_roles()["coder"] == name
    assert model_router.choose("coder").reason == "chosen for this role"
    for other in ("unsloth/x-GGUF", "/models/mine.gguf", "C:\\models\\mine.gguf", None):
        assert model_router.readable(other) == other
    assert model_router.readable(r"C:\hf\models--a--b--c\snapshots\1f:Q4") == "a/b--c:Q4"
