# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M5: local and remote generation, estimates and spending limits.

The runners that load a model or reach a provider are replaced by stand-ins here: these tests check
the rules (where a generation runs, what it may cost, who may approve a cost, what is recorded), the
GPU queue they go through and the project files they write. The real runners are tried on a real
machine (docs/creative-studio/M5_RAPPORTO.md).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sys
import threading
import time
import wave
from pathlib import Path

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from auth.authentication import authenticated_via_api_key, get_current_subject  # noqa: E402
from core.creative import layout, protect  # noqa: E402
from core.creative.generation import decide as rules  # noqa: E402
from core.creative.generation import runners, service  # noqa: E402
from core.creative.generation import settings as gen_settings  # noqa: E402
from core.inference import gpu_coordinator as gc  # noqa: E402
from gpu_stand_ins import Card, Models  # noqa: E402
from test_audio_cpp_umbrella_ids import _add_snapshot, hub  # noqa: E402, F401
from routes import creative as creative_routes  # noqa: E402
from storage import creative_db, studio_db  # noqa: E402

PROJECT = "creative-gen-p1"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def _wav(seconds: float, rate: int = 8000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * int(rate * seconds))
    return buffer.getvalue()


def _clear_db() -> None:
    with studio_db.get_connection() as conn:
        for table in (
            "creative_generation_settings",
            "creative_generations",
            "creative_cost_confirmations",
        ):
            conn.execute(f"DELETE FROM {table}")
        conn.commit()


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "spot"
    root.mkdir()
    with studio_db.get_connection() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO chat_projects (id, name, created_at, updated_at) VALUES (?, ?, 1, 1)",
            (PROJECT, PROJECT),
        )
        conn.commit()
    layout.init(str(root), "Spot")
    creative_db.register(PROJECT, os.path.realpath(root))
    protect.forget_cache()
    _clear_db()
    yield os.path.realpath(root)
    _clear_db()
    with studio_db.get_connection() as conn:
        conn.execute("DELETE FROM creative_snapshots WHERE project_id = ?", (PROJECT,))
        conn.execute("DELETE FROM creative_projects WHERE project_id = ?", (PROJECT,))
        conn.commit()
    protect.forget_cache()


@pytest.fixture
def machine(monkeypatch):
    """The server loop, the GPU queue on an 8 GB card, and stand-in runners that log their calls."""
    from core.inference import chat_media_swap, media_chat_tools

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target = loop.run_forever, daemon = True)
    thread.start()
    before = media_chat_tools._server_loop
    media_chat_tools.remember_server_loop(loop)
    card = Card()
    coordinator = gc.Coordinator(meter = card, residents = Models(card))
    gc.reset_for_tests(coordinator)
    monkeypatch.setattr(chat_media_swap, "_media_busy", lambda: False)
    calls: list = []
    state = {"offline": False, "remote_seconds": 3.0}

    async def local_image(params, model, ctx):
        calls.append(("local", "image", model, gc.holding() is not None, time.monotonic()))
        path = os.path.join(ctx.scratch, "out.png")
        Path(path).write_bytes(PNG)
        return runners.Output(
            path, "png", {"width": 1024, "height": 1024, "seed": 7}, {"images": 1}
        )

    async def local_voice(params, model, ctx):
        calls.append(("local", "voice", model, gc.holding() is not None, time.monotonic()))
        path = os.path.join(ctx.scratch, "out.wav")
        Path(path).write_bytes(_wav(2.0))
        return runners.Output(
            path, "wav", {"seconds": 2.0}, {"seconds": 2.0, "chars": len(params["text"])}
        )

    async def remote_image(params, provider, model, ctx):
        calls.append(
            ("remote", "image", f"{provider}/{model}", gc.holding() is not None, time.monotonic())
        )
        if state["offline"]:
            raise runners.Unreachable("Could not reach the image endpoint.")
        path = os.path.join(ctx.scratch, "out.png")
        Path(path).write_bytes(PNG)
        return runners.Output(path, "png", {"width": 1024, "height": 1024}, {"images": 1})

    async def remote_voice(params, provider, model, ctx):
        calls.append(
            ("remote", "voice", f"{provider}/{model}", gc.holding() is not None, time.monotonic())
        )
        if state["offline"]:
            raise runners.Unreachable("Could not reach the speech endpoint.")
        seconds = state["remote_seconds"]
        path = os.path.join(ctx.scratch, "out.wav")
        Path(path).write_bytes(_wav(seconds))
        return runners.Output(
            path, "wav", {"seconds": seconds}, {"seconds": seconds, "chars": len(params["text"])}
        )

    monkeypatch.setitem(runners.LOCAL, "image", local_image)
    monkeypatch.setitem(runners.LOCAL, "voice", local_voice)
    monkeypatch.setitem(runners.REMOTE, "image", remote_image)
    monkeypatch.setitem(runners.REMOTE, "voice", remote_voice)
    yield {"calls": calls, "state": state, "coordinator": coordinator, "card": card}
    gc.reset_for_tests(None)
    media_chat_tools.remember_server_loop(before)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)


REMOTE_IMAGE = {
    "provider_id": "prov-1",
    "model": "img-model",
    "price": {"usd": 0.04, "per": "image"},
}


def _settings(**kinds):
    gen_settings.save(gen_settings.GLOBAL, {"kinds": kinds})


def _hold_gpu(coordinator, seconds: float):
    """Another job holds the GPU for a while: a render a user asked for first, say."""
    r = coordinator.begin(gc.RENDER, "render the user asked for", need_mib = 1000)

    def later():
        time.sleep(seconds)
        coordinator.end(r)

    threading.Thread(target = later, daemon = True).start()
    return r


# --- settings ---------------------------------------------------------------------------------------


def test_the_defaults_are_local_only_and_zero_limits(project):
    conf = gen_settings.project_settings(PROJECT)
    assert all(conf["kinds"][k]["mode"] == "local_only" for k in gen_settings.KINDS)
    assert conf["limits"] == {"project_usd": 0.0, "month_usd": 0.0}
    assert all(conf["kinds"][k]["remote"] is None for k in gen_settings.KINDS)


def test_settings_are_checked_and_layered(project):
    with pytest.raises(gen_settings.SettingsError):
        gen_settings.save(gen_settings.GLOBAL, {"kinds": {"image": {"mode": "cheapest"}}})
    with pytest.raises(gen_settings.SettingsError):
        gen_settings.save(gen_settings.GLOBAL, {"limits": {"project_usd": -1}})
    with pytest.raises(gen_settings.SettingsError):
        gen_settings.save(
            gen_settings.GLOBAL, {"kinds": {"image": {"remote": {"provider_id": "p"}}}}
        )
    with pytest.raises(gen_settings.SettingsError):
        gen_settings.save(
            gen_settings.GLOBAL,
            {"kinds": {"image": {"remote": {**REMOTE_IMAGE, "price": {"usd": 1, "per": "token"}}}}},
        )
    # The month limit is the account's: a project cannot raise it for itself.
    with pytest.raises(gen_settings.SettingsError):
        gen_settings.save(PROJECT, {"limits": {"month_usd": 100}})
    gen_settings.save(
        gen_settings.GLOBAL,
        {
            "kinds": {"image": {"local_model": "unsloth/FLUX.2-klein-4B"}},
            "limits": {"month_usd": 5},
        },
    )
    gen_settings.save(
        PROJECT, {"kinds": {"image": {"mode": "local_then_remote"}}, "limits": {"project_usd": 1}}
    )
    conf = gen_settings.project_settings(PROJECT)
    assert conf["kinds"]["image"] == {
        "mode": "local_then_remote",
        "local_model": "unsloth/FLUX.2-klein-4B",
        "remote": None,
    }
    assert conf["limits"] == {"project_usd": 1.0, "month_usd": 5.0}
    assert gen_settings.account_settings()["kinds"]["image"]["mode"] == "local_only"


# --- the rules ----------------------------------------------------------------------------------------

LIMITS = {"project_usd": 1.0, "month_usd": 1.0}


def _decide(
    mode,
    *,
    busy,
    remote = REMOTE_IMAGE,
    model = "flux",
    limits = LIMITS,
    spent = 0.0,
    force_local = False,
):
    return rules.decide(
        kind = "image",
        kind_settings = {"mode": mode, "local_model": model, "remote": remote},
        limits = limits,
        gpu_busy = busy,
        spent_project = spent,
        spent_month = spent,
        units = {"images": 1},
        force_local = force_local,
    )


def test_local_only_never_goes_remote():
    for busy in (False, True):
        assert _decide("local_only", busy = busy).route == "local"
    assert _decide("local_only", busy = True, model = None).route == "refuse"


def test_local_then_remote_goes_remote_only_with_the_gpu_taken_and_under_the_limit():
    assert _decide("local_then_remote", busy = False).route == "local"
    going = _decide("local_then_remote", busy = True)
    assert going.route == "remote" and going.fallback_local and going.estimate.usd == 0.04
    over = _decide("local_then_remote", busy = True, spent = 0.97)
    assert over.route == "confirm" and "over its limit" in over.reason
    assert (
        _decide("local_then_remote", busy = True, limits = {"project_usd": 0, "month_usd": 0}).route
        == "confirm"
    )
    # No provider set: it waits for the GPU.
    assert _decide("local_then_remote", busy = True, remote = None).route == "local"
    # No local model: the provider, by the same limits.
    assert _decide("local_then_remote", busy = False, model = None).route == "remote"


def test_a_cost_ganjalf_cannot_work_out_always_asks():
    remote = {**REMOTE_IMAGE, "price": None}
    decision = _decide(
        "remote_first", busy = False, remote = remote, limits = {"project_usd": 1000, "month_usd": 1000}
    )
    assert decision.route == "confirm" and "not known" in decision.reason


def test_remote_first_and_forcing_local():
    assert _decide("remote_first", busy = False).route == "remote"
    assert _decide("remote_first", busy = False, spent = 1.0).route == "confirm"
    assert _decide("remote_first", busy = False, force_local = True).route == "local"
    assert _decide("remote_first", busy = False, remote = None).route == "local"


def test_voice_estimates_by_the_unit_the_provider_bills():
    units = rules.units_for("voice", {"text": "x" * 300})
    assert units == {"chars": 300, "seconds": 20.0}
    per_second = rules.remote_cost({"price": {"usd": 0.01, "per": "second"}}, units)
    assert per_second.usd == pytest.approx(0.2) and "estimated" in per_second.basis
    per_chars = rules.remote_cost({"price": {"usd": 0.015, "per": "1k_chars"}}, units)
    assert per_chars.usd == pytest.approx(0.0045)
    assert rules.remote_cost({"price": {"usd": 0.04, "per": "image"}}, units).usd is None


def test_local_estimates_come_from_earlier_runs():
    assert rules.local_estimate([])["seconds"] is None
    view = rules.local_estimate(
        [{"seconds": 10, "peak_mib": 5000}, {"seconds": 30, "peak_mib": 6000}, {"seconds": 12}]
    )
    assert view["seconds"] == 12 and view["peak_mib"] == 6000 and view["runs"] == 3


# --- generating ---------------------------------------------------------------------------------------


def test_a_local_image_is_generated_into_the_project_and_recorded(project, machine):
    _settings(image = {"local_model": "unsloth/FLUX.2-klein-4B"})
    result = service.generate(
        PROJECT, project, "image", {"prompt": "a lighthouse at dusk", "width": 1024}, by = "agent"
    )
    assert result["status"] == "done"
    asset = result["asset"]
    assert asset["path"].startswith("assets/generated/images/") and asset["origin"] == "generated"
    assert Path(project, asset["path"]).read_bytes() == PNG
    gen = asset["generation"]
    assert (
        gen["route"] == "local" and gen["model"] == "unsloth/FLUX.2-klein-4B" and gen["usd"] == 0.0
    )
    assert (
        gen["params"] == {"prompt": "a lighthouse at dusk", "width": 1024} and gen["by"] == "agent"
    )
    doc, _, _ = layout.read(project)
    assert [a["id"] for a in doc["assets"]] == [asset["id"]]
    assert doc["assets"][0]["generation"]["ledger"] == gen["ledger"]
    # It ran inside its own GPU reservation, which is over now.
    assert machine["calls"][0][:4] == ("local", "image", "unsloth/FLUX.2-klein-4B", True)
    recent = machine["coordinator"].status()["recent"][0]
    assert (
        recent["kind"] == gc.GENERATION
        and recent["project"] == PROJECT
        and recent["state"] == "done"
    )
    ledger = creative_db.generations(project_id = PROJECT)
    assert ledger[0]["route"] == "local" and ledger[0]["asset_path"] == asset["path"]
    # The next estimate knows how long it took.
    assert service.estimate(PROJECT, "image", {"prompt": "x"})["local"]["runs"] == 1


def test_local_only_waits_for_the_gpu_and_never_goes_remote(project, machine):
    _settings(image = {"mode": "local_only", "local_model": "flux", "remote": REMOTE_IMAGE})
    gen_settings.save(gen_settings.GLOBAL, {"limits": {"project_usd": 10, "month_usd": 10}})
    held = _hold_gpu(machine["coordinator"], 1.5)
    result = service.generate(PROJECT, project, "image", {"prompt": "x"})
    assert result["status"] == "done" and result["asset"]["generation"]["route"] == "local"
    assert [c[0] for c in machine["calls"]] == ["local"]
    assert machine["calls"][0][4] >= 0  # ran
    assert held.ended_at is not None and result["asset"]["generation"]["waited_seconds"] >= 1.0


def test_with_the_gpu_taken_it_goes_remote_under_the_limit_and_records_the_cost(project, machine):
    _settings(image = {"mode": "local_then_remote", "local_model": "flux", "remote": REMOTE_IMAGE})
    gen_settings.save(gen_settings.GLOBAL, {"limits": {"project_usd": 1, "month_usd": 1}})
    _hold_gpu(machine["coordinator"], 2.0)
    result = service.generate(PROJECT, project, "image", {"prompt": "x"})
    gen = result["asset"]["generation"]
    assert gen["route"] == "remote" and gen["provider"] == "prov-1" and gen["model"] == "img-model"
    assert gen["usd"] == pytest.approx(0.04) and gen["usd_source"] == "configured_price"
    # A remote generation does not take the GPU.
    assert machine["calls"] == [machine["calls"][0]] and machine["calls"][0][:4] == (
        "remote",
        "image",
        "prov-1/img-model",
        False,
    )
    assert creative_db.spent_usd(project_id = PROJECT) == pytest.approx(0.04)
    assert creative_db.spent_usd(month = service.month_now()) == pytest.approx(0.04)


def test_over_the_limit_it_asks_and_only_the_user_approves(project, machine):
    _settings(image = {"mode": "local_then_remote", "local_model": "flux", "remote": REMOTE_IMAGE})
    held = _hold_gpu(machine["coordinator"], 30)
    try:
        asked = service.generate(PROJECT, project, "image", {"prompt": "x"})
    finally:
        machine["coordinator"].end(held)
    assert asked["status"] == "needs_confirmation" and asked["estimate"]["usd"] == pytest.approx(
        0.04
    )
    assert asked["local_alternative"] and machine["calls"] == []
    cid = asked["confirmation"]
    # Not approved yet: nothing runs.
    with pytest.raises(service.GenerationError, match = "not approved"):
        service.generate(PROJECT, project, "image", {"prompt": "x"}, confirmation = cid)
    service.decide_confirmation(PROJECT, cid, True)
    # The approval is for exactly this request.
    with pytest.raises(service.GenerationError, match = "different request"):
        service.generate(PROJECT, project, "image", {"prompt": "y"}, confirmation = cid)
    done = service.generate(PROJECT, project, "image", {"prompt": "x"}, confirmation = cid)
    gen = done["asset"]["generation"]
    assert (
        gen["route"] == "remote"
        and gen["confirmation"] == cid
        and gen["usd"] == pytest.approx(0.04)
    )
    with pytest.raises(service.GenerationError, match = "used"):
        service.generate(PROJECT, project, "image", {"prompt": "x"}, confirmation = cid)
    # The approved spend is counted: the next one asks again.
    assert creative_db.spent_usd(project_id = PROJECT) == pytest.approx(0.04)


def test_a_declined_cost_is_never_spent(project, machine):
    _settings(image = {"mode": "remote_first", "remote": REMOTE_IMAGE})
    asked = service.generate(PROJECT, project, "image", {"prompt": "x"})
    service.decide_confirmation(PROJECT, asked["confirmation"], False)
    with pytest.raises(service.GenerationError, match = "declined"):
        service.generate(
            PROJECT, project, "image", {"prompt": "x"}, confirmation = asked["confirmation"]
        )
    assert machine["calls"] == []


def test_with_the_network_off_the_project_goes_on_locally(project, machine):
    _settings(image = {"mode": "remote_first", "local_model": "flux", "remote": REMOTE_IMAGE})
    gen_settings.save(gen_settings.GLOBAL, {"limits": {"project_usd": 1, "month_usd": 1}})
    machine["state"]["offline"] = True
    result = service.generate(PROJECT, project, "image", {"prompt": "x"})
    assert result["status"] == "done" and result["asset"]["generation"]["route"] == "local"
    assert [c[0] for c in machine["calls"]] == ["remote", "local"]
    assert "could not be reached" in result["notes"][0]
    assert creative_db.spent_usd(project_id = PROJECT) == 0
    # Without a local model there is nothing to fall back on: it says so, and costs nothing.
    _settings(image = {"local_model": None})
    failed = service.generate(PROJECT, project, "image", {"prompt": "x"})
    assert failed["status"] == "failed" and "could not be reached" in failed["reason"]


def test_the_recorded_cost_is_the_providers_price_for_what_it_made(project, machine):
    remote = {"provider_id": "prov-1", "model": "tts", "price": {"usd": 0.01, "per": "second"}}
    _settings(voice = {"mode": "remote_first", "remote": remote})
    gen_settings.save(gen_settings.GLOBAL, {"limits": {"project_usd": 1, "month_usd": 1}})
    machine["state"]["remote_seconds"] = 4.5
    result = service.generate(
        PROJECT, project, "voice", {"text": "Benvenuti a bordo", "voice": "alloy"}
    )
    gen = result["asset"]["generation"]
    assert gen["route"] == "remote" and gen["usd"] == pytest.approx(0.045)
    assert "4.5 s" in gen["usd_basis"] and "estimated" not in gen["usd_basis"]
    assert (
        result["asset"]["path"].startswith("assets/generated/voice/")
        and result["asset"]["kind"] == "audio"
    )
    assert creative_db.generations(project_id = PROJECT)[0]["usd"] == pytest.approx(0.045)


def test_a_local_voice_line_runs_in_the_gpu_queue(project, machine):
    _settings(voice = {"local_model": "Chatterbox-GGUF"})
    result = service.generate(PROJECT, project, "voice", {"text": "Ciao", "language": "it"})
    assert result["status"] == "done" and result["asset"]["generation"]["output"] == {
        "seconds": 2.0
    }
    assert machine["calls"][0][:4] == ("local", "voice", "Chatterbox-GGUF", True)


def test_bad_requests_are_refused_before_anything_runs(project, machine):
    for kind, params in (
        ("hologram", {"prompt": "x"}),
        ("image", {}),
        ("image", {"prompt": "x", "width": 100}),
        ("image", {"prompt": "x", "steps": 4}),
        ("voice", {"text": ""}),
    ):
        with pytest.raises(service.GenerationError):
            service.generate(PROJECT, project, kind, params)
    assert service.generate(PROJECT, project, "image", {"prompt": "x"})["status"] == "refused"
    assert machine["calls"] == []


# --- the agent's tool --------------------------------------------------------------------------------


def test_the_tool_tells_the_agent_to_ask_the_user(project, machine):
    _settings(image = {"mode": "remote_first", "remote": REMOTE_IMAGE})
    text = service.tool({"kind": "image", "params": {"prompt": "x"}}, project)
    assert (
        text.startswith("Not generated: the user must approve") and "approve it in the app" in text
    )
    # The tool has no way to approve: only confirmation ids the user approved run.
    assert "approve" not in service.TOOL["function"]["parameters"]["properties"]
    pending = creative_db.confirmations(project_id = PROJECT, state = "pending")
    assert len(pending) == 1 and machine["calls"] == []
    done = service.tool({"kind": "image", "params": {"prompt": "x"}, "local": True}, project)
    assert done.startswith("Error: not generated: no local model")
    estimate = json.loads(
        service.tool(
            {"kind": "image", "params": {"prompt": "x"}, "estimate_only": True}, project
        ).split("\n", 1)[0]
    )
    assert estimate["status"] == "estimate" and estimate["route"] == "confirm"


def test_the_tool_is_offered_in_creative_projects_only(project, tmp_path):
    from core.plugins import agent_toolset

    names = [
        t["function"]["name"] for t in agent_toolset.creative_tools({"id": "builder"}, project)
    ]
    assert "creative_generate" in names
    assert agent_toolset.creative_tools({"id": "builder"}, str(tmp_path)) == []
    assert service.tool({"kind": "image", "params": {"prompt": "x"}}, str(tmp_path)).startswith(
        "Error:"
    )


def test_creative_generate_asks_in_ask_and_auto_modes():
    from state.tool_policy import needs_tool_confirmation
    for mode in ("ask", "auto"):
        assert needs_tool_confirmation(
            confirm_tool_calls = True,
            bypass_permissions = False,
            permission_mode = mode,
            name = "creative_generate",
            arguments = {"kind": "image", "params": {"prompt": "x"}},
        )


# --- over HTTP ----------------------------------------------------------------------------------------


@pytest.fixture
def http(project, monkeypatch):
    monkeypatch.setattr(creative_routes, "_workdir", lambda project_id: project)
    app = FastAPI()
    app.include_router(creative_routes.router, prefix = "/api/creative")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    yield TestClient(app), app


def test_settings_and_approvals_come_from_the_app_only(http, machine, monkeypatch):
    client, app = http
    from storage import providers_db

    monkeypatch.setattr(
        providers_db, "get_provider", lambda pid: {"id": pid} if pid == "prov-1" else None
    )
    base = f"/api/creative/projects/{PROJECT}/generation"
    read = client.get(f"{base}/settings").json()
    assert read["settings"]["limits"] == {"project_usd": 0.0, "month_usd": 0.0}
    missing = client.put(
        f"{base}/settings",
        json = {"kinds": {"image": {"remote": {"provider_id": "nope", "model": "m"}}}},
    )
    assert missing.status_code == 422
    ok = client.put(
        f"{base}/settings",
        json = {"kinds": {"image": {"mode": "remote_first", "remote": REMOTE_IMAGE}}},
    )
    assert (
        ok.status_code == 200 and ok.json()["settings"]["kinds"]["image"]["mode"] == "remote_first"
    )
    asked = client.post(f"{base}/run", json = {"kind": "image", "params": {"prompt": "x"}}).json()
    assert asked["status"] == "needs_confirmation"
    cid = asked["confirmation"]
    listed = client.get(f"{base}/confirmations?state=pending").json()["confirmations"]
    assert [c["id"] for c in listed] == [cid]
    # An API key can neither approve a cost nor change the settings or the limits.
    app.dependency_overrides[authenticated_via_api_key] = lambda: True
    assert client.post(f"{base}/confirmations/{cid}", json = {"approve": True}).status_code == 403
    assert client.put(f"{base}/settings", json = {"limits": {"project_usd": 100}}).status_code == 403
    assert (
        client.put(
            "/api/creative/generation/settings", json = {"limits": {"month_usd": 100}}
        ).status_code
        == 403
    )
    assert (
        client.post(f"{base}/run", json = {"kind": "image", "params": {"prompt": "x"}}).status_code
        == 403
    )
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    assert creative_db.confirmations(project_id = PROJECT)[0]["state"] == "pending"
    approved = client.post(f"{base}/confirmations/{cid}", json = {"approve": True})
    assert approved.status_code == 200 and approved.json()["confirmation"]["state"] == "approved"
    assert client.post(f"{base}/confirmations/{cid}", json = {"approve": False}).status_code == 409
    done = client.post(
        f"{base}/run", json = {"kind": "image", "params": {"prompt": "x"}, "confirmation": cid}
    ).json()
    assert done["status"] == "done" and done["asset"]["generation"]["usd"] == pytest.approx(0.04)
    spending = client.get("/api/creative/generation/spending").json()
    assert (
        spending["spent_month_usd"] == pytest.approx(0.04)
        and spending["recent"][0]["route"] == "remote"
    )
    assert client.put(f"{base}/settings", json = {"limits": {"month_usd": 5}}).status_code == 422


# --- the real runners' own helpers ------------------------------------------------------------------


def test_an_unreachable_provider_is_told_apart_from_a_refusal():
    import httpx
    from fastapi import HTTPException

    try:
        try:
            raise httpx.ConnectError("no route to host")
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code = 502, detail = "Could not reach the image endpoint."
            ) from exc
    except HTTPException as wrapped:
        assert runners._network_failure(wrapped)
    request = httpx.Request("POST", "https://example.invalid")
    try:
        try:
            raise httpx.HTTPStatusError(
                "bad", request = request, response = httpx.Response(400, request = request)
            )
        except httpx.HTTPStatusError as exc:
            raise HTTPException(status_code = 502, detail = "endpoint returned HTTP 400") from exc
    except HTTPException as wrapped:
        assert not runners._network_failure(wrapped)


def test_audio_length_is_read_from_the_wav():
    assert runners._wav_seconds(_wav(1.25)) == pytest.approx(1.25)
    assert runners._wav_seconds(b"not a wav") is None


def test_the_agents_tool_is_not_held_back_by_its_own_chat_turn(project, machine, monkeypatch):
    """The chat turn that calls creative_generate waits for it: the queue does not wait for that turn
    to end (it never would), and the tool returns once the chat it unloaded is back."""
    card = machine["card"]
    models = Models(card, chat = 7400)
    models.busy_now.add("chat")
    models.turns = lambda: 1
    queue = gc.Coordinator(meter = card, residents = models)
    gc.reset_for_tests(queue)
    restore = models.restore

    def slow_restore(saved, account):
        time.sleep(1.0)
        return restore(saved, account)

    models.restore = slow_restore

    async def local_image(params, model, ctx):
        # The image model's load unloads the chat, as the arbiter does inside a reservation.
        queue.note_chat_displaced(models.evict("chat"), "chat: Qwen")
        path = os.path.join(ctx.scratch, "out.png")
        Path(path).write_bytes(PNG)
        return runners.Output(path, "png", {}, {"images": 1})

    monkeypatch.setitem(runners.LOCAL, "image", local_image)
    _settings(image = {"local_model": "flux"})
    text = service.tool({"kind": "image", "params": {"prompt": "x"}}, project)
    assert text.startswith("Generated assets/generated/images/")
    # Live, the tool returned while Qwen was still loading back and the turn's next round failed
    # ("Invalid port: 'None'"): it returns once the chat is back.
    assert models.log == [("unload", "chat"), ("reload", "chat")] and not queue.chat_out()


def test_every_name_the_real_runners_import_exists():
    """The runners import lazily, so a wrong name only fails at the first real generation (it did on
    the first live voice test: the audio routes are a part of routes.inference, not a module)."""
    import ast
    import importlib

    tree = ast.parse(Path(runners.__file__).read_text(encoding = "utf-8"))
    checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            module = importlib.import_module(node.module)
            for alias in node.names:
                if not hasattr(module, alias.name):
                    importlib.import_module(f"{node.module}.{alias.name}")  # a submodule
                checked += 1
    assert checked >= 15


def test_a_runner_bug_is_reported_not_raised(project, machine, monkeypatch):
    async def broken(params, model, ctx):
        raise NameError("name 'Optional' is not defined")

    monkeypatch.setitem(runners.LOCAL, "voice", broken)
    _settings(voice = {"local_model": "tts"})
    result = service.generate(PROJECT, project, "voice", {"text": "Ciao"})
    assert result["status"] == "failed" and "NameError" in result["reason"]
    assert gc.get().idle()


def test_the_voice_runner_unloads_the_voice_model_before_loading_the_chat_back(
    tmp_path, monkeypatch
):
    """Live, Chatterbox (an audio.cpp model) stayed in the chat slot and Qwen was not loaded back: a
    reload-only request finds a model loaded and loads nothing. The voice model is unloaded first."""
    from core.inference import chat_media_swap, gpu_arbiter, llama_keepwarm
    from fastapi.responses import Response
    import routes.inference as inference

    log: list = []

    class Chat:
        def __init__(self, subject):
            pass

        async def snapshot(self):
            return "qwen"

        async def save_kv(self, snap, should_abort):
            log.append("save kv")
            return {"kv": 1}

        async def is_resident(self, snap):
            return False

        async def reload(self, snap, kv):
            log.append(("reload", snap, kv))

        async def discard_kv(self, kv):
            log.append("discard")

    async def speech(body, request, subject):
        log.append(("speech", body.model, body.voice))
        return Response(content = _wav(1.5), media_type = "audio/wav")

    monkeypatch.setattr(chat_media_swap, "StudioChat", Chat)
    monkeypatch.setattr(inference, "openai_audio_speech", speech)
    monkeypatch.setattr(
        inference, "allow_model_switch_for_request", lambda scope: log.append("allow switch")
    )
    monkeypatch.setattr(llama_keepwarm, "end_in_process_request", lambda scope, answered: None)
    monkeypatch.setattr(
        gpu_arbiter, "evict_resident", lambda owner: log.append(("unload", owner)) or True
    )
    monkeypatch.setattr(gpu_arbiter, "empty_slot", gpu_arbiter.evict_resident)
    ctx = runners.Context(subject = "unsloth", scratch = str(tmp_path))
    output = asyncio.run(runners.local_voice({"text": "Ciao", "voice": "v1"}, "chatterbox", ctx))
    assert output.meta == {"seconds": 1.5} and ctx.notes == []
    assert log == [
        "save kv",
        "allow switch",
        ("speech", "chatterbox", "v1"),
        ("unload", "chat"),
        ("reload", "qwen", {"kv": 1}),
    ]


def test_three_voice_lines_of_a_message_load_each_model_once(tmp_path, monkeypatch):
    """Live, three lines loaded the voice model three times and the chat model three times."""
    from types import SimpleNamespace

    from core.inference import chat_media_swap, gpu_arbiter, gpu_coordinator, llama_keepwarm
    from fastapi.responses import Response
    import routes.inference as inference

    log: list = []
    slot = {"model": "qwen"}

    class Chat:
        def __init__(self, subject):
            pass

        async def snapshot(self):
            return SimpleNamespace(model = "qwen") if slot["model"] == "qwen" else None

        async def save_kv(self, snap, should_abort):
            return {"kv": 1}

        async def is_resident(self, snap):
            return slot["model"] == "qwen"

    async def speech(body, request, subject):
        if slot["model"] != body.model:
            log.append(f"load {body.model}")
            slot["model"] = body.model
        return Response(content = _wav(1.5), media_type = "audio/wav")

    def evict(owner):
        log.append(f"unload {slot['model']}")
        slot["model"] = None
        return True

    class Residents:
        def evict_left(self, owner):
            evict(owner)

        def restore(self, saved, account):
            snap, kv = saved
            assert slot["model"] is None and kv == {"kv": 1}
            log.append(f"load {snap.model}")
            slot["model"] = snap.model
            return True

        def present(self):
            return []

        def busy(self, owner):
            return False

    meter = SimpleNamespace(read = lambda: None)
    coordinator = gpu_coordinator.Coordinator(meter = meter, residents = Residents())
    gpu_coordinator.reset_for_tests(coordinator)
    monkeypatch.setattr(chat_media_swap, "StudioChat", Chat)
    monkeypatch.setattr(inference, "openai_audio_speech", speech)
    monkeypatch.setattr(inference, "allow_model_switch_for_request", lambda scope: None)
    monkeypatch.setattr(llama_keepwarm, "end_in_process_request", lambda scope, answered: None)
    monkeypatch.setattr(gpu_arbiter, "evict_resident", evict)
    monkeypatch.setattr(gpu_arbiter, "empty_slot", evict)
    monkeypatch.setattr(runners, "_require_only_this_turn", lambda: None)
    message = object()
    try:
        for left in (2, 1, 0):
            coordinator.more_to_come(message, left)
            r = coordinator.begin(gpu_coordinator.GENERATION, "line", displaces_chat = True)
            ctx = runners.Context(subject = "unsloth", scratch = str(tmp_path), in_turn = True)
            asyncio.run(runners.local_voice({"text": "Ciao", "voice": "v1"}, "voice", ctx))
            coordinator.end(r)
        coordinator.no_more(message)
        deadline = time.monotonic() + 10
        while coordinator.chat_out() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert log == ["unload qwen", "load voice", "unload voice", "load qwen"]
    finally:
        gpu_coordinator.reset_for_tests(None)


@pytest.mark.parametrize("in_turn", [False, True])
def test_a_cloning_voice_model_names_the_saved_voices(tmp_path, monkeypatch, in_turn):
    """Without a voice the agent is told which exist and to ask, never to pick one."""
    from fastapi import HTTPException

    from core.inference import audio_voices
    import routes.inference as inference

    async def speech(body, request, subject):
        raise HTTPException(status_code = 400, detail = "X speaks in a voice cloned from a recording.")

    async def slot(ctx, run, *model, **stays):
        return await run(None)

    monkeypatch.setattr(inference, "openai_audio_speech", speech)
    monkeypatch.setattr(runners, "_in_chat_slot", slot)
    monkeypatch.setattr(audio_voices, "list_voices", lambda: [{"id": "v1", "name": "Mia"}])
    ctx = runners.Context(subject = "unsloth", scratch = str(tmp_path), in_turn = in_turn)
    with pytest.raises(runners.RunnerError) as failed:
        asyncio.run(runners.local_voice({"text": "Ciao"}, "chatterbox", ctx))
    assert "Saved voices: 'saved:Mia'." in str(failed.value)
    assert ("Ask the user" in str(failed.value)) is in_turn


@pytest.mark.parametrize("downloaded", [True, False])
def test_a_ready_voice_needs_no_recording(tmp_path, monkeypatch, downloaded):
    """'ready:F1' is a voice of Supertonic, whatever model the project speaks with, and nobody's."""
    from storage import creative_db

    monkeypatch.setattr(runners, "audio_model_downloaded", lambda model: downloaded)
    params = service.clean_params("voice", {"text": "Ciao", "language": "it", "voice": "ready:F1"})
    conf, decision, _units = service._situation(PROJECT, "voice", params, force_local = False)
    assert conf["kinds"]["voice"]["local_model"] == runners.READY_VOICE_MODEL
    assert decision.route == "local"
    assert not creative_db.is_saved_voice("ready:F1")
    if downloaded:
        assert runners._resolve_ready_voice(params) == {**params, "voice": "F1"}
        assert service._default_model("voice", {"text": "Ciao"}) == runners.READY_VOICE_MODEL
        with pytest.raises(runners.RunnerError, match = "ready:M5"):
            runners._resolve_ready_voice({**params, "voice": "ready:Anna"})
    else:
        assert service._default_model("voice", {"text": "Ciao"}) is None
        with pytest.raises(runners.RunnerError, match = "download Supertonic 3"):
            runners._resolve_ready_voice(params)
    assert runners._resolve_ready_voice({"voice": "saved:Mia"}) == {"voice": "saved:Mia"}


def test_the_generation_routes_are_the_owners_alone(http, monkeypatch):
    """Another account gets 403 on every generation route, before the project id is read."""
    client, _app = http
    monkeypatch.setattr(creative_routes, "is_owner_context", lambda: False)
    base = f"/api/creative/projects/{PROJECT}/generation"
    body = {"kind": "image", "params": {"prompt": "x"}}
    for method, path, payload in (
        ("get", f"{base}/settings", None),
        ("put", f"{base}/settings", {"limits": {"project_usd": 5}}),
        ("post", f"{base}/estimate", body),
        ("post", f"{base}/run", body),
        ("get", f"{base}/confirmations", None),
        ("post", f"{base}/confirmations/any", {"approve": True}),
        ("get", "/api/creative/generation/settings", None),
        ("put", "/api/creative/generation/settings", {"limits": {"month_usd": 5}}),
        ("get", "/api/creative/generation/spending", None),
    ):
        response = getattr(client, method)(
            path, **({"json": payload} if payload is not None else {})
        )
        assert response.status_code == 403, (method, path, response.status_code)
    assert gen_settings.project_settings(PROJECT)["limits"] == {
        "project_usd": 0.0,
        "month_usd": 0.0,
    }


# --- music ------------------------------------------------------------------------------------------


def test_a_song_is_generated_alone_with_the_default_music_model(project, machine, monkeypatch):
    """A request for just a song: no brief, storyboard or chosen model is needed."""
    seen: list = []

    async def local_music(params, model, ctx):
        seen.append((params, model, gc.holding() is not None))
        path = os.path.join(ctx.scratch, "out.wav")
        Path(path).write_bytes(_wav(12.0))
        return runners.Output(path, "wav", {"seconds": 12.0, "seed": 3}, {"seconds": 12.0})

    monkeypatch.setitem(runners.LOCAL, "music", local_music)
    result = service.generate(
        PROJECT,
        project,
        "music",
        {"prompt": " lo-fi piano ", "instrumental": True, "duration_seconds": 12},
    )
    assert result["status"] == "done", result
    assert seen == [
        (
            {"prompt": "lo-fi piano", "instrumental": True, "duration_seconds": 12.0},
            service.DEFAULT_MUSIC_MODEL,
            True,
        )
    ]
    asset = result["asset"]
    assert asset["kind"] == "audio" and asset["path"].startswith("assets/generated/music/")
    assert (Path(project) / asset["path"]).is_file()
    assert creative_db.generations(kind = "music")[0]["model"] == service.DEFAULT_MUSIC_MODEL
    # Known by its bytes from now on: it can be mixed with another sound (creative_app audio.mix).
    from core.creative.pipeline import approvals

    assert approvals.is_own_music(project, asset["sha256"])
    assert not approvals.is_own_music(project, "0" * 64)


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"prompt": "x", "duration_seconds": 2},
        {"prompt": "x", "duration_seconds": True},
        {"prompt": "x", "instrumental": "yes"},
        {"prompt": "x", "lyrics": 4},
        {"prompt": "x", "seed": -1},
        {"prompt": "x", "text": "no"},
    ],
)
def test_bad_music_requests_are_refused(params):
    with pytest.raises(service.GenerationError):
        service.clean_params("music", params)


@pytest.mark.parametrize("stop", [False, True])
def test_the_music_runner_runs_the_audio_page_and_loads_the_chat_back(tmp_path, monkeypatch, stop):
    from fastapi import HTTPException

    from core.inference import audio_gallery, chat_media_swap, gpu_arbiter, llama_keepwarm
    from models.inference import AudioRunResponse
    import routes.inference as inference

    log: list = []
    cancelled = threading.Event()
    clip_file = tmp_path / "clip.wav"
    clip_file.write_bytes(_wav(3.0))

    class Chat:
        def __init__(self, subject):
            pass

        async def snapshot(self):
            return "qwen"

        async def save_kv(self, snap, should_abort):
            return None

        async def is_resident(self, snap):
            return False

        async def reload(self, snap, kv):
            log.append(("reload", snap))

        async def discard_kv(self, kv):
            pass

    async def dispatch(body, request, subject):
        log.append((body.workflow, body.mode, body.model, body.text, body.duration_s))
        if stop:
            for _ in range(100):
                if cancelled.is_set():
                    raise HTTPException(status_code = 499, detail = "Audio generation cancelled")
                await asyncio.sleep(0.05)
        return AudioRunResponse(
            clips = [
                {
                    "id": "a1",
                    "url": "/x",
                    "sample_rate": 8000,
                    "duration_s": 3.0,
                    "workflow": "music",
                    "seed": 9,
                }
            ],
            model = "ace",
            warnings = ["shortened"],
        )

    monkeypatch.setattr(chat_media_swap, "StudioChat", Chat)
    monkeypatch.setattr(inference, "_dispatch_audio_run", dispatch)
    monkeypatch.setattr(inference, "_cancel_by_cancel_id_or_stash", lambda key: cancelled.set())
    monkeypatch.setattr(inference, "allow_model_switch_for_request", lambda scope: None)
    monkeypatch.setattr(llama_keepwarm, "end_in_process_request", lambda scope, answered: None)
    monkeypatch.setattr(gpu_arbiter, "evict_resident", lambda owner: True)
    monkeypatch.setattr(gpu_arbiter, "empty_slot", lambda owner: None)
    monkeypatch.setattr(audio_gallery, "audio_path", lambda clip_id: clip_file)
    ctx = runners.Context(subject = "unsloth", scratch = str(tmp_path))
    params = {"prompt": "drums", "duration_seconds": 30.0}
    if stop:
        ctx.cancel.set()
        with pytest.raises(runners.RunnerError, match = "stopped"):
            asyncio.run(runners.local_music(params, "ace", ctx))
    else:
        output = asyncio.run(runners.local_music(params, "ace", ctx))
        assert output.meta == {"seconds": 3.0, "seed": 9} and ctx.notes == ["shortened"]
        assert Path(output.path).read_bytes() == clip_file.read_bytes()
    assert log == [("music", "song", "ace", "drums", 30.0), ("reload", "qwen")]


@pytest.mark.parametrize("others", [0, 1])
def test_inside_a_chat_turn_the_chat_model_makes_room_first(tmp_path, monkeypatch, others):
    """A load over a resident chat model is refused while the asking turn counts as generating."""
    from core.inference import chat_media_swap, gpu_arbiter, llama_keepwarm
    import routes.inference as inference
    from state import active_generations

    log: list = []

    class Chat:
        def __init__(self, subject):
            pass

        async def snapshot(self):
            return "qwen"

        async def save_kv(self, snap, should_abort):
            log.append("save kv")

        async def is_resident(self, snap):
            return False

        async def reload(self, snap, kv):
            log.append(("reload", snap))

        async def discard_kv(self, kv):
            pass

    async def run(request):
        log.append("run")
        return "done"

    monkeypatch.setattr(chat_media_swap, "StudioChat", Chat)
    monkeypatch.setattr(chat_media_swap, "_credential_can_swap", lambda account: True)
    monkeypatch.setattr(active_generations, "count", lambda *a, **k: 1 + others)
    monkeypatch.setattr(inference, "allow_model_switch_for_request", lambda scope: None)
    monkeypatch.setattr(llama_keepwarm, "end_in_process_request", lambda scope, answered: None)
    monkeypatch.setattr(
        gpu_arbiter, "evict_resident", lambda owner: log.append(("unload", owner)) or True
    )
    monkeypatch.setattr(gpu_arbiter, "empty_slot", gpu_arbiter.evict_resident)
    ctx = runners.Context(subject = "unsloth", scratch = str(tmp_path), in_turn = True)
    if others:
        with pytest.raises(runners.RunnerError, match = "another chat is generating"):
            asyncio.run(runners._in_chat_slot(ctx, run))
        assert log == []
    else:
        assert asyncio.run(runners._in_chat_slot(ctx, run)) == "done"
        assert log == [
            "save kv",
            ("unload", "chat"),
            "run",
            ("unload", "chat"),
            ("reload", "qwen"),
        ]


def test_a_music_model_that_is_not_downloaded_is_said_before_anything_unloads(
    tmp_path, monkeypatch
):
    from core.inference import chat_media_swap

    class Chat:
        def __init__(self, subject):
            raise AssertionError("the chat model is left alone")

    monkeypatch.setattr(chat_media_swap, "StudioChat", Chat)
    monkeypatch.setattr(runners, "audio_model_downloaded", lambda model: False)
    ctx = runners.Context(subject = "unsloth", scratch = str(tmp_path))
    with pytest.raises(runners.RunnerError, match = "not downloaded"):
        asyncio.run(runners.local_music({"prompt": "x"}, service.DEFAULT_MUSIC_MODEL, ctx))


# --- video ------------------------------------------------------------------------------------------


def test_a_clip_alone_uses_the_first_video_model_on_this_machine(project, machine, monkeypatch):
    """No picture, storyboard or chosen model: the small downloaded video model renders it."""
    from core.inference import media_model_index

    seen: list = []

    async def local_video(params, model, ctx):
        seen.append((params, model))
        path = os.path.join(ctx.scratch, "out.mp4")
        Path(path).write_bytes(b"\x00\x00\x00\x18ftypmp42")
        return runners.Output(path, "mp4", {"seconds": 3.0}, {"seconds": 3.0})

    monkeypatch.setitem(runners.LOCAL, "video", local_video)
    monkeypatch.setattr(
        media_model_index,
        "resolve_local_media_model",
        lambda name, task = None: object() if name == service.VIDEO_MODELS[1] else None,
    )
    result = service.generate(PROJECT, project, "video", {"prompt": "a kite", "seconds": 3})
    assert result["status"] == "done", result
    assert seen == [({"prompt": "a kite", "seconds": 3.0}, service.VIDEO_MODELS[1])]
    asset = result["asset"]
    assert asset["kind"] == "video" and asset["path"].startswith("assets/generated/video/")


def test_a_clip_with_no_video_model_is_refused(project, machine, monkeypatch):
    from core.inference import media_model_index

    monkeypatch.setattr(media_model_index, "resolve_local_media_model", lambda *a, **k: None)
    result = service.generate(PROJECT, project, "video", {"prompt": "a kite"})
    assert result["status"] == "refused" and "video" in result["reason"]


@pytest.mark.parametrize(
    "params",
    [
        {"prompt": "x", "seconds": 90},
        {"prompt": "x", "width": 640},
        {"prompt": "x", "width": 64, "height": 64},
        {"prompt": "x", "frames": 3},
    ],
)
def test_bad_video_requests_are_refused(params):
    with pytest.raises(service.GenerationError):
        service.clean_params("video", params)


@pytest.mark.parametrize("stop", [False, True])
def test_the_video_runner_loads_renders_and_unloads(tmp_path, monkeypatch, stop):
    from types import SimpleNamespace

    from core.inference import (
        media_auto_switch,
        media_keepwarm,
        media_model_index,
        media_switch_backends,
        video,
        video_gallery,
    )
    import routes.video as video_routes

    log: list = []
    state = {"loaded": False, "cancelled": False}
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"movie")

    class Backend:
        def status(self):
            return {"loaded": state["loaded"], "repo_id": "wan"}

        def load_progress(self):
            return {"phase": "ready"}

        def unload(self):
            state["loaded"] = False
            log.append("unload")

        def loading_repo_ids(self):
            return ()

        def cancel_generate(self, **kwargs):
            state["cancelled"] = True

    backend = Backend()

    async def start_load(owner, pick, subject):
        state["loaded"] = True
        log.append("load")

    async def create(body, reference, subject, token):
        log.append(("create", body.prompt, body.seconds, body.size))
        return SimpleNamespace(id = "video_1")

    def lookup(video_id):
        if stop and not state["cancelled"]:
            return SimpleNamespace(status = "in_progress", error = None)
        if stop:
            return None
        return SimpleNamespace(status = "completed", seconds = "2", size = "832x480", error = None)

    async def begin(owner):
        pass

    monkeypatch.setattr(media_auto_switch, "_resolve_pick", lambda owner, name, task: "pick")
    monkeypatch.setattr(media_auto_switch, "_start_load", start_load)
    monkeypatch.setattr(
        media_model_index, "resident_is_pick", lambda status, name, pick: status["loaded"]
    )
    monkeypatch.setattr(media_switch_backends, "backend_for", lambda owner: backend)
    monkeypatch.setattr(video, "get_video_backend", lambda: backend)
    monkeypatch.setattr(media_keepwarm, "begin_request", begin)
    monkeypatch.setattr(media_keepwarm, "end_request", lambda owner, counted: None)
    monkeypatch.setattr(video_routes, "_create_openai_video", create)
    monkeypatch.setattr(video_routes, "_lookup_video", lookup)
    monkeypatch.setattr(video_gallery, "owned_video_path", lambda video_id: clip)
    ctx = runners.Context(subject = "unsloth", scratch = str(tmp_path))
    params = {"prompt": "a kite", "seconds": 2.0, "width": 832, "height": 480}
    if stop:
        real_create = create

        async def create_then_stop(*args):
            job = await real_create(*args)
            ctx.cancel.set()
            return job

        monkeypatch.setattr(video_routes, "_create_openai_video", create_then_stop)
        with pytest.raises(runners.RunnerError, match = "stopped"):
            asyncio.run(runners.local_video(params, "wan", ctx))
        assert state["cancelled"]
    else:
        output = asyncio.run(runners.local_video(params, "wan", ctx))
        assert output.meta == {"seconds": 2.0, "size": "832x480"}
        assert Path(output.path).read_bytes() == b"movie"
    assert log == ["load", ("create", "a kite", "2", "832x480"), "unload"]


def test_a_downloaded_audio_model_is_found_in_the_hugging_face_cache(hub):  # noqa: F811
    """Live, ACE-Step was downloaded and listed, and Creative Studio still said it was not."""
    assert not runners.audio_model_downloaded(service.DEFAULT_MUSIC_MODEL)
    _add_snapshot(
        hub,
        "b" * 40,
        {"ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-q8_0.gguf": "ace_step"},
        main = True,
    )
    from core.inference import audio_cpp_models

    audio_cpp_models.forget()
    assert runners.audio_model_downloaded(service.DEFAULT_MUSIC_MODEL)
    assert service._default_model("music", {}) == service.DEFAULT_MUSIC_MODEL


@pytest.mark.parametrize(
    "params, first",
    [
        ({"instrumental": True}, 1),
        ({"instrumental": True, "duration_seconds": 200.0}, 0),
        ({"lyrics": "la", "instrumental": True}, 0),
        ({}, 0),
    ],
)
def test_the_default_music_model_follows_the_request(monkeypatch, params, first):
    monkeypatch.setattr(runners, "audio_model_downloaded", lambda model: True)
    assert service._default_model("music", params) == service.MUSIC_MODELS[first]


@pytest.mark.parametrize("short", [False, True])
def test_a_music_model_too_big_for_the_gpu_runs_on_the_processor(tmp_path, monkeypatch, short):
    """Live, ACE-Step needs 12 GB and the card has 8: the load is refused, then done on the CPU."""
    from types import SimpleNamespace

    from fastapi import HTTPException

    from core.inference import audio_cpp_models
    import routes.inference as inference

    log: list = []

    async def load(request, fastapi_request, subject):
        log.append((request.model_path, request.gguf_variant, request.audio_device))
        if short and request.audio_device is None:
            raise HTTPException(status_code = 400, detail = {"code": "out_of_memory"})

    monkeypatch.setattr(inference, "load_model_gated", load)
    monkeypatch.setattr(
        audio_cpp_models,
        "resolve",
        lambda model, network = False: SimpleNamespace(variant = SimpleNamespace(key = "q8")),
    )
    ctx = runners.Context(subject = "unsloth", scratch = str(tmp_path))
    model = service.DEFAULT_MUSIC_MODEL
    asyncio.run(runners._load_music_model(model, None, ctx))
    if short:
        assert log == [(model, "q8", None), (model, "q8", "cpu")]
        assert "processor" in ctx.notes[0]
    else:
        assert log == [(model, "q8", None)] and ctx.notes == []


def test_an_audio_cpp_song_loads_runs_on_the_loaded_model_and_unloads(tmp_path, monkeypatch):
    from core.inference import audio_gallery, chat_media_swap, llama_keepwarm
    from models.inference import AudioRunResponse
    import routes.inference as inference

    log: list = []
    clip_file = tmp_path / "clip.wav"
    clip_file.write_bytes(_wav(3.0))

    class Chat:
        def __init__(self, subject):
            pass

        async def snapshot(self):
            return None

    async def load(model, request, ctx):
        log.append("load")

    async def unload(model, ctx):
        log.append("unload")

    async def dispatch(body, request, subject):
        log.append(("run", body.model))
        return AudioRunResponse(clips = [], model = "ace", audio = {"data": data, "sample_rate": 8000})

    data = base64.b64encode(clip_file.read_bytes()).decode()
    monkeypatch.setattr(chat_media_swap, "StudioChat", Chat)
    monkeypatch.setattr(inference, "_dispatch_audio_run", dispatch)
    monkeypatch.setattr(inference, "allow_model_switch_for_request", lambda scope: None)
    monkeypatch.setattr(llama_keepwarm, "end_in_process_request", lambda scope, answered: None)
    monkeypatch.setattr(audio_gallery, "audio_path", lambda clip_id: clip_file)
    monkeypatch.setattr(runners, "audio_model_downloaded", lambda model: True)
    monkeypatch.setattr(runners, "_load_music_model", load)
    monkeypatch.setattr(runners, "_unload_music_model", unload)
    ctx = runners.Context(subject = "unsloth", scratch = str(tmp_path))
    output = asyncio.run(runners.local_music({"prompt": "drums"}, service.DEFAULT_MUSIC_MODEL, ctx))
    assert output.meta == {"seconds": 3.0}
    assert log == ["load", ("run", None), "unload"]


@pytest.mark.parametrize(
    ("asked", "made"),
    [
        ((1920, 1080), (832, 480)),
        ((1080, 1920), (480, 832)),
        ((832, 480), (832, 480)),
        ((1000, 1000), None),
    ],
)
def test_a_size_the_video_model_does_not_make_becomes_its_nearest(asked, made):
    from types import SimpleNamespace

    ctx = SimpleNamespace(notes = [])
    params = {"prompt": "sea", "width": asked[0], "height": asked[1]}
    out = runners._fitting_size(params, "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", ctx)
    size = (out["width"], out["height"])
    assert size == made if made else size in ((832, 480), (480, 832))
    assert bool(ctx.notes) == (size != asked)


@pytest.mark.parametrize(
    ("answers", "loads", "fails"),
    [
        (["room", "room", True], 3, None),
        (["room"] * 5, 3, "available VRAM"),
        (["broken", True], 1, "broken"),
    ],
)
def test_a_video_refused_while_the_card_empties_is_tried_again(monkeypatch, answers, loads, fails):
    import asyncio
    from types import SimpleNamespace

    from core.inference.video import video_offload_shortfall_message

    room = video_offload_shortfall_message(
        family = "wan", floor_mib = 2458, available_mib = 3800, placement = "streamed"
    )
    asked = []

    async def once(model, ctx):
        answer = answers[len(asked)]
        asked.append(model)
        if answer is True:
            return True
        raise runners.RunnerError(room if answer == "room" else "broken")

    monkeypatch.setattr(runners, "_load_video_model_once", once)
    monkeypatch.setattr(runners, "VIDEO_SETTLE_SECONDS", 0)
    ctx = SimpleNamespace(stopped = lambda: False)
    if fails:
        with pytest.raises(runners.RunnerError, match = fails):
            asyncio.run(runners._load_video_model("wan", ctx))
    else:
        assert asyncio.run(runners._load_video_model("wan", ctx)) is True
    assert len(asked) == loads


def test_a_video_says_how_far_it_has_come_while_it_is_made():
    """Seen live: ten minutes of a badge that only named the tool."""
    from core.inference.tool_stream_exec import stream_tool_execution

    now = [0.0]
    far = runners._HowFar(lambda: now[0])
    assert far.after(None) == "" and far.after({"step": 0, "total": 20}) == ""
    now[0] = 90  # the first step carries the text encoder with it: nothing is promised from it
    assert far.after({"step": 1, "total": 20}) == "5%"
    now[0] = 110
    assert far.after({"step": 2, "total": 20}) == "10% · ~6 min"
    assert far.after({"step": 2, "total": 20}) == ""
    now[0] = 450
    assert far.after({"step": 19, "total": 20}) == "95% · <1 min"
    now[0] = 470
    assert far.after({"step": 20, "total": 20}).startswith("99%")

    def invoke(tell):
        ctx = runners.Context(subject = "u", scratch = "", tell = tell)
        ctx.told("Generating video: 5%")
        return "Generated it"

    gen = stream_tool_execution(invoke, tool_name = "creative_generate", tool_call_id = "1")
    events = []
    with pytest.raises(StopIteration) as end:
        while True:
            events.append(next(gen))
    assert [e for e in events if e["type"] != "heartbeat"] == [
        {"type": "status", "text": "Generating video: 5%"}
    ]
    assert end.value.value == "Generated it"
    runners.Context(subject = "u", scratch = "").told("nobody is looking")


def test_a_music_model_on_the_processor_leaves_the_chats_place(tmp_path, monkeypatch):
    """Live: the song was made on the processor, so its model was no resident of the card, stayed in the chat's slot,
    and the chat never came back. The answer ended with an error under a good song."""
    from types import SimpleNamespace

    from core.inference import chat_media_swap, gpu_arbiter, llama_keepwarm
    import routes.inference as inference

    slot = {"model": "qwen"}
    log: list = []

    def empty():
        log.append(f"unload {slot['model']}")
        slot["model"] = None

    class Chat:
        def __init__(self, subject):
            pass

        async def snapshot(self):
            return SimpleNamespace(model = "qwen")

        async def save_kv(self, snap, should_abort):
            return None

        async def is_resident(self, snap):
            return slot["model"] == "qwen"

        async def reload(self, snap, kv):
            if slot["model"] is not None:
                raise RuntimeError(f"found {slot['model']} loaded")
            slot["model"] = snap.model
            log.append(f"load {snap.model}")

    async def load(model, request, ctx):
        slot["model"] = "music"

    async def play(body, request, subject):
        assert slot["model"] == "music"
        return "played"

    monkeypatch.setattr(chat_media_swap, "StudioChat", Chat)
    monkeypatch.setattr(inference, "allow_model_switch_for_request", lambda scope: None)
    monkeypatch.setattr(inference, "_dispatch_audio_run", play)
    monkeypatch.setattr(llama_keepwarm, "end_in_process_request", lambda scope, answered: None)
    monkeypatch.setattr(runners, "_require_only_this_turn", lambda: None)
    monkeypatch.setattr(runners, "_music_model_missing", lambda model: False)
    monkeypatch.setattr(runners, "_load_music_model", load)
    monkeypatch.setattr(runners, "_music_output", lambda ctx, response: response)
    # The chat is on the card; what takes its place is not.
    monkeypatch.setattr(gpu_arbiter, "_EVICTORS", {"chat": empty})
    monkeypatch.setattr(gpu_arbiter, "other_accounts_active", lambda account: [])
    monkeypatch.setattr(
        gpu_arbiter,
        "evict_resident",
        lambda owner: (empty() or True) if slot["model"] == "qwen" else False,
    )
    ctx = runners.Context(subject = "unsloth", scratch = str(tmp_path), in_turn = True)
    made = asyncio.run(runners.local_music({"prompt": "a waltz"}, "audio-cpp/x", ctx))
    assert made == "played" and slot["model"] == "qwen" and ctx.notes == []
    assert log[:2] == ["unload qwen", "unload music"] and log[-1] == "load qwen"
