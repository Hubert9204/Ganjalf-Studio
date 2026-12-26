# SPDX-License-Identifier: AGPL-3.0-only
"""Whether the server is at work, for the script that stops it: what is read, and who may ask."""

from __future__ import annotations

import sys
import threading
from types import SimpleNamespace

import pytest

from core import activity


@pytest.fixture
def quiet(monkeypatch):
    """The parts of the server as they are when nothing runs, whatever other tests left behind."""
    from core import account_jobs, research_runs
    from core.inference import background_jobs, engine_install, gpu_coordinator, gpu_residency
    from core.inference import llama_cpp, llama_keepwarm, model_slots, sandbox_setup_job
    from core.rag import folder_sync, ingestion, reembed
    from core.scheduled_tasks import scheduler
    from hub.utils import download_registry
    from state import active_generations
    from utils import llama_cpp_update, whisper_cpp_update

    for module, name, value in (
        (active_generations, "_ACTIVE", {}),
        (llama_keepwarm, "_inflight", 0),
        (llama_keepwarm, "_pending", 0),
        (llama_keepwarm, "_load_lock", threading.Lock()),
        (background_jobs, "_jobs", {}),
        (gpu_coordinator, "_coordinator", None),
        (gpu_residency, "_media_busy", lambda owner: (False, False)),
        (model_slots, "loading", None),
        (llama_cpp, "_CHAT_LOADS_IN_FLIGHT", 0),
        (download_registry, "_REGISTRIES", set()),
        (ingestion, "_workers", {}),
        (folder_sync, "_reconciling", False),
        (reembed, "_jobs", {}),
        (research_runs, "_supervisors", set()),
        (scheduler, "_schedulers", set()),
        (account_jobs, "_services", set()),
        (llama_cpp_update, "_job", {"state": "idle"}),
        (whisper_cpp_update, "_job", {"state": "idle"}),
        (engine_install, "_jobs", {}),
        (sandbox_setup_job, "running", lambda: False),
    ):
        # A name that is gone must fail here, not read as "unknown" on the owner's computer.
        assert hasattr(module, name), f"{module.__name__}.{name}"
        monkeypatch.setattr(module, name, value)
    monkeypatch.setitem(sys.modules, "core.plugins.resources", _agents())
    return SimpleNamespace(**locals())


def _agents(*working):
    return SimpleNamespace(agents_at_work = lambda: list(working))


def test_nothing_runs(quiet):
    assert activity.at_work() == []


def test_every_kind_is_seen(quiet, monkeypatch):
    registry = quiet.download_registry.DownloadRegistry()
    quiet.download_registry._REGISTRIES.discard(registry)
    registry._jobs["a/b"] = quiet.download_registry.DownloadState("running")
    alive = SimpleNamespace(is_alive = lambda: True)
    busy_gpu = SimpleNamespace(idle = lambda: False)
    for kind, module, name, value in (
        ("answers", quiet.llama_keepwarm, "_inflight", 1),
        ("programs", quiet.background_jobs, "_jobs", {"1": SimpleNamespace(running = True)}),
        ("gpu", quiet.gpu_coordinator, "_coordinator", busy_gpu),
        ("media", quiet.gpu_residency, "_media_busy", lambda owner: (False, True)),
        ("loading", quiet.llama_cpp, "_CHAT_LOADS_IN_FLIGHT", 1),
        ("loading", quiet.model_slots, "loading", ("slot", "model")),
        ("downloads", quiet.download_registry, "_REGISTRIES", {registry}),
        ("indexing", quiet.ingestion, "_workers", {"1": alive}),
        ("indexing", quiet.folder_sync, "_reconciling", True),
        ("indexing", quiet.reembed, "_jobs", {"1": SimpleNamespace(status = "running")}),
        (
            "research",
            quiet.research_runs,
            "_supervisors",
            (SimpleNamespace(_cancel_events = {"1": 1}),),
        ),
        ("scheduled", quiet.scheduler, "_schedulers", (SimpleNamespace(_active = object()),)),
        ("exports", quiet.account_jobs, "_services", (SimpleNamespace(_account_inflight = 1),)),
        (
            "installing",
            quiet.llama_cpp_update,
            "_job",
            {"state": quiet.llama_cpp_update._JOB_RUNNING},
        ),
        ("installing", quiet.engine_install, "_jobs", {"x": {"state": "running"}}),
        ("installing", quiet.sandbox_setup_job, "running", lambda: True),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, value)
            assert activity.at_work() == [kind], (kind, name)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "core.plugins.resources", _agents("one"))
        assert activity.at_work() == ["agents"]
    assert activity.at_work() == []


def test_an_answer_and_a_locked_load(quiet):
    with quiet.active_generations.ActiveGeneration(threading.Event(), model = "m"):
        assert activity.at_work() == ["answers"]
    with quiet.llama_keepwarm._load_lock:
        assert activity.at_work() == ["loading"]
    assert activity.at_work() == []


def test_what_cannot_be_read_counts_as_work():
    def broken():
        raise RuntimeError("a private path")

    assert activity.at_work({"media": broken, "gpu": lambda: False}) == ["unknown:media"]


def test_what_is_not_loaded_is_not_loaded_to_ask(monkeypatch):
    for name in ("core.creative", "core.inference.engine_install", "core.research_runs"):
        monkeypatch.delitem(sys.modules, name, raising = False)
    activity._installing()
    activity._research()
    assert "core.research_runs" not in sys.modules
    assert "core.inference.engine_install" not in sys.modules


# ---------------------------------------------------------------- who may ask


def _request(
    client = "127.0.0.1",
    server = "127.0.0.1",
    host = "127.0.0.1:8888",
    **headers,
):
    from starlette.requests import Request
    sent = {"host": host, **{k.replace("_", "-"): v for k, v in headers.items()}}
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/local/activity",
            "query_string": b"",
            "headers": [(k.encode(), v.encode()) for k, v in sent.items()],
            "client": (client, 50000),
            "server": (server, 8888),
        }
    )


def test_this_computer_hears_kinds_and_nothing_else(monkeypatch):
    import main

    monkeypatch.setattr(activity, "at_work", lambda: ["answers"])
    assert main.local_activity(_request()) == {"busy": True, "work": ["answers"]}
    monkeypatch.setattr(activity, "at_work", lambda: [])
    assert main.local_activity(_request()) == {"busy": False, "work": []}


@pytest.mark.parametrize(
    "asked",
    [
        {"client": "192.168.1.20", "server": "192.168.1.10", "host": "192.168.1.10:8888"},
        {"client": "192.168.1.20"},
        {"server": "192.168.1.10"},
        # A tunnel or a proxy on this computer: the peer is local, who asks is not.
        {"host": "something.trycloudflare.com"},
        {"cf_connecting_ip": "203.0.113.9"},
        {"x_forwarded_for": "203.0.113.9"},
        # A page that had its own name resolve to this computer.
        {"host": "evil.example:8888"},
    ],
)
def test_nobody_else_finds_it(monkeypatch, asked):
    import main
    from fastapi import HTTPException

    monkeypatch.setattr(activity, "at_work", lambda: pytest.fail("not to be looked at"))
    with pytest.raises(HTTPException) as refused:
        main.local_activity(_request(**asked))
    assert refused.value.status_code == 404


def test_another_user_of_the_computer_does_not_either(monkeypatch):
    import main
    from fastapi import HTTPException
    from utils import loopback_peer

    monkeypatch.setattr(loopback_peer, "loopback_peer_uid", lambda client, server: 54321)
    with pytest.raises(HTTPException) as refused:
        main.local_activity(_request())
    assert refused.value.status_code == 404
