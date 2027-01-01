# SPDX-License-Identifier: AGPL-3.0-only
"""Several creative applications with one request: one after the other, and one that fails stops no other."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core import activity
from core.creative.apps import batch, registry


def _until(check, seconds = 10.0):
    ends = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < ends, batch.status()
        time.sleep(0.01)


@pytest.fixture
def queue(monkeypatch):
    """Installs that end when told to, and what ran."""
    ran, gate = [], threading.Event()
    problems: dict[str, Exception] = {}

    def one(app):
        ran.append(app)
        assert gate.wait(10)
        if app in problems:
            raise problems[app]

    monkeypatch.setattr(batch, "install_one", one)
    monkeypatch.setattr(registry, "forget", lambda: None)
    monkeypatch.setattr(registry, "apps_now", lambda fresh = False: {})
    yield ran, gate, problems
    batch.stop()
    gate.set()
    _until(lambda: not batch.status()["running"])


@pytest.fixture
def client(monkeypatch):
    from auth.authentication import authenticated_via_api_key, get_current_subject
    from routes import creative as creative_routes

    app = FastAPI()
    app.include_router(creative_routes.router, prefix = "/api/creative")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    return TestClient(app), app, creative_routes


def test_one_at_a_time_and_a_failure_stops_no_other(queue, client):
    ran, gate, problems = queue
    http, _, _ = client
    problems["photocraft"] = OSError("no network")
    asked = ["platformio", "soundcraft", "photocraft"]
    first = http.post("/api/creative/apps/install", json = {"apps": asked})
    assert (
        first.status_code == 200 and first.json()["now"] in asked
    ), "it said what waits, not what began"
    _until(lambda: ran)
    time.sleep(0.05)
    assert len(ran) == 1, "two installs together"
    now = http.get("/api/creative/apps").json()["installs"]
    assert now["running"] and now["now"] == ran[0] and len(now["waiting"]) == 2
    gate.set()
    _until(lambda: not batch.status()["running"])
    end = batch.status()
    assert set(ran) == set(asked) and len(ran) == 3
    assert set(end["done"]) == {"platformio", "soundcraft"}
    assert end["failed"] == {"photocraft": "no network"} and end["now"] is None


def test_asked_twice_it_is_installed_once_and_what_waits_can_be_taken_back(queue, client):
    ran, gate, _ = queue
    http, _, _ = client
    http.post("/api/creative/apps/install", json = {"apps": ["soundcraft", "platformio"]})
    _until(lambda: ran)
    again = http.post(
        "/api/creative/apps/install", json = {"apps": ["soundcraft", "platformio"]}
    ).json()
    assert again["waiting"] == ["platformio"]
    assert http.delete("/api/creative/apps/install").json()["waiting"] == []
    gate.set()
    _until(lambda: not batch.status()["running"])
    assert ran == ["soundcraft"] and batch.status()["done"] == ["soundcraft"]


def test_the_realistic_models_bring_the_game_tools_first(queue, monkeypatch):
    from core.games import install as game_install

    ran, gate, _ = queue
    gate.set()
    monkeypatch.setattr(game_install, "installed", lambda: None)
    batch.start(["gamekit-real"])
    _until(lambda: not batch.status()["running"])
    assert ran == ["gamekit", "gamekit-real"]


def test_what_is_not_ganjalfs_to_install_is_refused_and_nothing_begins(queue, client):
    ran, _, _ = queue
    http, _, _ = client
    for apps in (["soundcraft", "ffmpeg"], ["../x"], []):
        assert http.post("/api/creative/apps/install", json = {"apps": apps}).status_code == 422
    assert ran == [] and not batch.status()["running"]


def test_only_the_owner_and_not_with_an_api_key(queue, client, monkeypatch):
    from auth.authentication import authenticated_via_api_key

    ran, _, _ = queue
    http, app, routes = client
    app.dependency_overrides[authenticated_via_api_key] = lambda: True
    assert http.post("/api/creative/apps/install", json = {"apps": ["soundcraft"]}).status_code == 403
    assert http.delete("/api/creative/apps/install").status_code == 403
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    monkeypatch.setattr(routes, "is_owner_context", lambda: False)
    assert http.post("/api/creative/apps/install", json = {"apps": ["soundcraft"]}).status_code == 403
    assert http.delete("/api/creative/apps/install").status_code == 403
    assert ran == []


def test_ganjalf_is_at_work_while_it_installs(queue):
    ran, gate, _ = queue
    batch.start(["soundcraft"])
    _until(lambda: ran)
    assert activity._installing() is True, "an update would have stopped it halfway"
    gate.set()
    _until(lambda: not batch.status()["running"])


def test_the_game_tools_are_waited_for_until_they_end(monkeypatch):
    from core.creative.apps import install

    class Kit:
        steps = [{"step": 1}, {"step": 2}, {}]
        why = None

        def start(self):
            return None

        def progress(self):
            return self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]

        def failure(self):
            return self.why

        def installed(self):
            return {"made": 1}

    monkeypatch.setattr(batch, "_POLL_SECONDS", 0)
    kit = Kit()
    batch._wait_for(kit)
    assert kit.steps == [{}]
    kit.why = "the disk is full"
    with pytest.raises(install.InstallError, match = "the disk is full"):
        batch._wait_for(kit)
