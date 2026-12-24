# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the chat's own context comes back after its agents made the engine start again."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core.inference.llama_cpp as llama_cpp  # noqa: E402
from core.inference.turn_context import TurnContext  # noqa: E402
from test_llama_cpp_slot_resume import _fake_disk, _Resp, _resume_backend  # noqa: E402

TOOLS = [{"function": {"name": "terminal"}}, {"function": {"name": "creative_pipeline"}}]


def _call(name, **arguments):
    return {"function": {"name": name, "arguments": json.dumps(arguments)}}


@pytest.fixture
def engine(tmp_path, monkeypatch):
    _fake_disk(monkeypatch)
    backend = _resume_backend(tmp_path, n_slots = 3)
    asked = []

    def post(url, **kwargs):
        action = (kwargs.get("params") or {}).get("action")
        asked.append((action, int(url.rsplit("/", 1)[1])))
        if action == "save":
            (tmp_path / kwargs["json"]["filename"]).write_bytes(b"x" * 10)
        return _Resp(200, {"n_saved": 21000})

    monkeypatch.setattr(llama_cpp.httpx, "post", post, raising = False)
    return backend, asked, tmp_path


def test_the_chat_gets_its_context_back_when_the_engine_started_again(engine):
    backend, asked, folder = engine
    turn = TurnContext(backend, TOOLS)
    turn.seen(backend.base_url, 2)
    turn.keep([_call("creative_pipeline", action = "run")])
    assert asked == [("save", 2)] and list(folder.glob("resume-*.bin"))
    backend._process = type(backend._process)(**vars(backend._process))  # loaded again
    turn.back()
    assert asked == [("save", 2), ("restore", 2)] and not list(folder.glob("resume-*.bin"))
    turn.drop()
    assert len(asked) == 2


def test_nothing_is_put_back_where_the_engine_never_left(engine):
    """Its own memory still has it, and a slot may be another chat's now."""
    backend, asked, folder = engine
    turn = TurnContext(backend, TOOLS)
    turn.seen(backend.base_url, 0)
    turn.keep([_call("run_plan", goal = "x")])
    turn.back()
    assert asked == [("save", 0)] and not list(folder.glob("resume-*.bin"))


def test_a_turn_that_is_stopped_leaves_no_file(engine):
    backend, asked, folder = engine
    turn = TurnContext(backend, TOOLS)
    turn.seen(backend.base_url, 0)
    turn.keep([_call("run_agent", agent = "creative-voice")])
    turn.drop()
    assert not list(folder.glob("resume-*.bin"))


@pytest.mark.parametrize(
    "tools, seen, call",
    [
        (TOOLS, 0, _call("terminal", command = "ls")),
        (TOOLS, 0, _call("creative_pipeline", action = "status")),
        (TOOLS, None, _call("creative_pipeline", action = "run")),
        ([{"function": {"name": "run_plan"}}], 0, _call("run_plan", goal = "x")),
        (TOOLS, 0, {"function": {"name": "creative_pipeline", "arguments": "{broken"}}),
    ],
    ids = ["no agents", "only a question", "slot not known", "not a film's project", "broken call"],
)
def test_nothing_is_saved_when_it_would_not_serve(engine, tools, seen, call):
    backend, asked, _folder = engine
    turn = TurnContext(backend, tools)
    if seen is not None:
        turn.seen(backend.base_url, seen)
    turn.keep([call])
    turn.back()
    assert asked == []


def test_a_chat_moved_to_another_engine_is_not_saved(engine):
    backend, asked, _folder = engine
    turn = TurnContext(backend, TOOLS)
    turn.seen("http://127.0.0.1:1", 0)
    turn.keep([_call("creative_pipeline", action = "run")])
    assert asked == []
