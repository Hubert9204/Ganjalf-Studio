# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M4: one queue for the GPU (core/inference/gpu_coordinator.py).

The driver and the resident models are stand-ins with the numbers of an 8 GB card: a reading that
moves as jobs take and give back memory, and models that free theirs when unloaded. A job that
would push the card past its memory is recorded as an out-of-memory error.
"""

from __future__ import annotations

import threading
import time
import types

import pytest

from core.inference import gpu_coordinator as gc

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_stand_ins import TOTAL, Card, Models  # noqa: E402


@pytest.fixture
def queue():
    card = Card()
    models = Models(card, chat = 7400)
    coordinator = gc.Coordinator(meter = card, residents = models)
    gc.reset_for_tests(coordinator)
    yield coordinator, card, models
    gc.reset_for_tests(None)


def _until(check, seconds = 10.0):
    ends = time.monotonic() + seconds
    while time.monotonic() < ends:
        if check():
            return True
        time.sleep(0.02)
    raise AssertionError("it did not happen in time")


def _job(
    coordinator,
    card,
    kind,
    label,
    need,
    order,
    *,
    hold = 0.2,
    **options,
):
    """A job as an app would run it: take its turn, use the memory, give it back."""

    def run():
        with coordinator.reserve(kind, label, need_mib = need, **options):
            order.append(("start", label))
            if need:
                card.take(label, need)
            time.sleep(hold)
            if need:
                card.give(need)
            order.append(("end", label))

    thread = threading.Thread(target = run)
    thread.start()
    return thread


def test_on_8_gb_qwen_a_generation_and_a_render_take_turns_and_qwen_comes_back(queue):
    """Acceptance (with stand-ins for the card): Qwen loaded, then a video generation and a FilmCraft
    render asked together. No memory overflow, the render first (higher priority), the chat context
    saved and Qwen loaded back at the end."""
    coordinator, card, models = queue
    order: list = []
    blocker = coordinator.begin(
        gc.MODEL, "a load in progress"
    )  # both are asked while the GPU is taken
    generation = _job(coordinator, card, gc.GENERATION, "video generation", 0, order, hold = 0.4)
    _until(lambda: len(coordinator.status()["waiting"]) == 1)
    render = _job(coordinator, card, gc.RENDER, "FilmCraft export", 384, order)
    _until(lambda: len(coordinator.status()["waiting"]) == 2)
    assert [x["label"] for x in coordinator.status()["waiting"]] == [
        "FilmCraft export",
        "video generation",
    ]
    coordinator.end(blocker)
    render.join(10)
    generation.join(10)
    _until(lambda: ("reload", "chat") in models.log)
    _until(coordinator.idle)
    assert [step for step in order if step[0] == "start"] == [
        ("start", "FilmCraft export"),
        ("start", "video generation"),
    ]
    assert models.log == [("unload", "chat"), ("reload", "chat")]
    assert card.overflows == []
    recent = coordinator.status()["recent"]
    unloaded = next(x for x in recent if x["label"] == "FilmCraft export")
    assert (
        unloaded["unloaded"] == ["chat: Qwen3.6-35B-A3B"]
        and "unload chat: Qwen3.6-35B-A3B" in unloaded["timings"]
    )
    reload = next(x for x in recent if x["label"].startswith("reload"))
    assert "reload chat: Qwen3.6-35B-A3B" in reload["timings"]


def test_a_render_that_fits_runs_beside_the_chat_and_nothing_is_unloaded(queue):
    coordinator, card, models = queue
    card.used -= 1000  # a smaller chat model: 1.3 GB free
    with coordinator.reserve(gc.RENDER, "export", need_mib = 384):
        pass
    assert models.log == []


def test_a_chat_that_is_answering_is_waited_for_never_cut(queue):
    coordinator, card, models = queue
    models.busy_now.add("chat")
    order: list = []
    render = _job(coordinator, card, gc.RENDER, "export", 384, order)
    time.sleep(0.6)
    assert order == [] and models.log == []  # still answering: the render waits
    models.busy_now.clear()
    render.join(10)
    assert order[0] == ("start", "export") and models.log[0] == ("unload", "chat")


def test_media_models_give_their_memory_back_before_the_chat(queue):
    coordinator, card, models = queue
    models.mib["video"] = 400
    card.used += 400
    with coordinator.reserve(gc.RENDER, "export", need_mib = 384):
        pass
    assert models.log[0] == ("unload", "video")
    with coordinator.reserve(gc.RENDER, "export 2", need_mib = 384):
        pass
    assert ("unload", "chat") in models.log


def test_a_running_render_is_not_stopped_for_anything(queue):
    coordinator, card, models = queue
    card.used -= 2000
    order: list = []
    render = _job(coordinator, card, gc.RENDER, "export", 384, order, hold = 0.8)
    _until(lambda: ("start", "export") in order)
    # Lower and higher priority alike wait for it.
    low = _job(coordinator, card, gc.GENERATION, "generation", 0, order)
    high = _job(coordinator, card, gc.MODEL, "load chat", 0, order, priority = 99)
    time.sleep(0.3)
    assert order == [("start", "export")]
    for thread in (render, low, high):
        thread.join(10)
    assert order[1] == ("end", "export")
    assert order[2] == ("start", "load chat")


def test_equal_priorities_go_in_the_order_they_were_asked(queue):
    coordinator, card, models = queue
    card.used -= 5000
    order: list = []
    blocker = coordinator.begin(gc.GENERATION, "busy")
    threads = []
    for name in ("first", "second", "third"):
        threads.append(_job(coordinator, card, gc.RENDER, name, 100, order, hold = 0.05))
        _until(lambda n = name: any(x["label"] == n for x in coordinator.status()["waiting"]))
    coordinator.end(blocker)
    for thread in threads:
        thread.join(10)
    # By when the queue started them (the threads themselves may wake in any order).
    started = sorted(
        (x for x in coordinator.status()["recent"] if x["label"] in ("first", "second", "third")),
        key = lambda x: x["startOrder"],
    )
    assert [x["label"] for x in started] == ["first", "second", "third"]


def test_no_room_even_with_every_model_unloaded(queue):
    coordinator, card, models = queue
    card.used = TOTAL - 100  # something outside Ganjalf holds the card
    models.mib.clear()
    with pytest.raises(gc.NoRoom, match = "needs about 384 MiB"):
        coordinator.begin(gc.RENDER, "export", need_mib = 384)
    assert coordinator.idle()


def test_without_a_reading_jobs_run_one_at_a_time(queue):
    coordinator, card, models = queue
    card.readable = False
    order: list = []
    one = _job(coordinator, card, gc.RENDER, "one", 384, order, hold = 0.4)
    _until(lambda: ("start", "one") in order)
    two = _job(coordinator, card, gc.RENDER, "two", 384, order)
    time.sleep(0.2)
    assert ("start", "two") not in order
    one.join(10)
    two.join(10)
    assert order.index(("end", "one")) < order.index(("start", "two"))
    assert models.log == []  # nothing is unloaded on a guess


def test_waiting_too_long_gives_up_and_leaves_the_queue(queue):
    coordinator, card, models = queue
    blocker = coordinator.begin(gc.GENERATION, "busy")
    with pytest.raises(gc.WaitedTooLong):
        coordinator.begin(gc.RENDER, "export", need_mib = 10, wait = 0.3)
    assert coordinator.status()["waiting"] == []
    coordinator.end(blocker)


def test_the_measured_use_of_a_process_and_its_children(queue, monkeypatch):
    coordinator, card, models = queue
    card.used -= 2000
    monkeypatch.setattr(gc, "_descendants", lambda pids: pids | {4242})

    def read():
        reading = Card.read(card)
        reading.processes = {4242: 190, 777: 5000}
        return reading

    card.read = read
    with coordinator.reserve(gc.RENDER, "export", need_mib = 384) as r:
        r.attach(4000)
        coordinator._sample(r)
    done = coordinator.status()["recent"][0]
    assert done["measuredMib"] == 190


# --- the arbiter's side ------------------------------------------------------------------------------


def test_a_model_load_waits_for_a_render_and_goes_straight_on_otherwise(queue):
    coordinator, card, models = queue
    card.used -= 2000
    seen: list = []
    with gc.model_load("chat", True):
        seen.append("no queue: straight on")
    r = coordinator.begin(gc.RENDER, "export", need_mib = 100)

    def load():
        with gc.model_load("chat", True):
            seen.append("loaded")

    thread = threading.Thread(target = load)
    thread.start()
    time.sleep(0.4)
    assert seen == ["no queue: straight on"]
    coordinator.end(r)
    thread.join(10)
    assert seen[-1] == "loaded"
    # Inside a reservation (a generation loading its model) a load never waits.
    g = coordinator.begin(gc.GENERATION, "generation")
    token = gc.enter(g)
    try:
        with gc.model_load("video", True):
            seen.append("inside")
    finally:
        gc._inside.reset(token)
        coordinator.end(g)
    assert seen[-1] == "inside"


def test_a_chat_the_arbiter_unloads_inside_a_generation_comes_back_after(queue, monkeypatch):
    coordinator, card, models = queue
    monkeypatch.setattr(gc, "_chat_snapshot", lambda: type("Snap", (), {"model": "Qwen"})())
    restored: list = []
    monkeypatch.setattr(models, "restore", lambda saved, account: restored.append(saved) or True)
    gc.chat_displaced(object())  # outside any reservation: nothing changes
    assert coordinator.status()["chatUnloaded"] is None
    g = coordinator.begin(gc.GENERATION, "video generation")
    token = gc.enter(g)
    try:
        gc.chat_displaced(object())
    finally:
        gc._inside.reset(token)
    assert coordinator.status()["chatUnloaded"] == "chat: Qwen"
    coordinator.end(g)
    _until(lambda: restored)
    _until(coordinator.idle)


def test_the_arbiter_routes_loads_through_the_queue(monkeypatch):
    from core.inference import gpu_arbiter

    calls = []

    class Gate:
        def __init__(self, owner, loading):
            calls.append((owner, loading))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(gc, "model_load", Gate)
    monkeypatch.setattr(gpu_arbiter, "_acquire_for", lambda owner, register, **kw: "done")
    assert gpu_arbiter.acquire_for("chat", lambda: None) == "done"
    assert gpu_arbiter.acquire_for("chat") == "done"
    assert calls == [("chat", True), ("chat", False)]


# --- the sandbox -------------------------------------------------------------------------------------


def test_the_driver_reads_its_sys_entries_only_where_the_gpu_is_granted(tmp_path, monkeypatch):
    """Read-only, and a launch with the GPU still runs (the entries that are missing are skipped)."""
    import subprocess

    from core.inference import sandbox_linux
    from core.inference.os_sandbox import ToolLaunchPlan

    monkeypatch.setattr(sandbox_linux, "gpu_device_paths", lambda: ("/dev/null",))
    for gpu in (False, True):
        prepared = sandbox_linux.prepare(
            ToolLaunchPlan(
                argv = (
                    "/bin/sh",
                    "-c",
                    "ls /sys/devices >/dev/null 2>&1 && echo sys || echo nosys; touch /sys/devices/x 2>/dev/null || echo ro",
                ),
                workdir = str(tmp_path),
                env = {"PATH": "/usr/bin:/bin"},
                requested_mode = "required",
                gpu = gpu,
            )
        )
        try:
            argv = list(prepared.argv)
            binds = [
                argv[i + 1]
                for i, a in enumerate(argv)
                if a == "--ro-bind-try" and argv[i + 1].startswith("/sys/")
            ]
            assert set(binds) == (set(sandbox_linux.GPU_DRIVER_READS) if gpu else set())
            done = subprocess.run(
                prepared.argv,
                pass_fds = prepared.pass_fds,
                capture_output = True,
                text = True,
                timeout = 60,
                cwd = prepared.workdir,
                env = prepared.env,
            )
        finally:
            prepared.cleanup()
        lines = done.stdout.split()
        assert lines[0] == (
            "sys" if gpu and __import__("os").path.isdir("/sys/devices") else "nosys"
        ), done.stderr
        assert lines[-1] == "ro"


# --- the Lavori page ----------------------------------------------------------------------------------


def test_the_lavori_page_shows_the_queue_to_the_owner_and_only_counts_to_others(queue, monkeypatch):
    from routes import agent_work

    coordinator, card, models = queue
    r = coordinator.begin(gc.GENERATION, "video generation of promo")
    try:
        monkeypatch.setattr("utils.account_context.is_owner_context", lambda: True)
        mine = agent_work._gpu_queue()
        assert mine["running"][0]["label"] == "video generation of promo"
        assert mine["models"] == ["chat: Qwen3.6-35B-A3B"] and mine["gpu"]["totalMib"] == TOTAL
        monkeypatch.setattr("utils.account_context.is_owner_context", lambda: False)
        other = agent_work._gpu_queue()
        assert other["running"] == [
            {"id": r.id, "kind": "generation", "state": "running", "label": None}
        ]
        assert other["recent"] == []
    finally:
        coordinator.end(r)


def test_a_generation_waits_for_a_chat_that_is_answering(queue):
    coordinator, card, models = queue
    models.busy_now.add("chat")
    order: list = []
    generation = _job(coordinator, card, gc.GENERATION, "video generation", 0, order)
    time.sleep(0.5)
    assert order == []
    models.busy_now.clear()
    generation.join(10)
    assert order[0] == ("start", "video generation")


# --- the memory a media unload leaves in torch's cache ----------------------------------------------


class _Torch:
    """torch's CUDA side as the arbiter reads it: a cache that empties as references die."""

    def __init__(self, reserved_mib: list[int]):
        self.readings = list(reserved_mib)
        self.cleared = 0
        outer = self

        class Cuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def device_count():
                return 1

            @staticmethod
            def memory_reserved(index):
                return outer.readings[0] * 2**20

        self.cuda = Cuda()

    def clear(self):
        self.cleared += 1
        if len(self.readings) > 1:
            self.readings.pop(0)


def test_a_media_unload_gives_back_what_torch_still_caches(monkeypatch):
    from core.inference import gpu_arbiter
    from utils.hardware import hardware

    fake = _Torch([1100, 1100, 300, 0])
    monkeypatch.setitem(__import__("sys").modules, "torch", fake)
    monkeypatch.setattr(hardware, "clear_gpu_cache", fake.clear)
    gpu_arbiter._give_back_torch_cache("video", wait_s = 5)
    assert fake.readings == [0] and fake.cleared == 3


def test_what_stays_live_is_not_waited_for_long(monkeypatch):
    from core.inference import gpu_arbiter
    from utils.hardware import hardware

    fake = _Torch([900])  # another model's tensors in the same process: never shrinks
    monkeypatch.setitem(__import__("sys").modules, "torch", fake)
    monkeypatch.setattr(hardware, "clear_gpu_cache", fake.clear)
    started = time.monotonic()
    gpu_arbiter._give_back_torch_cache("video", wait_s = 5)
    assert time.monotonic() - started < 2.5 and fake.cleared == 4
    # Nothing cached: nothing to do.
    empty = _Torch([0])
    monkeypatch.setitem(__import__("sys").modules, "torch", empty)
    gpu_arbiter._give_back_torch_cache("video")
    assert empty.cleared == 0


def test_a_tool_calls_own_turn_does_not_hold_back_its_generation(queue):
    """M5: creative_generate runs inside a chat turn that waits for it. That turn is not answering, so
    the generation goes on; another chat answering still makes it wait."""
    coordinator, _card, models = queue
    models.busy_now.add("chat")
    running = {"turns": 1}
    models.turns = lambda: running["turns"]
    r = coordinator.begin(gc.GENERATION, "image for Spot", beside_turns = 1, wait = 2)
    coordinator.end(r)
    # The same request from the app (no turn of its own) waits for the answering chat.
    with pytest.raises(gc.WaitedTooLong):
        coordinator.begin(gc.GENERATION, "image from the app", wait = 0.6)
    # A second chat answering beside the tool's own turn: the tool's generation waits too.
    running["turns"] = 2
    with pytest.raises(gc.WaitedTooLong):
        coordinator.begin(gc.GENERATION, "image for Spot", beside_turns = 1, wait = 0.6)
    running["turns"] = 1
    r = coordinator.begin(gc.GENERATION, "image for Spot", beside_turns = 1, wait = 2)
    coordinator.end(r)


# --- agents that answer on the chat model beside agents that generate ----------------------------


def _generation(
    coordinator,
    card,
    models,
    label,
    order,
    *,
    take = 6000,
    hold = 0.15,
):
    """A local generation asked by an agent inside the chat's turn: its model takes the chat's down."""

    def run():
        r = coordinator.begin(gc.GENERATION, label, displaces_chat = True, beside_turns = 1)
        order.append(("start", label))
        if "chat" in models.mib:
            coordinator.note_chat_displaced(models.evict("chat"), "chat: Qwen")
        card.take(label, take)
        time.sleep(hold)
        card.give(take)
        order.append(("end", label))
        coordinator.end(r)

    thread = threading.Thread(target = run)
    thread.start()
    return thread


def test_agents_rounds_overlap_and_a_generation_never_cuts_one(queue):
    """Two specialists: one answers on the chat model while the other asks for a picture. Before, the
    picture's model unloaded the chat model in the middle of the first one's answer."""
    coordinator, card, models = queue
    order: list = []
    with coordinator.agent_round():
        with coordinator.agent_round():  # a second agent, at the same time
            assert coordinator.status()["agentRounds"] == 2
            asked = _generation(coordinator, card, models, "picture", order)
            time.sleep(0.6)
            assert not order and "chat" in models.mib
    asked.join(10)
    assert order == [("start", "picture"), ("end", "picture")]
    _until(coordinator.idle)
    # The next round finds the chat model back.
    with coordinator.agent_round() as waited:
        assert "chat" in models.mib and waited >= 0
    assert models.log == [("unload", "chat"), ("reload", "chat")] and not card.overflows


def test_generations_asked_by_two_agents_run_in_a_row_with_one_unload(queue):
    coordinator, card, models = queue
    order: list = []
    first = _generation(coordinator, card, models, "picture", order, hold = 0.5)
    _until(lambda: order)
    second = _generation(coordinator, card, models, "voice", order)
    told: list = []
    # A third agent wants to answer meanwhile: it waits, is told why, and goes on by itself.
    with coordinator.agent_round(waiting = told.append) as waited:
        assert waited > 0.4 and told == ["picture"] and "chat" in models.mib
        assert [name for what, name in order if what == "end"] == ["picture", "voice"]
    first.join(10), second.join(10)
    assert models.log == [("unload", "chat"), ("reload", "chat")] and not card.overflows


def test_the_chat_comes_back_once_the_memory_of_the_others_is_free(queue):
    """Placed while a voice model's process was still giving its memory back, it got fewer layers."""
    coordinator, card, models = queue
    asked = _generation(coordinator, card, models, "voice", [])
    seen: list = []
    leaving = [
        2400,
        1500,
        600,
        0,
        0,
        0,
        0,
    ]  # what the ended process still holds, reading by reading
    real, reload = card.read, models.restore

    def read():
        reading = real()
        if "chat" not in models.mib and not coordinator._running and leaving:
            seen.append(leaving.pop(0))
            return type(reading)(
                **{**vars(reading), "used_mib": reading.used_mib + seen[-1], "free_mib": 0}
            )
        return reading

    def restore(saved, account):
        assert seen[-1] == 0, seen
        return reload(saved, account)

    card.read, models.restore = read, restore
    asked.join(10)
    _until(lambda: ("reload", "chat") in models.log)
    _until(coordinator.idle)
    assert seen[:4] == [2400, 1500, 600, 0]


def test_the_generations_of_one_message_go_in_a_row(queue):
    """The pictures and the voices of two specialists took turns, and the picture model was loaded again
    for each: 130 s for four pictures and five voices, of which about half were loads."""
    coordinator, card, models = queue
    order: list = []
    ready = threading.Barrier(2)

    def specialist(what, count):
        message = object()
        ready.wait()
        for index in range(count):
            coordinator.more_to_come(message, count - index - 1)
            r = coordinator.begin(gc.GENERATION, f"{what} {index}", beside_turns = 1)
            order.append(what)
            time.sleep(0.1)
            coordinator.end(r)
        coordinator.no_more(message)

    threads = [
        threading.Thread(target = specialist, args = (what, count))
        for what, count in (("picture", 4), ("voice", 3))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    changes = sum(1 for before, after in zip(order, order[1:]) if before != after)
    assert sorted(order) == ["picture"] * 4 + ["voice"] * 3 and changes == 1, order


@pytest.mark.parametrize("why", ["its next one never comes", "its turn has lasted enough"])
def test_a_message_does_not_keep_the_others_waiting_forever(queue, monkeypatch, why):
    coordinator, card, models = queue
    lasted = why == "its turn has lasted enough"
    monkeypatch.setattr(gc, "NEXT_SECONDS", 5.0 if lasted else 0.8)
    if lasted:
        monkeypatch.setattr(gc, "TURN_SECONDS", 0.0)
    message = object()
    coordinator.more_to_come(message, 5)
    first = coordinator.begin(gc.GENERATION, "picture", beside_turns = 1)
    started: list = []

    def other():
        r = coordinator.begin(gc.GENERATION, "someone else's", beside_turns = 1)
        started.append(time.monotonic())
        coordinator.end(r)

    thread = threading.Thread(target = other)
    thread.start()
    _until(lambda: coordinator.status()["waiting"])
    ended = time.monotonic()
    coordinator.end(first)
    thread.join(10)
    waited = started[0] - ended
    assert waited < 3 if lasted else 0.7 < waited < 4
    coordinator.no_more(message)


def test_with_room_for_both_models_nobody_waits(queue):
    """A bigger card, or a generator elsewhere: the generation does not displace the chat model."""
    coordinator, _card, _models = queue
    r = coordinator.begin(gc.GENERATION, "picture on another card", beside_turns = 1)
    with coordinator.agent_round() as waited:
        assert waited < 0.3
    coordinator.end(r)


def test_an_agent_that_waits_can_be_stopped_and_a_busy_chat_does_not_hold_it(queue):
    coordinator, card, models = queue
    models.turns = lambda: 2  # the plan's own turn, and another chat that answers
    order: list = []
    asked = _generation(coordinator, card, models, "picture", order)
    time.sleep(0.3)
    # The generation waits for that chat, which may take long: agents go on meanwhile.
    with coordinator.agent_round() as waited:
        assert waited < 0.3 and not order
    models.turns = lambda: 1
    _until(lambda: order)
    stop = threading.Event()
    stop.set()
    with pytest.raises(gc.WaitedTooLong), coordinator.agent_round(cancelled = stop.is_set):
        pass
    asked.join(10)
    _until(coordinator.idle)
    assert coordinator.status()["agentRounds"] == 0


def test_which_generations_take_the_chat_model_down(queue, monkeypatch):
    from core.creative.generation import service
    from core.inference import gpu_arbiter, gpu_residency

    _coordinator, card, _models = queue
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {"chat": None})
    monkeypatch.setattr(gpu_residency, "current_policy", lambda: "off")
    assert service._displaces_chat("image", 3000) and service._displaces_chat("voice", None)
    # More models kept when they fit: 488 MiB are free here, then 6000.
    monkeypatch.setattr(gpu_residency, "current_policy", lambda: "fit")
    assert service._displaces_chat("image", 3000)
    card.used = TOTAL - 6000
    assert not service._displaces_chat("image", 3000)
    assert service._displaces_chat("image", None)  # never measured here
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {})
    assert not service._displaces_chat("image", 3000)


def test_a_chat_that_made_room_is_said_to_come_back(queue, monkeypatch):
    """The page kept telling that the model was gone and had to be picked again, during every picture."""
    from models.inference import InferenceStatusResponse

    coordinator, _card, models = queue
    monkeypatch.setattr(gc, "_coordinator", coordinator)
    assert InferenceStatusResponse().chat_set_aside is None
    r = coordinator.begin(gc.GENERATION, "picture", displaces_chat = True)
    coordinator.note_chat_displaced(models.evict("chat"), "chat: Qwen")
    assert InferenceStatusResponse().chat_set_aside == "Qwen"
    # Said until it is loaded again, not until its load begins.
    loading, go_on, load = threading.Event(), threading.Event(), models.restore

    def slow(*args):
        loading.set()
        go_on.wait(10)
        return load(*args)

    monkeypatch.setattr(models, "restore", slow)
    coordinator.end(r)
    assert loading.wait(10) and InferenceStatusResponse().chat_set_aside == "Qwen"
    go_on.set()
    deadline = time.monotonic() + 10
    while coordinator.set_aside() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert InferenceStatusResponse().chat_set_aside is None and "chat" in models.mib


# --- several generations asked in one message -----------------------------------------------------


def _call(name: str, **arguments) -> dict:
    import json
    return {"function": {"name": name, "arguments": json.dumps(arguments)}}


def test_the_calls_of_a_message_say_how_many_generations_follow():
    from core.creative.generation import batch

    calls = [
        _call("creative_generate", kind = "voice"),
        _call("edit_file", path = "a"),
        _call("creative_generate", kind = "voice", estimate_only = True),
        _call("creative_generate", kind = "voice"),
        {"function": {"name": "creative_generate", "arguments": "{broken"}},
    ]
    assert [batch.still_to_come(calls, i) for i in range(5)] == [1, 1, 1, 0, 0]
    assert batch.still_to_come(None, 0) == 0


@pytest.mark.parametrize("stopped", [False, True])
def test_the_chat_comes_back_once_for_all_the_generations_of_a_message(queue, stopped):
    from core.creative.generation import batch

    coordinator, card, models = queue
    models.evict_left = lambda owner: gone.append(owner)
    gone: list = []
    back: list = []
    restore = models.restore
    models.restore = lambda saved, account: back.append(1) or restore(saved, account)
    calls = [_call("creative_generate", kind = "voice")] * 3
    message = object()
    order: list = []
    for index in range(2 if stopped else 3):
        batch.announce(message, calls, index)
        _generation(coordinator, card, models, f"line {index}", order, take = 500, hold = 0.05).join(5)
        coordinator.leave("chat", "a voice")
        if index < 2:
            time.sleep(0.15)
            assert "chat" not in models.mib and not back and not gone
            assert coordinator.chat_out() and coordinator.batching()
    batch.over(message)  # also where the user stopped the message half way
    _until(lambda: "chat" in models.mib and not coordinator.chat_out())
    assert back == [1] and not coordinator.batching()
    if stopped:
        assert gone == ["chat"]  # the voice model went before the chat came back


def test_a_message_with_one_generation_changes_nothing(queue):
    from core.creative.generation import batch

    coordinator, _card, _models = queue
    batch.announce(object(), [_call("creative_generate", kind = "image")], 0)
    batch.announce(object(), [_call("edit_file"), _call("terminal")], 0)
    assert not coordinator.batching()


def test_a_last_call_that_generates_nothing_still_brings_the_chat_back(queue):
    """Refused for its parameters, it never reaches the queue; the next answer needs the chat model."""
    from core.creative.generation import batch

    coordinator, card, models = queue
    calls = [_call("creative_generate", kind = "voice")] * 2
    message, order = object(), []
    batch.announce(message, calls, 0)
    _generation(coordinator, card, models, "line", order, take = 500, hold = 0.05).join(5)
    batch.announce(message, calls, 1)
    assert "chat" not in models.mib
    batch.over(message, threading.Event())
    assert "chat" in models.mib and not coordinator.chat_out()


def test_a_voice_after_a_picture_leaves_the_chat_its_place(queue, monkeypatch):
    """Two agents: one's picture took the chat down, the other's voice started right after it and stayed
    in the chat's place, so the chat never came back and the whole plan stopped."""
    import asyncio

    from core.creative.generation import runners
    from core.inference import chat_media_swap, llama_keepwarm
    from routes import inference

    coordinator, _card, models = queue
    monkeypatch.setattr(gc, "_coordinator", coordinator)

    class Out:
        def __init__(self, subject): ...

        async def snapshot(self):
            return None  # the picture took it down already

    monkeypatch.setattr(chat_media_swap, "StudioChat", Out)
    monkeypatch.setattr(
        chat_media_swap, "_in_process_request", lambda: types.SimpleNamespace(scope = {})
    )
    monkeypatch.setattr(llama_keepwarm, "end_in_process_request", lambda *a, **k: None)
    monkeypatch.setattr(inference, "allow_model_switch_for_request", lambda scope: None)

    async def speak(request):
        return "spoken"

    ctx = runners.Context(subject = "u", scratch = "/tmp", in_turn = True)
    r = coordinator.begin(gc.GENERATION, "picture", displaces_chat = True)
    coordinator.note_chat_displaced(models.evict("chat"), "chat: Qwen")
    assert asyncio.run(runners._in_chat_slot(ctx, speak, "voice-model", stays = True)) == "spoken"
    assert coordinator.left("chat") == "voice-model"
    freed = []
    monkeypatch.setattr(models, "evict_left", freed.append, raising = False)
    coordinator.end(r)
    _until(coordinator.idle)
    # Its place is freed first, then the chat is back.
    assert freed == ["chat"] and "chat" in models.mib


@pytest.mark.parametrize("held_by_a_chat", [False, True])
def test_a_chat_that_does_not_come_back_is_tried_with_its_place_free(monkeypatch, held_by_a_chat):
    import asyncio

    from core.inference import chat_media_swap, llama_keepwarm, media_chat_tools
    from utils.account_context import AccountContext

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target = loop.run_forever, daemon = True)
    thread.start()
    account = AccountContext("a" * 32, "alice")
    here, asked, freed = [None], [], []

    class Chat:
        def __init__(self, subject): ...

        async def reload(self, snap, kv):
            asked.append(kv)
            if not freed:
                here[0] = "another chat" if held_by_a_chat else None
                raise RuntimeError("reloaded None")

    monkeypatch.setattr(chat_media_swap, "StudioChat", Chat)
    monkeypatch.setattr(media_chat_tools, "server_loop", lambda: loop)
    monkeypatch.setattr(llama_keepwarm, "loaded_identity", lambda: here[0])
    residents = gc.ArbiterResidents()
    monkeypatch.setattr(residents, "evict_left", freed.append)
    try:
        if held_by_a_chat:
            with pytest.raises(RuntimeError):
                residents.restore(("snap", "kv"), account)
            assert asked == ["kv"] and not freed
        else:
            assert residents.restore(("snap", "kv"), account)
            assert asked == ["kv", None] and freed == ["chat"]
    finally:
        loop.call_soon_threadsafe(loop.stop)


def test_a_turn_waits_for_its_model_that_is_coming_back(monkeypatch):
    """The turn asked an address whose port was None and the page said "An internal error occurred"."""
    import httpx

    from core.inference.llama_cpp import LlamaCppBackend

    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._port = None
    asked = f"{backend.base_url}/v1/chat/completions"

    class Queue:
        left = 2

        def set_aside(self):
            self.left -= 1
            if self.left == 0:
                backend._port = 4321
            return "Qwen" if self.left > 0 else None

    monkeypatch.setattr(gc, "chat_set_aside", lambda: None)
    with pytest.raises(
        httpx.ConnectError
    ):  # nothing is coming back: the page says the engine is gone
        backend._url_once_loaded(asked, None)
    monkeypatch.setattr(gc, "chat_set_aside", Queue().set_aside)
    there = "http://127.0.0.1:4321/v1/chat/completions"
    assert backend._url_once_loaded(asked, None) == there
    assert backend._url_once_loaded(there, None) == there


def test_an_agent_that_starts_during_a_generation_waits_for_the_model(monkeypatch):
    """Beside an agent that draws, the next one of the plan started, found "none is loaded", and the plan
    was declared interrupted because the model had been unloaded."""
    from core.plugins import supervisor
    from routes import inference

    backend = types.SimpleNamespace(is_loaded = False, base_url = "http://x", _auth_headers = None)
    asked = []

    def aside():
        asked.append(1)
        backend.is_loaded = len(asked) > 1
        return None if backend.is_loaded else "Qwen"

    monkeypatch.setattr(gc, "chat_set_aside", aside)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: backend)
    assert supervisor._server() == ("http://x", None)


def test_the_context_is_saved_when_a_loading_model_takes_the_card(queue, monkeypatch):
    """A clip's own load unloads the chat: without its context, 16,000 tokens were read again after it."""
    coordinator, _card, _models = queue
    monkeypatch.setattr(gc, "_coordinator", coordinator)
    monkeypatch.setattr(gc, "_chat_snapshot", lambda: types.SimpleNamespace(model = "Qwen"))
    r = coordinator.begin(gc.GENERATION, "clip")
    token = gc._inside.set(r)
    try:
        gc.chat_displaced(types.SimpleNamespace(save_slots_for_resume = lambda stop: {"slots": [1]}))
    finally:
        gc._inside.reset(token)
    assert coordinator._chat_out[0][1] == {"slots": [1]}
    monkeypatch.setattr(coordinator.residents, "restore", lambda saved, account: True)
    coordinator.end(r)
    _until(coordinator.idle)


def test_the_music_model_leaves_the_place_of_the_chat_that_asked(monkeypatch):
    import asyncio

    from core.creative.generation import runners
    from core.inference import gpu_arbiter
    from routes import inference

    asked, evicted = [], []

    async def unload(request, subject):
        asked.append(request.model_path)  # refused while a chat generates, and the turn is one

    monkeypatch.setattr(inference, "_unload_model_impl", unload)
    monkeypatch.setattr(gpu_arbiter, "evict_resident", evicted.append)
    for in_turn in (True, False):
        ctx = runners.Context(subject = "u", scratch = "/tmp", in_turn = in_turn)
        asyncio.run(runners._unload_music_model("audio-cpp/music", ctx))
    assert evicted == ["chat"] and asked == ["audio-cpp/music"]


def test_who_waits_for_the_card_is_told_and_nobody_else(queue, monkeypatch):
    from models.inference import DiffusionGenerateProgressResponse
    from utils.account_context import AccountContext, bind_account, reset_account

    coordinator, card, _models = queue
    monkeypatch.setattr(gc, "_coordinator", coordinator)
    assert not DiffusionGenerateProgressResponse().waiting
    blocker = coordinator.begin(gc.MODEL, "a load in progress")
    order: list = []
    picture = _job(coordinator, card, gc.GENERATION, "image generation", 0, order)
    _until(lambda: len(coordinator.status()["waiting"]) == 1)
    assert DiffusionGenerateProgressResponse().waiting
    other = bind_account(AccountContext("guest-1", "guest"))
    try:
        assert not DiffusionGenerateProgressResponse().waiting
    finally:
        reset_account(other)
    coordinator.end(blocker)
    picture.join(10)
    assert not DiffusionGenerateProgressResponse().waiting
