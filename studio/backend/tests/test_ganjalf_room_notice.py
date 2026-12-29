# SPDX-License-Identifier: AGPL-3.0-only
"""A reply that waits for room in the cache says so: it had its place, and for minutes the page said "working"."""

import json
import threading
import time

import pytest

from core.inference.llama_admission import LlamaAdmissionConfig, LlamaAdmissionQueue


def _until(true, seconds = 5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if true():
            return True
        time.sleep(0.005)
    return False


@pytest.mark.asyncio
async def test_the_wait_for_room_is_told_once_and_its_end_too():
    from routes.inference import _RoomNotice

    queue = LlamaAdmissionQueue("room")
    config = LlamaAdmissionConfig()
    long_chat, reply = (
        queue.reserve(capacity = 2, config = config, tokens = 500, budget = 1000) for _ in range(2)
    )
    notice = _RoomNotice(reply, True)
    silent = _RoomNotice(reply, False)
    lease = reply.lease_nowait()
    assert notice.frame() is None

    grows = threading.Thread(
        target = lease.recost_waiting, args = (600,), kwargs = {"poll_s": 0.005}, daemon = True
    )
    grows.start()
    assert _until(lambda: lease.others_ahead == 1)
    assert json.loads(notice.frame()[len("data: ") :]) == {
        "type": "tool_status",
        "content": "queued:1",
    }
    assert notice.frame() is None, "said once"
    assert silent.frame() is None, "other clients keep a plain stream"

    long_chat.lease_nowait().release()
    grows.join(5)
    assert lease.others_ahead == 0
    assert '"queued:0"' in notice.frame()
    assert notice.frame() is None
    lease.release()


@pytest.mark.asyncio
async def test_a_wait_that_is_given_up_does_not_stay_said():
    queue = LlamaAdmissionQueue("room-given-up")
    config = LlamaAdmissionConfig()
    first, second = (
        queue.reserve(capacity = 2, config = config, tokens = 500, budget = 1000).lease_nowait()
        for _ in range(2)
    )
    assert second.recost_waiting(600, poll_s = 0.005, timeout_s = 0.05) is False
    assert second.others_ahead == 0
    second.release()
    first.release()
