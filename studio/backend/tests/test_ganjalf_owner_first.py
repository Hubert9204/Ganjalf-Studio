# SPDX-License-Identifier: AGPL-3.0-only

"""The owner comes before the other accounts, on the chat model and on the graphics card."""

import asyncio

import pytest

from core.inference import gpu_coordinator
from core.inference.llama_admission import (
    LlamaAdmissionConfig,
    LlamaAdmissionQueue,
    LlamaAdmissionQueueFull,
)
from utils.account_context import OWNER, AccountContext, bind_account, reset_account

ALICE = AccountContext("a" * 32, "alice", "user")
BOB = AccountContext("b" * 32, "bob", "user")


def ask(queue, account, capacity, **config):
    token = bind_account(account)
    try:
        return queue.reserve(capacity = capacity, config = LlamaAdmissionConfig(**config))
    finally:
        reset_account(token)


async def has_slot(reservation):
    await asyncio.sleep(0.01)
    return reservation.lease_nowait() is not None


def test_the_other_accounts_leave_one_slot_to_the_owner():
    async def run():
        queue = LlamaAdmissionQueue("q")
        first, second = ask(queue, ALICE, 2), ask(queue, BOB, 2)
        assert await has_slot(first) and not await has_slot(second)
        mine = ask(queue, OWNER, 2)
        assert await has_slot(mine), "the owner waits for nobody else's work"
        mine.cancel()
        assert not await has_slot(second), "the freed slot stays the owner's"
        first.cancel()
        assert await has_slot(second)

    asyncio.run(run())


def test_the_owner_may_use_every_slot():
    async def run():
        queue = LlamaAdmissionQueue("q")
        mine = [ask(queue, OWNER, 2) for _ in range(3)]
        assert [await has_slot(r) for r in mine] == [True, True, False]

    asyncio.run(run())


def test_the_owner_passes_the_others_in_the_line_and_keeps_his_own_order():
    async def run():
        queue = LlamaAdmissionQueue("q")
        busy = ask(queue, ALICE, 1)
        assert await has_slot(busy), "a single slot is anybody's when free"
        line = {
            "bob": ask(queue, BOB, 1),
            "one": ask(queue, OWNER, 1),
            "alice": ask(queue, ALICE, 1),
            "two": ask(queue, OWNER, 1),
        }
        served = []
        current = busy
        while line:
            current.cancel()
            await asyncio.sleep(0.01)
            ready = [name for name, r in line.items() if r.lease_nowait() is not None]
            assert len(ready) == 1
            served += ready
            current = line.pop(ready[0])
        assert served == ["one", "two", "bob", "alice"]

    asyncio.run(run())


def test_a_line_filled_by_others_does_not_refuse_the_owner():
    async def run():
        queue = LlamaAdmissionQueue("q")
        ask(queue, ALICE, 1, max_queue = 1)
        ask(queue, ALICE, 1, max_queue = 1)
        with pytest.raises(LlamaAdmissionQueueFull):
            ask(queue, BOB, 1, max_queue = 1)
        ask(queue, OWNER, 1, max_queue = 1)
        with pytest.raises(LlamaAdmissionQueueFull):
            ask(queue, OWNER, 1, max_queue = 1)

    asyncio.run(run())


def test_work_paused_for_an_approval_still_counts_when_it_resumes():
    async def run():
        queue = LlamaAdmissionQueue("q")
        lease = ask(queue, ALICE, 2).lease_nowait()
        assert lease.park()
        assert not queue._guest_slots
        await lease.unpark_async(timeout_s = 1)
        assert queue._guest_slots == {lease.slot}
        other = ask(queue, BOB, 2)
        assert not await has_slot(other) and await has_slot(ask(queue, OWNER, 2))
        lease.release()
        assert await has_slot(other)

    asyncio.run(run())


def test_a_cancelled_or_shrunk_pool_forgets_the_slots_of_the_others():
    async def run():
        queue = LlamaAdmissionQueue("q")
        held = [ask(queue, ALICE, 4) for _ in range(3)]
        assert all([await has_slot(r) for r in held])
        waiting = ask(queue, ALICE, 2)
        for r in held:
            r.cancel()
        assert await has_slot(waiting)
        waiting.cancel()
        assert not queue._guest_slots and queue.is_idle()

    asyncio.run(run())


def test_on_the_graphics_card_any_work_of_the_owner_goes_first():
    coordinator = gpu_coordinator.Coordinator()

    def rank(account, kind):
        token = bind_account(account)
        try:
            return coordinator._new(kind, "prova", 0, False, None, None, None).priority
        finally:
            reset_account(token)

    kinds = gpu_coordinator.KINDS
    assert min(rank(OWNER, k) for k in kinds) > max(rank(ALICE, k) for k in kinds)
    assert [rank(OWNER, k) for k in kinds] == [gpu_coordinator.PRIORITY[k] for k in kinds]
