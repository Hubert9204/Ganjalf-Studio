# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The owner's film needs the graphics card, and the chat model was loaded by a guest.

Seen on 29 December 2026: every picture and the music were refused, with the advice to go to another page,
while the model was free and was answering the owner's own chat."""

import asyncio
import types

import pytest

from core.inference import chat_media_swap as swap, gpu_arbiter, gpu_coordinator, model_slots
from utils.account_context import OWNER, AccountContext, arun_as, current_account, run_as

GUEST = AccountContext("c" * 32, "marta")
OTHER = AccountContext("d" * 32, "bruno")
IDENTITY = ("org/Qwen-GGUF", "Q4_K_M", "org/Qwen-GGUF")


@pytest.fixture
def loaded_by(monkeypatch):
    """A chat model on the card, loaded by whom the test says."""
    from core.inference import llama_keepwarm

    known = {account.account_id: account for account in (GUEST, OTHER)}
    llama = types.SimpleNamespace(
        is_loaded = True,
        model_identifier = "org/Qwen-GGUF",
        _loaded_by_user_action = True,
    )
    monkeypatch.setattr("routes.inference.get_llama_cpp_backend", lambda: llama)
    monkeypatch.setattr(swap.StudioChat, "_llama", staticmethod(lambda: llama))
    monkeypatch.setattr(model_slots, "slots", {})
    monkeypatch.setattr(llama_keepwarm, "loaded_identity", lambda: IDENTITY)
    monkeypatch.setattr(llama_keepwarm, "launch_to_replay", lambda _: {"kwargs": {}})
    monkeypatch.setattr("auth.storage.get_account_by_id", known.get)

    def by(account_id):
        monkeypatch.setattr(gpu_arbiter, "owner_account", lambda *_: account_id)

    by.known = known
    return by


def _snapshot(account):
    return asyncio.run(arun_as(account, swap.StudioChat(account.username).snapshot()))


def test_the_owner_may_move_it_and_it_goes_back_in_the_name_of_the_guest(loaded_by, monkeypatch):
    loaded_by(GUEST.account_id)
    snap = _snapshot(OWNER)
    assert snap.extra["loader"] == GUEST
    asked = []

    async def switch(model, request, subject):
        asked.append((current_account().username, subject))

    monkeypatch.setattr("routes.inference._maybe_auto_switch_model", switch)
    asyncio.run(arun_as(OWNER, swap.StudioChat(OWNER.username).reload(snap, None)))
    assert asked == [("marta", "marta")]


def test_an_agent_of_the_owner_finds_it_movable_too(loaded_by):
    loaded_by(GUEST.account_id)
    found = run_as(OWNER, gpu_coordinator._chat_snapshot)
    assert found is not None and found.extra["loader"] == GUEST


def test_a_guest_does_not_move_a_model_of_somebody_else(loaded_by):
    for loader in (OWNER.account_id, OTHER.account_id):
        loaded_by(loader)
        with pytest.raises(swap.SwapUnavailable, match = "another account"):
            _snapshot(GUEST)
        assert run_as(GUEST, gpu_coordinator._chat_snapshot) is None


@pytest.mark.parametrize("account", [OWNER, GUEST], ids = ["owner", "guest"])
def test_ones_own_model_goes_back_as_before(loaded_by, account):
    loaded_by(account.account_id)
    assert _snapshot(account).extra["loader"] is None


def test_the_model_of_an_account_that_is_gone_goes_back_as_the_owners(loaded_by):
    loaded_by.known.clear()
    loaded_by(GUEST.account_id)
    assert _snapshot(OWNER).extra["loader"] is None


@pytest.fixture
def owner_is_answering(monkeypatch):
    """The owner's turn that asked for the music, still open: it waits for the chat model."""
    from state import active_generations

    monkeypatch.setattr(
        active_generations, "foreign_count", lambda account: int(account != OWNER.account_id)
    )
    return active_generations


def test_the_turn_that_waits_for_it_does_not_keep_it_out(
    loaded_by, monkeypatch, owner_is_answering
):
    """Seen on 30 December 2026: three pieces of music made, and then "another account is generating on the resident
    model": it was the owner's own answer, waiting, and it ended there."""
    from core.inference import gpu_residency, llama_keepwarm

    loaded_by(GUEST.account_id)
    snap = _snapshot(OWNER)
    here = [None]
    monkeypatch.setattr(llama_keepwarm, "loaded_identity", lambda: here[0])
    seen = []

    async def switch(model, request, subject):
        # What the real one asks, by itself and from a thread.
        gpu_arbiter.require_no_foreign_generations()
        await asyncio.to_thread(gpu_arbiter.raise_if_other_accounts_active)
        seen.append(gpu_residency.foreign_on(gpu_arbiter.CHAT, current_account().account_id))
        here[0] = IDENTITY

    monkeypatch.setattr("routes.inference._maybe_auto_switch_model", switch)
    asyncio.run(arun_as(OWNER, swap.StudioChat(OWNER.username).reload(snap, None)))
    assert seen == [0]
    # Only while it comes back: afterwards that answer is the owner's work on it again.
    assert run_as(GUEST, gpu_arbiter.other_accounts_active, GUEST.account_id) == 1


def test_a_model_that_is_there_and_answers_is_not_taken_away(
    loaded_by, monkeypatch, owner_is_answering
):
    from fastapi import HTTPException

    loaded_by(GUEST.account_id)
    snap = _snapshot(OWNER)

    async def switch(model, request, subject):
        gpu_arbiter.require_no_foreign_generations()

    monkeypatch.setattr("routes.inference._maybe_auto_switch_model", switch)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(arun_as(OWNER, swap.StudioChat(OWNER.username).reload(snap, None)))
    assert refused.value.status_code == 409


def test_a_picture_somebody_else_is_making_still_counts(monkeypatch, owner_is_answering):
    monkeypatch.setattr("hub.services.models.account_access.foreign_media_generations", lambda _: 1)
    with gpu_arbiter.chat_comes_back():
        assert gpu_arbiter.other_accounts_active(GUEST.account_id) == 1
