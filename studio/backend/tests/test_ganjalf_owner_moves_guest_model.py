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
