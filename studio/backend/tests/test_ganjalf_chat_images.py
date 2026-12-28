# SPDX-License-Identifier: AGPL-3.0-only
"""Asked in a chat for a picture, Ganjalf uses the image model of the Images page: which one, after a restart too."""

from __future__ import annotations

from pathlib import Path

import pytest

import core.inference.media_model_index as index
from core.inference import chat_media_swap as swap
from utils.account_context import OWNER, AccountContext, run_as

GUEST = AccountContext("acct-guest", "guest")
LAUNCHER = Path(__file__).parents[3] / "scripts" / "ganjalf-launch.sh"


@pytest.fixture(autouse = True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.delenv(swap.SWAP_MODEL_ENV, raising = False)
    import utils.openai_auto_switch_settings as settings

    monkeypatch.setattr(settings, "_cache", {})


def _restart(monkeypatch):
    import utils.openai_auto_switch_settings as settings
    monkeypatch.setattr(swap, "_last_image_model", {})
    monkeypatch.setattr(settings, "_cache", {})


def test_the_last_model_is_still_known_after_a_restart(monkeypatch):
    monkeypatch.setattr(index, "available_media_model_ids", lambda task: ["a/One", "b/Two"])
    _restart(monkeypatch)
    # Two models, none ever used: nobody can say which.
    assert run_as(OWNER, swap.default_image_model) is None
    run_as(OWNER, swap.remember_image_model, "b/two")
    _restart(monkeypatch)
    assert run_as(OWNER, swap.default_image_model) == "b/two"
    # Deleted since: it is not proposed any more.
    monkeypatch.setattr(index, "available_media_model_ids", lambda task: ["a/One", "c/Three"])
    assert run_as(OWNER, swap.default_image_model) is None


def test_a_guest_uses_the_owners_model_only_where_it_is_allowed(monkeypatch):
    monkeypatch.setattr(index, "available_media_model_ids", lambda task: ["a/One", "b/Two"])
    run_as(OWNER, swap.remember_image_model, "b/Two")
    _restart(monkeypatch)
    assert run_as(GUEST, swap.default_image_model) == "b/Two"
    # The guest's own choice comes first, and does not change the owner's.
    run_as(GUEST, swap.remember_image_model, "a/One")
    _restart(monkeypatch)
    assert run_as(GUEST, swap.default_image_model) == "a/One"
    assert run_as(OWNER, swap.default_image_model) == "b/Two"
    # The list is of what this account may see.
    monkeypatch.setattr(index, "available_media_model_ids", lambda task: ["c/Three", "d/Four"])
    assert run_as(GUEST, swap.default_image_model) is None


def test_ganjalf_starts_with_pictures_in_chat_and_can_do_without():
    text = LAUNCHER.read_text(encoding = "utf-8")
    assert (
        'export UNSLOTH_CHAT_IMAGE_SWAP="${UNSLOTH_CHAT_IMAGE_SWAP:-${GANJALF_CHAT_IMAGES:-1}}"'
        in text
    )
