# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the pictures a chat has looked at take the room they take, not the most one could.

Seen live: a chat of 92,000 tokens with some thirty film frames in it held the whole cache of
128,000, because each frame was reserved 4,224 tokens. The engine's log said 192 to 928. Another
account's first message waited more than five minutes, with the engine free for most of them."""

import base64
import io
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

import routes.inference as inference
from core.inference.llama_admission import LlamaAdmissionConfig, LlamaAdmissionQueue

WINDOW = 128_000


def _picture(width, height):
    file = io.BytesIO()
    Image.new("RGB", (width, height)).save(file, format = "PNG")
    url = "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def _backend(
    count,
    projector = "qwen3vl_merger",
    **more,
):
    return SimpleNamespace(
        base_url = "pictures",
        context_length = WINDOW,
        is_vision = True,
        effective_parallel_slots = 2,
        idle_slot_clearing_active = True,
        _mmproj_projector_type = projector,
        _extra_args = more.pop("extra_args", None),
        count_chat_tokens = Mock(return_value = count),
        _request_reasoning_kwargs = Mock(return_value = {}),
        **more,
    )


def _payload(messages):
    return SimpleNamespace(
        messages = messages,
        max_tokens = None,
        enable_thinking = False,
        reasoning_effort = None,
        preserve_thinking = None,
    )


def _frames(
    number,
    width = 1024,
    height = 576,
):
    picture = _picture(width, height)
    return [{"role": "user", "content": [{"type": "text", "text": "a frame"}, picture]}] * number


def _price(backend, messages):
    return inference._count_gguf_admission_prompt(backend, _payload(messages), messages)


def test_a_picture_is_priced_by_its_size_and_never_under_it():
    price = _price(_backend(0 + 100), _frames(1)) - 100
    # 1024 x 576 is 576 tokens in the engine's log.
    assert 576 <= price <= 576 + 128


def test_an_unknown_projector_or_picture_keeps_the_ceiling():
    ceiling = inference._openai_llama_admission_image_tokens(_backend(1, "somethingelse"))
    assert _price(_backend(100, "somethingelse"), _frames(2)) == 100 + 2 * ceiling
    broken = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    assert _price(_backend(100), [{"role": "user", "content": [broken]}]) == 100 + ceiling
    # The user asks for more than the usual least per picture: how it is resized is not known here.
    asked = _backend(100, extra_args = ["--image-min-tokens", "2048"])
    assert _price(asked, _frames(1)) == 100 + ceiling


def test_a_text_only_model_reserves_nothing_for_pictures():
    blind = _backend(100)
    blind.is_vision = False
    assert _price(blind, _frames(3)) == 100


@pytest.mark.asyncio
async def test_another_account_finds_room_beside_a_chat_full_of_frames():
    long_chat = _frames(33)
    text_only = 72_000
    queue = LlamaAdmissionQueue("pictures")
    config = LlamaAdmissionConfig()

    def reserve(messages, counted):
        backend = _backend(counted)
        tokens = inference._openai_llama_admission_tokens(
            _payload(messages),
            counted_prompt_tokens = _price(backend, messages),
            budget = WINDOW,
            capacity = 2,
            tool_loop = True,
            context_window = WINDOW,
            can_yield = True,
        )
        return queue.reserve(capacity = 2, config = config, tokens = tokens, budget = WINDOW)

    film = reserve(long_chat, text_only)
    calendar = reserve([{"role": "user", "content": "mi fai un calendario?"}], 8_000)
    assert film.lease_nowait() is not None
    assert calendar.lease_nowait() is not None, "it waited for the whole film"
    calendar.lease_nowait().release()
    film.lease_nowait().release()


@pytest.mark.asyncio
async def test_every_round_prices_the_pictures_the_same_way():
    messages = _frames(33)
    backend = _backend(72_000)
    queue = LlamaAdmissionQueue("pictures-round")
    held = queue.reserve(capacity = 2, config = LlamaAdmissionConfig(), tokens = 1000, budget = WINDOW)
    inference._openai_llama_admission_recost(
        held,
        messages,
        request = None,
        llama_backend = backend,
        payload = _payload(messages),
        count_prepared_prompt = True,
    )
    assert 72_000 + 33 * 576 <= queue.snapshot().committed < 100_000
    held.lease_nowait().release()
