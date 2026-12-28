"""Ganjalf: a thought that repeats itself is recognised (from a real Qwen3.6 35B-A3B session)."""

import json
import sys
from pathlib import Path

from core.inference import thought_loops

# The length-continuation tests' fake llama-server, reused for the cut thought.
sys.path.insert(0, str(Path(__file__).resolve().parent))

LOOP = (
    "Actually, I think the issue might be that the terrain mesh is being created but the terrain "
    "mesh is not being added to the scene because createTerrainMesh() is failing silently.\n\n"
    "This should work. But maybe the issue is that the terrain mesh is too large and the camera "
    "can't see it.\n\n"
    "OK, I'm going in circles. Let me just check if the 3D rendering is working by adding a "
    "simple colored cube to the scene and seeing if it's visible.\n\n"
)
HONEST = (
    "The error says drawMinimap reads getContext of null. The minimap canvas is created in "
    "initUI, which runs after the constructor asks for it. Moving initUI before the first frame "
    "fixes the order. Then the loop no longer throws, so the 3D scene keeps rendering. "
    "I will read Game.ts around the constructor to confirm where initUI is called from. "
    "If it is called later, I move it up and run check_page again to see the errors gone. "
    "The terrain size is fine at 512 units; the camera far plane is 1000, so it is visible. "
    "Lights are added before the first render, so the scene is lit."
)


def test_the_real_loop_is_caught():
    assert thought_loops.is_looping("Let me look at the scene setup.\n" + LOOP * 5)


def test_a_thought_that_moves_on_is_not():
    assert not thought_loops.is_looping(HONEST * 1)
    assert not thought_loops.is_looping(LOOP)  # once is a thought, not a loop
    # A recap of one earlier line in a long, varied thought is not a loop either.
    varied = " ".join(
        f"Step {i}: change line {i * 7} of Game.ts and rerun the check." for i in range(60)
    )
    assert not thought_loops.is_looping(varied + " " + LOOP)


# From the Gemma 4 26B-A4B answer of 14 December (QA B-024): 30,000 characters of real work, then
# this block, word for word, until the answer was 40,650 characters long.
GEMMA_LOOP = (
    "Wait, I'll check if `r.raw(8)` in the current code might be correct if `fly_run/fly_walk` "
    "are `i32`?\nIf they are `i32` (4 bytes), then 2 * 4 = 8 bytes.\n"
    "And the remaining 4 shorts (8 bytes) would be `r.raw(8)`.\n"
    "Total = 4 (run/walk/swim) + 2 (fly) + 4 (raw) = 4*4 + 2*4 + 8 = 32 bytes.\n"
    "If the server writes 8 shorts (16 bytes), then the `i32` theory is wrong.\n"
    "We read 4 (run/walk/swim) = 8 bytes.\nWe read 2 (fly) = 4 bytes.\nWe need 4 more bytes.\n"
    "`r.raw(4)` is 4 bytes.\n\nYes.\n\nI'll apply the edit.\n\n"
)


def test_a_loop_after_a_long_honest_thought_is_caught():
    long_work = " ".join(
        f"Offset {i * 2} holds field {i} of the packet, read as u16 by line {140 + i} of the parser."
        for i in range(400)
    )
    assert len(long_work) > 30_000
    assert thought_loops.is_looping(long_work + "\n" + GEMMA_LOOP * 8)
    # The same long work alone, or with the block once, is not a loop.
    assert not thought_loops.is_looping(long_work)
    assert not thought_loops.is_looping(long_work + "\n" + GEMMA_LOOP)


def test_the_note_keeps_each_idea_once_and_the_message_asks_for_facts():
    note = thought_loops.loop_progress(LOOP * 6)
    assert note.count("going in circles") == 1
    message = thought_loops.loop_message()
    assert "console.log" in message and "read" in message


def test_the_tool_loop_cuts_the_circling_thought_and_asks_for_action(monkeypatch):
    from test_length_truncated_reasoning_continuation import (
        _done,
        _make_backend,
        _run,
        _sse,
        _texts,
    )

    payloads: list[dict] = []
    # The server would go on for minutes; the loop stops reading once the circle is clear.
    circling = [_sse({"reasoning_content": LOOP}) for _ in range(40)] + [_done()]
    backend = _make_backend(
        monkeypatch,
        [circling, [_sse({"content": "Reading Game.ts now."}), _done()]],
        payloads,
    )

    events = _run(backend)

    assert len(payloads) == 2
    second = json.dumps(payloads[1]["messages"])
    assert "going in circles (the same sentences" in second
    assert payloads[1]["chat_template_kwargs"]["enable_thinking"] is False
    assert "Reading Game.ts now." in "".join(_texts(events, "content"))


# What Qwen4 wrote in the guide to a kitchen garden, on 28 December 2026.
STUTTER = "In pratica si divide l'orto in quattroAI — in quattro_AI. " + "In quattro_AI. " * 30


def test_a_few_words_over_and_over_are_a_loop_too():
    guide = "La scelta delle varietà: pomodori, zucchine e fagioli bastano a una famiglia. "
    asked = "scrivi una guida all'orto familiare"
    assert not thought_loops.is_looping(guide + STUTTER)
    assert thought_loops.answer_is_looping(guide + STUTTER, asked)
    assert thought_loops.answer_is_looping(guide + "la la la, " * 40, asked)


def test_what_only_looks_like_one_is_not():
    for fine in (
        "| a | b |\n" + "| --- | --- |\n" * 40,
        "x = [" + "0.0000, " * 200 + "]",
        "-" * 900,
        "\n".join(f"{n}. La voce numero {n} dell'elenco" for n in range(60)),
        "In quattro aiuole. " * 5,
    ):
        assert not thought_loops.stutters(fine)
    # Asked for: that is the answer.
    lines = "Devo fare i compiti. " * 100
    assert not thought_loops.stutters(lines, "scrivi 100 volte: devo fare i compiti")


def test_the_users_last_words_are_found():
    messages = [
        {"role": "user", "content": "prima"},
        {"role": "assistant", "content": "sì"},
        {"role": "user", "content": [{"type": "text", "text": "dopo"}, {"type": "image_url"}]},
        {"role": "tool", "content": "x"},
    ]
    assert thought_loops.asked_in(messages) == "dopo"
    assert thought_loops.asked_in([]) == ""
