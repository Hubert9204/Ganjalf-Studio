# SPDX-License-Identifier: AGPL-3.0-only
"""The model is reminded of the user's language only when it has just written in another one."""

import sys
from pathlib import Path

import pytest
from core.inference.user_language import language_of, slipped_note

sys.path.insert(0, str(Path(__file__).parent))  # the other tests' helpers

REAL_REQUEST = (
    "Agisci come un Senior Game Designer. Voglio che tu crei un gioco sparatutto con tre classi, un hub "
    "centrale e una zona di pattuglia; le armi devono avere statistiche casuali."
)


@pytest.mark.parametrize(
    "text, expected",
    [
        (REAL_REQUEST, "Italian"),
        ("Ora scrivo il modulo loot (RNG puro, separato dalla logica di gioco).", "Italian"),
        ("The data tables are all in place. Now I'm going to build the world: an alien planet.", "English"),
        ("Next is `game.json` — entities, enemies, and base items. After that, we'll create the module.", "English"),
        ("Ahora voy a crear el mundo del juego con una zona segura para los jugadores.", "Spanish"),
        ("Maintenant je vais créer le monde avec une zone sûre pour les joueurs et des ennemis.", "French"),
        ("Jetzt erstelle ich die Welt mit einer sicheren Zone für die Spieler und den Feinden.", "German"),
        ("ok", None),
        ("```python\nfor the in is are of that: pass\n```", None),
        ("Blender 5.3.1, Godot 4.8", None),
    ],
)  # fmt: skip
def test_the_language_of_a_text(text, expected):
    assert language_of(text) == expected


def test_a_note_in_another_language_is_pointed_out():
    chat = [
        {"role": "user", "content": REAL_REQUEST},
        {"role": "assistant", "content": "Comincio."},
        {"role": "user", "content": "ok vai"},
    ]
    note = slipped_note(
        "Next up is the combat module: the view model, the ammo and the recoil.", chat
    )
    assert "Italian" in note and "English" in note
    assert (
        slipped_note("Ora passo al modulo di combattimento, con le munizioni e il rinculo.", chat)
        is None
    )
    # It says which words: a bare "the user writes in Italian, you wrote in English" was read backwards.
    assert "Next up is the combat module" in note
    # And it says it in that language too: said only in English, a model went on in English.
    assert "scrivi all'utente in italiano" in note
    assert slipped_note("", chat) is None
    thought = "<think>The user is asking for the next module, so I will do it now.</think>\n"
    assert (
        slipped_note(thought + "Ora passo al modulo, con le munizioni e il rinculo.", chat) is None
    )


def test_the_summary_of_a_long_chat_is_not_the_users_language():
    """After a compaction a model went on in English for ten messages, and nobody told it."""
    from core.inference import cloud_compaction

    summary = cloud_compaction.summary_block(
        "The user asked for a train and this is what is there."
    )
    chat = [
        {"role": "user", "content": summary},
        {"role": "assistant", "content": cloud_compaction.SUMMARY_ACK},
        {
            "role": "user",
            "content": "fai fare la revisione del gioco: e' davvero come te l'avevo chiesto?",
        },
    ]
    note = slipped_note("The mountain has now become a pointed peak with a large snow cap.", chat)
    assert note and "Italian" in note
    # Too short to tell: nothing is said, rather than taking the summary for the user.
    chat[-1] = {"role": "user", "content": "ok vai"}
    assert slipped_note("Ora la montagna ha una punta e la neve cade per davvero.", chat) is None


def test_nothing_is_said_when_the_users_language_is_unknown():
    assert (
        slipped_note(
            "Now I'm going to build the world for the players.", [{"role": "user", "content": "go"}]
        )
        is None
    )


def test_the_users_message_may_have_parts():
    chat = [
        {"role": "user", "content": [{"type": "text", "text": REAL_REQUEST}, {"type": "image_url"}]}
    ]
    assert slipped_note("Now I'm going to build the world for the players.", chat)


def test_after_a_slip_every_tool_says_it_again(monkeypatch):
    """Seen live: corrected once, five tools later the model told the user in English that it had finished."""
    from test_llama_cpp_tool_loop import (
        _backend_and_payloads,
        _done,
        _record_tool_calls,
        _run_tool_loop,
        _sse,
        _tool_call_sse,
    )

    def step(said, code):
        return [_sse({"content": said}), _tool_call_sse("python", {"code": code}, code), _done()]

    italian = "Ora passo al modulo di combattimento, con le munizioni e il rinculo."
    streams = [
        step(italian, "print(1)"),
        step("The film is ready and I will now check that the sound is there.", "print(2)"),
        step(italian, "print(3)"),
        [_sse({"content": "Fatto."}), _done()],
    ]
    backend, payloads = _backend_and_payloads(monkeypatch, streams)
    _record_tool_calls(monkeypatch, "ok")
    _run_tool_loop(
        backend,
        [{"role": "user", "content": REAL_REQUEST}],
        [{"type": "function", "function": {"name": "python"}}],
        max_tool_iterations = 5,
    )
    results = [m["content"] for m in payloads[-1]["messages"] if m["role"] == "tool"]
    reminder = "scrivi all'utente in italiano"
    # Whoever never slips is never reminded.
    assert [reminder in text for text in results] == [False, True, True]
    assert "you just wrote" in results[1] and "you just wrote" not in results[2]


# ---- the answer that begins in another language -------------------------------------------------------------

ENGLISH = "The model is correct. Now, I'll check the spacing of the holes in the script:"
ITALIAN = "Il modello è giusto. Ora controllo la distanza dei fori nello script:"


def _answers(
    monkeypatch,
    streams,
    payloads,
    asked = REAL_REQUEST,
    **kwargs,
):
    from test_length_truncated_reasoning_continuation import (
        _WEB_SEARCH_TOOL,
        _done,
        _finish,
        _make_backend,
        _sse,
    )

    def stream(
        thought,
        words,
        call = None,
        ends = "",
    ):
        out = [_sse({"reasoning_content": thought})] if thought else []
        out += [_sse({"content": words[i : i + 5]}) for i in range(0, len(words), 5)]
        if call:
            out.append(
                _sse(
                    {"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": call}]}
                )
            )
        return [*out, _finish(ends or ("tool_calls" if call else "stop")), _done()]

    backend = _make_backend(monkeypatch, [stream(*one) for one in streams], payloads)
    from core.inference import tools

    monkeypatch.setattr(tools, "execute_tool", lambda *a, **k: "found it")
    kwargs.setdefault("thread_id", "t")
    return list(
        backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": asked}],
            tools = [_WEB_SEARCH_TOOL],
            enable_thinking = True,
            max_tool_iterations = 6,
            **kwargs,
        )
    )


def _page(events):
    return "".join(e["text"] for e in events if e.get("type") == "content")


def test_an_answer_begun_in_another_language_is_said_again_from_its_thought(monkeypatch):
    """Seen live again and again: reminded at every tool, one sentence of two was still in English."""
    payloads: list[dict] = []
    call = {"name": "web_search", "arguments": '{"query": "fori"}'}
    events = _answers(
        monkeypatch,
        [
            ("I should look at the holes.", ENGLISH),
            ("", ITALIAN, call),
            ("Done.", "Ecco, il gancio è pronto e regge anche se qualcuno ci si appoggia."),
        ],
        payloads,
    )
    page = _page(events)
    assert "The model is" not in page and ITALIAN in page
    assert any(e.get("type") == "tool_end" for e in events)
    assert len(payloads) == 3 and payloads[1]["continue_final_message"] is True
    going_on = payloads[1]["messages"][-1]
    assert going_on["role"] == "assistant" and not going_on["content"]
    assert going_on["reasoning_content"] == (
        "I should look at the holes.\n\nAdesso scrivo all'utente in italiano."
    )
    # What it said and the call are one turn, with nothing of the sentence that was dropped.
    assert "continue_final_message" not in payloads[2]
    assert "The model is" not in str(payloads[2]["messages"])
    turn = next(m for m in payloads[2]["messages"] if m.get("tool_calls"))
    assert ITALIAN in turn["content"]


@pytest.mark.parametrize(
    "words, asked, options",
    [
        (ITALIAN, REAL_REQUEST, {}),
        # Asked for in another language, by a program, or too short to tell.
        (ENGLISH, REAL_REQUEST + " Rispondi in inglese.", {}),
        (
            ENGLISH,
            "Come si traduce questa frase che ho scritto per il lavoro? Il modello è giusto.",
            {},
        ),
        (ENGLISH, REAL_REQUEST, {"thread_id": None}),
        ("Done.", REAL_REQUEST, {}),
        ("STL, STEP, PDF: 3 file. " * 9, REAL_REQUEST, {}),
    ],
)
def test_other_answers_are_shown_as_they_come(monkeypatch, words, asked, options):
    payloads: list[dict] = []
    events = _answers(monkeypatch, [("I think.", words)], payloads, asked, **options)
    assert len(payloads) == 1 and _page(events).endswith(words)


def test_the_notes_of_a_thought_that_was_cut_are_no_answer(monkeypatch):
    """Seen live from the tunnel: a thought cut and gone on with thinking off, and two pages of what it was thinking,
    in English and with half a tool call, stood as the answer."""
    payloads: list[dict] = []
    call = {"name": "web_search", "arguments": '{"query": "fori"}'}
    cut = ("I should look at the holes.", "", None, "length")
    events = _answers(
        monkeypatch, [cut, ("", ENGLISH), ("", ITALIAN, call), ("Ok.", ITALIAN)], payloads
    )
    page = _page(events)
    assert len(payloads) == 4 and "The model is" not in page and ITALIAN in page
    told = payloads[1]["messages"][-1]
    assert told["role"] == "user" and "the user reads every word" in told["content"]
    assert "scrivi all'utente in italiano" in told["content"]
    again = payloads[2]["messages"][-1]
    assert again["role"] == "user" and "was taken away" in again["content"]
    assert "The model is" not in str(payloads[2]["messages"])


def test_told_once_the_words_are_shown_whatever_they_are(monkeypatch):
    payloads: list[dict] = []
    cut = ("I should look at the holes.", "", None, "length")
    events = _answers(monkeypatch, [cut, ("", ENGLISH), ("", ENGLISH)], payloads)
    assert len(payloads) == 3 and _page(events).endswith(ENGLISH)


def test_said_again_in_the_same_language_it_is_left_as_it_is(monkeypatch):
    payloads: list[dict] = []
    events = _answers(monkeypatch, [("I think.", ENGLISH), ("", ENGLISH)], payloads)
    assert len(payloads) == 2
    # The page is told the whole text so far each time.
    assert [e["text"] for e in events if e.get("type") == "content"][-1].count("The model is") == 1


def _long_call(monkeypatch, *, stopped: bool) -> list[dict]:
    """A thought, a sentence too short to tell its language, and a long program."""
    from core.inference.llama_cpp import _LlamaStreamCancelled
    from test_llama_cpp_tool_loop import _done, _make_backend, _sse

    def call(**delta):
        return _sse({"tool_calls": [{"index": 0, **delta}]})

    first = [
        _sse({"reasoning_content": "Next, the Word program."}),
        _sse({"content": "Ora il programma "}),
        _sse({"content": "in Word:"}),
        call(id = "c1", type = "function", function = {"name": "python", "arguments": '{"code": "'}),
        call(function = {"arguments": "print(1)\\n" * 60}),
    ]
    if not stopped:
        first += [call(function = {"arguments": '"}'}), _done()]
    backend = _make_backend(monkeypatch, [first, [_sse({"content": "Fatto."}), _done()]], [])
    if stopped:

        def until_stopped(
            response,
            _cancel_event,
            first_token_deadline = None,
        ):
            yield from response.chunks
            raise _LlamaStreamCancelled

        monkeypatch.setattr(backend, "_iter_text_cancellable", until_stopped)
    monkeypatch.setattr("core.inference.tools.execute_tool", lambda *a, **k: "ok")
    return list(
        backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": REAL_REQUEST}],
            tools = [{"type": "function", "function": {"name": "python"}}],
            max_tool_iterations = 2,
            thread_id = "t",
        )
    )


@pytest.mark.parametrize("stopped", [False, True])
def test_a_short_sentence_before_a_tool_is_said_before_its_card(monkeypatch, stopped):
    """Held until its language could be told, it was never shown; and a Stop during the call sent
    the whole turn after the card, with the English thought and its tags as words of the answer."""
    events = _long_call(monkeypatch, stopped = stopped)
    kinds = [e["type"] for e in events]
    card = kinds.index("tool_start")
    said = [e["text"] for e in events[:card] if e["type"] == "content"]
    assert said[-1] == "<think>Next, the Word program.</think>Ora il programma in Word:"
    after = [e["text"] for e in events[card:] if e["type"] == "content"]
    assert after == ([] if stopped else ["Fatto."])
