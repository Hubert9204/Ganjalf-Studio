# SPDX-License-Identifier: AGPL-3.0-only
"""The model is reminded of the user's language only when it has just written in another one."""

import pytest
from core.inference.user_language import language_of, slipped_note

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
    assert slipped_note("", chat) is None
    thought = "<think>The user is asking for the next module, so I will do it now.</think>\n"
    assert (
        slipped_note(thought + "Ora passo al modulo, con le munizioni e il rinculo.", chat) is None
    )


def test_a_language_the_user_has_just_used_is_no_slip():
    chat = [
        {"role": "user", "content": REAL_REQUEST},
        {"role": "assistant", "content": "Fatto."},
        {"role": "user", "content": "This is what I get from the log and there is an error in it."},
    ]
    assert slipped_note("Ora passo al modulo, con le munizioni e il rinculo.", chat) is None
    assert slipped_note("Ahora voy a poner las luces y el sonido, con una puerta más.", chat)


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
