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
