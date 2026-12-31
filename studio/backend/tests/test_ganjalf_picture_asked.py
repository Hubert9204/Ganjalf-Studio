# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a picture asked for in a chat whose Images button is off (core/creative/picture.py)."""

from types import SimpleNamespace

import pytest

from core.creative import picture


@pytest.mark.parametrize(
    "text",
    [
        "mi fai un disegno ad acquerello di una torta con le candeline, da mettere sull'invito?",
        "crea la copertina per una canzoncina, con un gatto che suona",
        "disegna un'illustrazione per la mia fiaba",
        "draw me a picture of a fox in the snow",
        "make a watercolor of our house by the lake",
        "Hazme un dibujo de un dragón",
        "Fais-moi une aquarelle d'un phare",
        "Mach mir ein Bild von einem Leuchtturm",
        "нарисуй и создай картинку с котом",
        "猫の絵を作って",
    ],
)
def test_who_asks_for_a_picture(text):
    assert picture.wanted(text)


@pytest.mark.parametrize(
    "text",
    [
        "fai un grafico delle vendite",
        "crea il disegno tecnico quotato della staffa",
        "descrivi questa immagine e fai un riassunto",
        "scrivi uno script che ridimensiona le foto",
        "make an svg icon of a fox",
        "mi fai un video di 20 secondi per instagram con cinque scene e le immagini?",
        "che ore sono?",
    ],
)
def test_who_does_not(text):
    assert not picture.wanted(text)


def _chat(
    text,
    enabled,
    session = "s1",
):
    said = SimpleNamespace(
        role = "user", model_dump = lambda include: {"role": "user", "content": text}
    )
    return SimpleNamespace(messages = [said], session_id = session, enabled_tools = enabled)


def test_the_tool_is_offered_where_a_picture_is_asked_and_only_in_the_apps_own_chats():
    from routes import inference

    offered = inference._with_a_picture_asked_for
    asks = "mi fai un disegno di un gatto?"
    assert offered(_chat(asks, ["terminal", "python"])) == ["terminal", "python", "generate_image"]
    assert offered(_chat(asks, ["terminal", "generate_image"])) == ["terminal", "generate_image"]
    assert offered(_chat("quanto fa 2+2?", ["terminal"])) == ["terminal"]
    # The code tools are off, or a client that names its own tools: nothing is added.
    assert offered(_chat(asks, ["web_search"])) == ["web_search"]
    assert offered(_chat(asks, ["terminal"], session = None)) == ["terminal"]
