# SPDX-License-Identifier: AGPL-3.0-only
"""What a chat is offered does not come and go with each message: a changed list is read again whole."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.inference import skill_mentions
from models.inference import ChatMessage
from routes import inference

FILM = "mi fai un video di 25 secondi per la mia bottega di candele, con la voce e la musica?"
LATER = "bello! fammi anche la versione verticale per le storie di Instagram"


def _payload(*texts):
    messages = []
    for text in texts:
        messages.append(ChatMessage(role = "user", content = text))
        messages.append(ChatMessage(role = "assistant", content = "fatto"))
    return SimpleNamespace(messages = messages[:-1], session_id = None)


@pytest.fixture(autouse = True)
def place(monkeypatch, tmp_path):
    from core.inference import tools
    from core.media import tools as media

    monkeypatch.setattr(tools, "_get_workdir", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(media, "available", lambda: True)
    monkeypatch.setattr("core.games.install.supported", lambda: None)


def _names(offer, *texts):
    return [t["function"]["name"] for t in offer(_payload(*texts))]


def test_the_media_tools_stay_after_a_message_that_does_not_name_them():
    first = inference._media_tools(_payload(FILM))
    assert [t["function"]["name"] for t in first] == ["edit_media", "check_media"]
    assert inference._media_tools(_payload(FILM, "approvo ABC123")) == first
    assert inference._media_tools(_payload(FILM, "approvo ABC123", LATER)) == first
    assert _names(inference._media_tools, "ciao, come stai oggi?") == []


def test_the_game_tool_stays_too():
    asked = "vorrei un videogioco 3d ambientato su un'isola"
    assert _names(inference._game_tools, asked) == ["game_studio"]
    assert _names(
        inference._game_tools, asked, "aggiungi qualche albero in più vicino alla casa"
    ) == ["game_studio"]
    assert _names(inference._game_tools, "scrivimi una ricetta per la cena di stasera") == []


def test_the_guide_of_the_request_is_kept_through_a_message_on_something_else(monkeypatch):
    monkeypatch.setattr(
        skill_mentions,
        "suggest_skill_names",
        lambda text, known, exclude = (): [n for n in ("docx", "pdf") if n in text],
    )

    def guide(*texts):
        messages = [m.model_dump() for m in _payload(*texts).messages]
        return skill_mentions._suggested(messages, [], [])

    asked = "preparami una lettera in formato docx per il condominio"
    assert guide(asked) == guide(asked, "ok") == ["docx"]
    assert guide(asked, "cambia il nome del destinatario in Rossi, per favore") == ["docx"]
    assert guide(asked, "adesso fammi anche la versione in pdf della lettera") == ["pdf"]
    assert guide("ciao, come stai oggi? tutto bene lì?") == []
