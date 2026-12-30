# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a film asked for in an ordinary project (core/creative/start.py)."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from core.creative import protect, start  # noqa: E402
from core.inference import tools  # noqa: E402
from storage import creative_db, studio_db  # noqa: E402
from utils.account_context import AccountContext, run_as  # noqa: E402

FILM = (
    "ciao! ho una piccola pasticceria a Lecce. mi servirebbe un video di 25 secondi da mettere su "
    "youtube, con 5 scene, una voce di donna e una musica allegra. fammi vedere lo storyboard!"
)


@pytest.mark.parametrize(
    "text",
    [
        FILM,
        "mi fai un filmatino di 15 secondi per gli auguri, con una musica allegra?",
        "un videino per instagram con la musica",
        "I need a 30 second promo video for my bakery, with music and a voice-over",
        "Necesito un vídeo de 20 segundos para Instagram con música",
        "Ich brauche ein Video für meinen Laden, 20 Sekunden, mit Musik",
        "パン屋の宣伝動画を作って。30秒、音楽つき",
        "сделай рекламный ролик на 20 секунд с музыкой",
        "un video per il sito della pasticceria, venti secondi, con una voce che racconta e la musica",
    ],
)
def test_who_asks_for_a_film(text):
    assert start.wanted(text)


@pytest.mark.parametrize(
    "text",
    [
        "Scrivi uno script python che taglia un video in scene di 10 secondi",
        "Fix the video player component: the music does not stop",
        "correggi il bug del download dei video da youtube",
        "che ore sono a Tokyo?",
        "il video che ti ho mandato non si apre",
    ],
)
def test_who_does_not(text):
    assert not start.wanted(text)


@pytest.fixture
def project(tmp_path, monkeypatch):
    made = []

    def make(project_id, folder = None):
        root = tmp_path / project_id
        with studio_db.get_connection() as conn:
            conn.execute(
                "INSERT INTO chat_projects (id, name, created_at, updated_at, root_path, working_folder) "
                "VALUES (?, ?, 1, 1, ?, ?)",
                (project_id, "Dolce Nina", str(root), folder),
            )
            conn.commit()
        (root / "sandbox").mkdir(parents = True)
        made.append(project_id)
        return f"project-{project_id}", str(root / "sandbox")

    yield make
    with studio_db.get_connection() as conn:
        for project_id in made:
            for table, key in (
                ("creative_snapshots", "project_id"),
                ("creative_projects", "project_id"),
                ("chat_projects", "id"),
            ):
                conn.execute(f"DELETE FROM {table} WHERE {key} = ?", (project_id,))
        conn.commit()
    protect.forget_cache()


def test_the_first_creative_tool_makes_the_project_a_creative_one(project, monkeypatch):
    session, workdir = project("start-1")
    Path(workdir, "note.txt").write_text("mia", encoding = "utf-8")
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: workdir)
    assert start.offered(FILM, session) and not protect.is_creative(workdir)
    out = tools.execute_tool("creative_pipeline", {"action": "status"}, session_id = session)
    assert "not a Creative Studio project" not in out
    assert protect.is_creative(workdir) and creative_db.get("start-1") is not None
    assert Path(workdir, "creative.json").is_file()
    assert Path(workdir, "note.txt").read_text(encoding = "utf-8") == "mia"
    # Again changes nothing.
    before = Path(workdir, "creative.json").read_bytes()
    start.ensure(session, workdir)
    assert Path(workdir, "creative.json").read_bytes() == before


def test_a_folder_of_the_user_is_not_changed_unasked(project, tmp_path):
    session, workdir = project("start-2", folder = str(tmp_path / "foto"))
    assert not start.offered(FILM, session)
    start.ensure(session, workdir)
    assert not protect.is_creative(workdir) and os.listdir(workdir) == []


def test_only_the_owner_starts_it(project):
    session, workdir = project("start-3")
    other = AccountContext("a" * 32, "alice")
    assert not run_as(other, start.offered, FILM, session)
    run_as(other, start.ensure, session, workdir)
    assert not protect.is_creative(workdir)


def test_the_chat_gets_the_tools_or_is_told_where(project, monkeypatch, tmp_path):
    from core.media import tools as media_tools
    from routes import inference

    session, workdir = project("start-4")
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: workdir)
    monkeypatch.setattr(media_tools, "available", lambda: True)
    said = types.SimpleNamespace(
        role = "user", model_dump = lambda include: {"role": "user", "content": FILM}
    )

    def ask(session_id):
        payload = types.SimpleNamespace(session_id = session_id, messages = [said])
        creative = [t["function"]["name"] for t in inference._creative_tools(payload)]
        return creative, inference._media_tools(payload)[0]["function"]["description"]

    names, described = ask(session)
    assert "creative_pipeline" in names and "Creative Studio" not in described
    names, described = ask("some-chat")
    assert names == [] and "create a project" in described
    # The definition every other chat shares is untouched.
    assert "Creative Studio" not in media_tools.EDIT_MEDIA_TOOL["function"]["description"]
    chosen, _ = project("start-5", folder = str(tmp_path / "foto"))
    names, described = ask(chosen)
    assert names == [] and "this project's menu" in described


TRAILER = (
    "vorrei un trailer di un minuto e mezzo per un film inventato: un vecchio guardiano che vive da solo in un "
    "faro. senza voce, solo musica originale e qualche scritta. mi serve per youtube. inventa tutto tu"
)


@pytest.mark.parametrize("full_access", [False, True])
def test_a_plain_chat_is_told_where_in_its_instructions_too(monkeypatch, tmp_path, full_access):
    """Read only in a tool's description, a trailer was begun as drawings and sounds computed in Python."""
    from core.media import tools as media_tools
    from routes import inference

    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(tmp_path))
    monkeypatch.setattr(media_tools, "available", lambda: True)
    said = types.SimpleNamespace(
        role = "user", model_dump = lambda include: {"role": "user", "content": TRAILER}
    )
    payload = types.SimpleNamespace(session_id = "some-chat", messages = [said])

    def instructions(offered):
        return inference._build_tool_action_nudge(
            tools = [tools.TERMINAL_TOOL, *offered],
            model_name = "Qwen4-35B-A3B",
            full_access = full_access,
            full_access_only = full_access,
        )

    assert "create a project" in instructions(inference._media_tools(payload))
    assert "Creative Studio" not in instructions(media_tools.TOOLS)
    # Another account's projects have no Creative Studio: it is not sent to look for one.
    guest = AccountContext("b" * 32, "bob")
    assert "Creative Studio" not in instructions(run_as(guest, inference._media_tools, payload))


def test_the_reviewer_of_the_storyboard_is_told_a_clip_is_a_clip():
    """It was given a clip as "picture" and sent a right storyboard back as "only a still image"."""
    from core.creative.pipeline import request

    doc = {
        "assets": [
            {"id": "v", "kind": "video", "generation": {"params": {"prompt": "flour falls"}}},
            {"id": "i", "kind": "image", "path": "hands.png"},
        ],
        "scenes": [{"id": "s1", "asset": "v"}, {"id": "s2", "asset": "i"}],
    }
    said = request.film(doc)
    assert '"real_moving_video_clip": "flour falls"' in said
    assert '"still_picture": "hands.png"' in said


def test_becoming_a_creative_project_does_not_change_the_agents_the_model_reads(
    project, monkeypatch
):
    """The first message named no specialists, the second one did: the head of the prompt changed and 21
    thousand tokens were read again, 55 s, to answer "approvo"."""
    from routes import inference

    session, workdir = project("start-5")
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: workdir)

    def offered(text):
        said = types.SimpleNamespace(
            role = "user", model_dump = lambda include: {"role": "user", "content": text}
        )
        payload = types.SimpleNamespace(session_id = session, messages = [said])
        return [agent["id"] for agent in inference._agents_to_offer(payload)]

    assert "creative-graphics" not in offered("che ore sono?")
    first = offered(FILM)
    assert "creative-graphics" in first
    start.ensure(session, workdir)
    assert protect.is_creative(workdir) and offered(FILM + " approvo 85NEJH") == first


def test_the_reviewer_reads_thousands_as_thousands():
    """ "8.030 kWh" in an Italian film was sent back as eight and a bit."""
    from core.creative.pipeline import request

    doc = {
        "brief": {"language": "it"},
        "scenes": [
            {
                "id": "s1",
                "duration_seconds": 4.125,
                "voice_text": "8.030 persone, 1.250.000 euro e 1.500,50.",
                "card": {"title": "Il 1.5.2026", "line": "3.14, v1.200, 10.0000 e 0.125"},
            }
        ],
    }
    asked = request.question(["siamo in 8.030"], doc)
    assert "[1] siamo in 8030" in asked and '"seconds": 4.125' in asked
    assert "8030 persone, 1250000 euro e 1500,50." in asked
    assert "Il 1.5.2026" in asked and "3.14, v1.200, 10.0000 e 0.125" in asked
    doc["brief"]["language"] = "en"
    assert "siamo in 8.030" in request.question(["siamo in 8.030"], doc)
