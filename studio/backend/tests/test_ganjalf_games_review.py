# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: a game is compared with the user's own words before it is made into a program."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.games import install, review, service  # noqa: E402
from core.plugins import agents  # noqa: E402
from test_ganjalf_games import make_game as made_game, needs_kit, workdir  # noqa: E402,F401

SAID = [
    {"role": "user", "content": "vorrei un gioco: una ragazza cerca tre campane su un'isola"},
    {"role": "assistant", "content": "Comincio."},
    {"role": "user", "content": "ok"},
    {"role": "user", "content": [{"type": "text", "text": "anzi, le campane fanne quattro"}]},
]


def make_game(tmp_path: Path) -> Path:
    game = made_game(tmp_path)
    (game / "project.godot").write_text("", "utf-8")
    return game


def reply(*points) -> str:
    items = [
        {"id": i, "asked": asked, "status": status, "reason": reason}
        for i, (asked, status, reason) in enumerate(points, 1)
    ]
    return (
        "Plan p: 1/1 tasks completed.\nVISUAL_QC: "
        + json.dumps(items, ensure_ascii = False)
        + "\nRESULT: done"
    )


KNIGHT = ("è una ragazza", "failed", "si vede un cavaliere in armatura")
BELLS = ("quattro campane", "passed", "nei dati ce ne sono quattro")
FUN = ("divertente", "unverified", "")


def test_the_users_words_are_kept_with_the_game(tmp_path):
    game = make_game(tmp_path)
    said = review.remember(game, SAID)
    assert said == [
        "vorrei un gioco: una ragazza cerca tre campane su un'isola",
        "anzi, le campane fanne quattro",
    ]
    # Another chat, days later: it knows only its own message.
    later = [{"role": "user", "content": "aggiungi un cane che segue la protagonista"}]
    assert review.remember(game, later) == [*said, later[0]["content"]]
    assert review.remember(game, None)[0] == said[0]


def test_only_a_finished_verdict_is_read():
    assert review.verdict(reply(KNIGHT))[0]["reason"] == KNIGHT[2]
    assert review.verdict(reply(KNIGHT).replace("1/1", "0/1")) is None
    assert review.verdict("Plan p: 1/1 tasks completed.\nit looks fine") is None
    assert review.verdict(reply(("", "passed", "x"), ("b", "perfect", "x"))) is None


def test_the_reviewer_is_there_only_where_there_is_a_game(tmp_path):
    assert review.agent_for(str(tmp_path)) == [] and review.agent_for(None) == []
    make_game(tmp_path)
    assert review.AGENT in {a["id"] for a in agents.available_agents(str(tmp_path))}
    assert review.AGENT not in {
        a["id"] for a in agents.available_agents(str(tmp_path), listing = True)
    }
    assert review.AGENT in agents.VISUAL_REVIEWERS


def test_the_sheet_a_reviewer_must_open_is_recognised():
    task = review.question(["x"], "{}", f"isola/{review.SHEET}", ["start"])
    assert agents.sheets_named(task) == {f"isola/{review.SHEET}"}
    assert agents.sheets_named("Open renders/variants/v-1/qc/frames/review-2.jpg now") == {
        "renders/variants/v-1/qc/frames/review-2.jpg"
    }
    assert agents.sheets_named(
        "Open every sheet: qc/subjects/sheet-1.jpg, qc/subjects/sheet-2.jpg."
    ) == {
        "qc/subjects/sheet-1.jpg",
        "qc/subjects/sheet-2.jpg",
    }


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """The game tools without the engine: what is asked of it, and a picture for every shot."""
    from PIL import Image

    game = make_game(tmp_path)
    jobs: list[dict] = []

    def run(
        job,
        workdir,
        seconds,
        cancel_event = None,
    ):
        jobs.append(job)
        if job["do"] == "export":
            return {"ok": True, "files": []}
        out = game / "pictures"
        out.mkdir(exist_ok = True)
        Image.new("RGB", (640, 360), "green").save(out / "sheet.png")
        named = [str(out / f"{s['name']}.png") for s in job["steps"] if s.get("name")]
        return {"ok": True, "pictures": named, "sheet": str(out / "sheet.png")}

    monkeypatch.setattr(service, "_run", run)
    monkeypatch.setattr(install, "installed", lambda: {"version": "x"})
    monkeypatch.setattr(install, "refreshable", lambda: False)
    return tmp_path, game, jobs


def export(
    work: Path,
    answer,
    conversation = SAID,
    **arguments,
) -> tuple[dict, list[dict]]:
    asked: list[dict] = []

    def ask(plan: dict) -> str:
        asked.append(plan)
        return answer

    result = service.run("export", str(work), {**arguments}, conversation = conversation, ask = ask)
    return result, asked


def test_what_was_not_asked_for_is_not_exported_until_it_is_said_why(engine):
    work, game, jobs = engine
    result, asked = export(work, reply(KNIGHT, BELLS, FUN))
    assert result["ok"] is False and "not_exported" in result
    assert result["asked_and_missing"] == [{"asked": KNIGHT[0], "found": KNIGHT[2]}]
    task = asked[0]["tasks"][0]
    assert (
        task["agent"] == review.AGENT
        and "tre campane" in task["task"]
        and "quattro" in task["task"]
    )
    assert [j["do"] for j in jobs] == ["probe"]
    assert jobs[0]["steps"][0]["do"] == "model"  # who is played, from all sides
    # The same game again: the verdict stands, nobody is asked twice.
    result, asked = export(work, "", anyway = "la modella la vuole lui così")
    assert not asked and result["ok"] and result["reviewed"]["asked_and_missing"]
    assert "Say plainly what is missing" in result["next"] and "only they can say" in result["next"]
    assert [j["do"] for j in jobs] == ["probe", "export"]


def test_a_repaired_game_is_judged_again(engine):
    work, game, _jobs = engine
    assert export(work, reply(KNIGHT))[0]["ok"] is False
    data = json.loads((game / "game.json").read_text("utf-8"))
    data["player"]["model"] = "adventurers/Rogue"
    (game / "game.json").write_text(json.dumps(data), "utf-8")
    result, asked = export(work, reply((KNIGHT[0], "passed", "ora si vede una ragazza"), BELLS))
    assert asked and result["ok"] and "asked_and_missing" not in result["reviewed"]


@pytest.mark.parametrize("answer", ["Error: no model", "Plan p: 0/1 tasks completed."])
def test_a_reviewer_that_cannot_work_does_not_hold_the_game_back(engine, answer):
    work, _game, _jobs = engine
    result, _ = export(work, answer)
    assert result["ok"] and "once more" in result["not_reviewed"]


def test_without_the_users_words_nothing_is_invented(engine):
    work, _game, jobs = engine
    result, asked = export(work, reply(KNIGHT), conversation = None)
    assert result["ok"] and not asked and [j["do"] for j in jobs] == ["export"]


@needs_kit
def test_the_reviewers_sheet_is_taken_by_the_engine(workdir):
    seen: list[str] = []

    def ask(plan: dict) -> str:
        seen.append(plan["tasks"][0]["task"])
        return reply(KNIGHT)

    service.run("new", workdir, {"title": "Isola"}, conversation = SAID)
    result = service.run("review", workdir, {}, conversation = SAID, ask = ask)
    assert result["asked_and_missing"][0]["found"] == KNIGHT[2]
    assert (Path(workdir) / "Isola" / review.SHEET).stat().st_size > 20_000
    assert "who-is-played" in seen[0] and "adventurers/Knight" in seen[0]


def _png() -> bytes:
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (8, 8)).save(out, "PNG")
    return out.getvalue()


def test_why_there_is_no_verdict_is_said_as_it_is(tmp_path):
    """A model that sees was told it could not: its verdict had only been cut off."""
    game = tmp_path / "g"
    game.mkdir()
    (tmp_path / "p.png").write_bytes(_png())
    judged = lambda report: review.judge(  # noqa: E731
        str(tmp_path),
        game,
        ["una bambina con la spada"],
        lambda steps: {"ok": True, "sheet": str(tmp_path / "p.png")},
        [{"do": "shot", "name": "start"}],
        lambda plan: report,
    )
    judge = lambda report: judged(report)["skipped"]  # noqa: E731
    assert "cannot see" in judge(
        "Error: visual QC needs an active vision model with image input enabled"
    )
    cut = (
        'Plan p: 1/1 tasks completed.\nVISUAL_QC: [{"id": 1, "asked": "una bambina", "status": "fai'
    )
    assert "not complete" in judge(cut)
    # What was judged before the cut is not lost, and the game is judged again the next time.
    more = cut.replace('"fai', '"failed", "reason": "un cavaliere"}, {"id": 2, "asked": "le cam')
    assert judged(more)["points"][0]["reason"] == "un cavaliere"
    assert not (game / review.VERDICT).exists()


def test_who_is_played_is_told_by_somebody_who_does_not_know_who_it_should_be(tmp_path):
    """Knowing that a girl was asked for, the author and the reviewer both saw one in a closed helmet.
    Asked only what it saw, the same model answered: "toy knight", "cannot tell"."""
    game = make_game(tmp_path)
    pictures = game / "pictures"
    pictures.mkdir(exist_ok = True)
    asked = []
    seen = '{"looks_like": "cannot tell", "a_stranger_would_call_it": "toy knight"}'

    def ask(plan):
        asked.append(plan["tasks"][0]["task"])
        if plan["tasks"][0]["id"] == "witness":
            return f"Plan p: 1/1 tasks completed.\nSEEN: {seen}\nRESULT: done"
        return reply(KNIGHT)

    def take(steps):
        for step in steps:
            (pictures / f"{step['name']}.png").write_bytes(_png())
        return {"ok": True, "sheet": str(pictures / "who-is-played.png")}

    first = [{"do": "shot", "name": "start"}]
    points = review.judge(str(tmp_path), game, ["una ragazza con la spada"], take, first, ask)[
        "points"
    ]
    assert points[0]["status"] == "failed"
    blind, judge = asked
    assert "ragazza" not in blind and "girl" in blind  # among the answers it may give, nothing more
    assert agents.sheets_named(blind) == {f"{game.name}/pictures/review-2.jpg"}
    assert "toy knight" in judge and "una ragazza con la spada" in judge
    # A witness that says nothing useful takes nothing away from the review.
    assert review.witness(game, lambda plan: "Error: no model") == ""


def test_the_reviewer_sees_the_data_the_author_added(tmp_path):
    """A game kept classes and loot in a file of its own: judged from game.json alone, all was missing."""
    (tmp_path / "game").mkdir()

    def write(name, value):
        (tmp_path / name).write_text(json.dumps(value), encoding = "utf-8")

    write("game.json", {"title": "V", "perks": {"rapida": {"dps": 1}}})
    write("game/balance.json", {"sottoclassi": {"fuoco": {"x": 1}}, "rarita": ["comune", "exotic"]})
    write("game/unused.json", {"astronave": 1})
    write("package.json", {"kit": 1})
    (tmp_path / "game" / "game.gd").write_text(
        'var b = load_json("res://game/balance.json")\nfunc usa_super():\n\tpass\n',
        encoding = "utf-8",
    )
    said = review.facts(tmp_path)
    assert "rapida" in said and "fuoco" in said and "exotic" in said and "usa_super" in said
    assert "astronave" not in said and "kit" not in said


def test_a_long_table_shows_all_its_names(tmp_path):
    table = {f"arma_{i}": {"descrizione": "x" * 60, "danno": i, "peso": i} for i in range(200)}
    (tmp_path / "loot.json").write_text(
        json.dumps({"armi": table, "ultima": {"exotic": 1}}), encoding = "utf-8"
    )
    (tmp_path / "a.gd").write_text('"loot.json"', encoding = "utf-8")
    said = review.facts(tmp_path)
    assert "arma_0" in said and "exotic" in said and len(said) < 10_000


def test_who_is_played_is_photographed_as_in_the_game(tmp_path):
    """The bare model shows every weapon it owns: a girl with a sword was judged an archer."""
    sword = {"hold": ["adventurers/sword_1handed"]}
    game = {
        "player": {"model": "adventurers/Rogue", "hold": ["Knife"], "weapon": "s", "tint": "#fff"},
        "items": {"s": sword, "b": {"name": "pane"}},
    }

    def first():
        (tmp_path / "game.json").write_text(json.dumps(game), encoding = "utf-8")
        return review.steps(tmp_path, [{"do": "shot", "name": "start"}])[0]

    assert first()["hold"] == sword["hold"] and first()["tint"] == "#fff"
    game["player"]["weapon"] = "b"
    assert first()["hold"] == ["Knife"]
    del game["player"]["hold"], game["items"]
    assert first()["hold"] == []
