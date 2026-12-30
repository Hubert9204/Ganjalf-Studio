"""Ganjalf: what a studio's tool made is offered on its card (core/inference/made_files.py)."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import pytest

from core.inference import made_files, tools
from core.inference.tool_loop_controller import strip_result_for_model

FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "src"


def _ran(
    monkeypatch,
    tmp_path,
    name,
    answer,
    made = (),
    old = (),
):
    def write(names, when = None):
        for one in names:
            path = tmp_path / one
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_bytes(b"12345")
            if when:
                os.utime(path, (when, when))

    write(old, 1000)
    # ctime cannot be set: the files that were there are older than the call because it "begins" later.
    begins = time.time() + (5 if old else 0)

    def run(*_args, **_kwargs):
        write(made, begins + 1)
        return answer

    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(tmp_path))
    monkeypatch.setattr(tools, "_execute_tool_in_creative", run)
    monkeypatch.setattr(tools.time, "time", lambda: begins)
    result = tools.execute_tool(name, {}, session_id = "s")
    row = result.partition("\n__FILES__:")[2]
    return result, [entry["name"] for entry in json.loads(row)] if row else []


def test_a_film_can_be_opened_from_its_card(monkeypatch, tmp_path):
    """Seen live: after forty minutes of work, the page had the path as text and nothing to press."""
    said = (
        "Pipeline done. Film: deliver/lume-v2.mp4 (asset lume-v2); quality control passed.\n"
        "edit: renders/draft.mp4\nqc: frames in qc/frames/cut-1.png\ndelivery: delivered deliver/lume-v2.mp4"
    )
    made = ("deliver/lume-v2.mp4", "renders/draft.mp4", "qc/frames/cut-1.png")
    result, files = _ran(monkeypatch, tmp_path, "creative_pipeline", said, made)
    assert files == ["deliver/lume-v2.mp4"]
    assert strip_result_for_model(result, "creative_pipeline") == said


def test_the_apps_own_previews_are_not_offered(monkeypatch, tmp_path):
    """Seen live: a leaflet of four pages, and fifteen previews on the page beside the PDF."""
    from core.creative.apps import suite

    folder = tmp_path / suite.OUTPUT
    folder.mkdir(parents = True)
    preview = suite._preview(folder, str(tmp_path), [b"12345"])
    pdf, page = f"{suite.OUTPUT}/foglio.pdf", f"{suite.OUTPUT}/pagina1.png"
    said = json.dumps({"files": [preview, pdf, page], "steps": [{"preview": preview}]})
    assert (tmp_path / preview).is_file()
    assert _ran(monkeypatch, tmp_path, "creative_suite", said, [pdf, page])[1] == [pdf, page]


@pytest.mark.parametrize(
    "said, name",
    [
        ('{"file": "conti/profilo di velocità.png"}', "conti/profilo di velocità.png"),
        ("Saved firmware.hex.", "firmware.hex"),
        ("Saved firmware/a/src/main.cpp.", "firmware/a/src/main.cpp"),
        ("Saved wiring/a/a.kicad_sch.", "wiring/a/a.kicad_sch"),
        ("The part: `cad/mensola.step`, 12 faces", "cad/mensola.step"),
        ("Wrote (relazione.pdf)", "relazione.pdf"),
    ],
)
def test_the_name_is_found_however_the_tool_writes_it(monkeypatch, tmp_path, said, name):
    assert _ran(monkeypatch, tmp_path, "engineering", said, [name])[1] == [name]


def test_only_what_the_call_made_is_offered(monkeypatch, tmp_path):
    (tmp_path.parent / "fuori.pdf").write_text("x")
    said = "Read foto.png, made titolo.png; see ../fuori.pdf, /etc/x.pdf and manca.pdf"
    files = _ran(monkeypatch, tmp_path, "creative_app", said, ["titolo.png"], ["foto.png"])[1]
    assert files == ["titolo.png"]


def test_other_tools_and_other_envelopes_are_left_alone(monkeypatch, tmp_path):
    assert _ran(monkeypatch, tmp_path, "web_search", "a.pdf", ["a.pdf"])[1] == []
    said = "a.pdf\n__MCP_IMAGES__:[]"
    assert _ran(monkeypatch, tmp_path, "engineering", said, ["a.pdf"])[0] == said


def test_the_page_knows_the_same_tools():
    source = (FRONTEND / "components/assistant-ui/sandbox-files.ts").read_text(encoding = "utf-8")
    block = re.search(
        r"STUDIO_FILE_TOOLS: ReadonlySet<string> = new Set\(\[(.*?)\]\)", source, re.S
    )[1]
    assert set(re.findall(r'"(\w+)"', block)) == made_files.STUDIO_FILE_TOOLS
