# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: ask_user (AskUserQuestion), read_file on notebooks, PDFs and images, the project
memory file (first 200 lines / 25 KB), and async plugin hooks."""

from __future__ import annotations

import json
import time

import pytest

from core.inference import agent_tools, project_memory, tools


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(root))
    return root


def run(name, arguments):
    return tools.execute_tool(name, arguments, session_id = "s1")


# --- ask_user -------------------------------------------------------------------------------


def test_ask_user_ends_the_turn_and_waits_for_the_answer():
    from core.inference.tool_loop_controller import ToolLoopController

    assert tools.is_always_safe_tool("ask_user")
    controller = ToolLoopController(tools = [agent_tools.ASK_USER_TOOL, agent_tools.READ_FILE_TOOL])
    arguments = {"question": "Which engine?", "options": [{"label": "Three.js"}, "Babylon"]}
    decision = controller.prepare_call(
        {"id": "a1", "function": {"name": "ask_user", "arguments": arguments}}
    )
    reply = run("ask_user", arguments)
    assert reply.startswith(agent_tools.AWAITING_ANSWER_TAG)
    controller.record_result(decision, reply)
    assert controller.force_final_answer and controller.awaiting_user
    assert controller.active_tools() == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"options": ["a", "b"]},
        {"question": "Which?", "options": ["only one"]},
        {"question": "Which?", "options": ["a", "b", "c", "d", "e"]},
        {"question": "Which?", "options": ["same", "same"]},
    ],
)
def test_ask_user_needs_a_question_and_two_to_four_answers(arguments):
    assert run("ask_user", arguments).startswith("Error")


def test_ask_user_is_offered_with_the_code_tools_but_not_to_sub_agents():
    assert "ask_user" in {t["function"]["name"] for t in agent_tools.code_agent_tools()}
    assert "ask_user" in agent_tools.PLAN_MODE_TOOL_NAMES
    assert "ask_user" not in {t["function"]["name"] for t in tools.ALL_TOOLS}


# --- read_file: notebooks, PDFs, images ----------------------------------------------------


def test_read_file_shows_a_notebook_with_its_outputs(project):
    notebook = {
        "metadata": {"kernelspec": {"language": "python"}},
        "cells": [
            {"cell_type": "markdown", "source": ["# Sales\n", "Monthly totals"]},
            {
                "cell_type": "code",
                "execution_count": 3,
                "source": "df = load()\ndf.sum()",
                "outputs": [
                    {"output_type": "stream", "text": ["loaded 12 rows\n"]},
                    {
                        "output_type": "execute_result",
                        "data": {"text/plain": "4200", "image/png": "AAA"},
                    },
                    {"output_type": "error", "ename": "KeyError", "evalue": "'x'"},
                ],
            },
        ],
    }
    (project / "sales.ipynb").write_text(json.dumps(notebook))
    text = run("read_file", {"path": "sales.ipynb"})
    for piece in (
        "# %% Cell 1 (markdown)",
        "Monthly totals",
        "# %% Cell 2 (code) [3]",
        "```python",
        "df.sum()",
        "loaded 12 rows",
        "4200",
        "(image output: image/png)",
        "KeyError: 'x'",
    ):
        assert piece in text, piece
    assert "\t" in text.splitlines()[0]  # numbered like any file
    paged = run("read_file", {"path": "sales.ipynb", "offset": 4, "limit": 2})
    assert "continue with offset=6" in paged
    (project / "broken.ipynb").write_text("{not json")
    assert run("read_file", {"path": "broken.ipynb"}).startswith("Error")


def test_read_file_describes_an_image_and_points_at_view_image(project):
    from PIL import Image

    Image.new("RGB", (64, 32)).save(project / "shot.png")
    text = run("read_file", {"path": "shot.png"})
    assert "PNG, 64x32 px" in text and "view_image" in text


def test_read_file_reads_a_pdf_by_pages(project):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    for number in range(1, 4):
        page = doc.new_page()
        page.insert_text((72, 72), f"Chapter {number} text")
    doc.save(str(project / "book.pdf"))
    doc.close()
    text = run("read_file", {"path": "book.pdf"})
    assert "--- Page 1 ---" in text and "Chapter 3 text" in text and "(pages 1-3 of 3)" in text
    second = run("read_file", {"path": "book.pdf", "pages": "2"})
    assert "Chapter 2 text" in second and "Chapter 1" not in second
    assert run("read_file", {"path": "book.pdf", "pages": "9"}).startswith("Error")
    assert run("read_file", {"path": "book.pdf", "pages": "x-y"}).startswith("Error")


# --- project memory ------------------------------------------------------------------------


def test_project_memory_loads_the_first_200_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(project_memory, "_project_folder", lambda session: str(tmp_path))
    assert "MEMORY.md is empty so far" in project_memory.memory_note("project:p")
    folder = tmp_path / ".ganjalf" / "memory"
    folder.mkdir(parents = True)
    (folder / "MEMORY.md").write_text("".join(f"- note {i}\n" for i in range(1, 260)))
    note = project_memory.memory_note("project:p")
    assert "- note 200" in note and "- note 201" not in note and "is cut here" in note
    (folder / "MEMORY.md").write_text("## Build\n- npm run dev starts it\n")
    note = project_memory.memory_note("project:p")
    assert note.startswith("PROJECT MEMORY") and "npm run dev starts it" in note
    assert "is cut here" not in note
    monkeypatch.setenv("GANJALF_AUTO_MEMORY", "0")
    assert project_memory.memory_note("project:p") == ""


def test_project_memory_caps_bytes_and_ignores_links(tmp_path, monkeypatch):
    monkeypatch.setattr(project_memory, "_project_folder", lambda session: str(tmp_path))
    folder = tmp_path / ".ganjalf" / "memory"
    folder.mkdir(parents = True)
    (folder / "MEMORY.md").write_text("x" * 100 + "\n" + "y" * 30_000 + "\n")
    note = project_memory.memory_note("project:p")
    assert "x" * 100 in note and "y" * 100 not in note and "is cut here" in note
    secret = tmp_path / "secret.txt"
    secret.write_text("TOKEN=abc")
    (folder / "MEMORY.md").unlink()
    (folder / "MEMORY.md").symlink_to(secret)
    assert "TOKEN" not in project_memory.memory_note("project:p")


def test_no_project_no_memory():
    assert project_memory.memory_note(None) == ""
    assert project_memory.memory_note("plain-chat") == ""


# --- async hooks ---------------------------------------------------------------------------


def test_async_hooks_are_kept_and_never_waited_for(tmp_path, monkeypatch):
    from core.plugins import hooks
    from core.plugins.inspect import _merge_hooks

    merged: dict = {}
    warnings: list = []
    _merge_hooks(
        merged,
        {
            "PostToolUse": [
                {
                    "matcher": "Edit",
                    "hooks": [
                        {"type": "command", "command": "run-tests", "async": True},
                        {"type": "command", "command": "wake", "asyncRewake": True},
                    ],
                }
            ]
        },
        "hooks.json",
        warnings,
    )
    assert merged["PostToolUse"][0]["hooks"] == [
        {"type": "command", "command": "run-tests", "async": True}
    ]
    assert warnings and "asyncRewake" in warnings[0]

    def slow_run(
        plugin,
        hook,
        event,
        payload,
        cwd,
        outcome,
        cancel_event = None,
    ):
        time.sleep(0.3)
        outcome.context.append(f"[{plugin}] 3 tests failed")
        outcome.blocked = True  # an async hook cannot block

    monkeypatch.setattr(hooks, "_run_one", slow_run)
    monkeypatch.setattr(
        hooks,
        "_all_hooks",
        lambda: {"PostToolUse": [("demo", "Edit", {"command": "run-tests", "async": True})]},
    )
    started = time.monotonic()
    result = hooks.after_tool(
        "edit_file",
        {"path": "a.py", "edits": [{"old_string": "a", "new_string": "b"}]},
        "Edited a.py",
        session_id = "chat-1",
        workdir = str(tmp_path),
    )
    assert time.monotonic() - started < 0.25
    assert result == "Edited a.py"
    deadline = time.monotonic() + 5
    while not hooks._has_async_context("chat-1") and time.monotonic() < deadline:
        time.sleep(0.05)
    # The next tool result of the same chat carries what the hook said.
    monkeypatch.setattr(hooks, "_all_hooks", lambda: {})
    later = hooks.after_tool(
        "read_file", {"path": "a.py"}, "1\tb", session_id = "chat-1", workdir = str(tmp_path)
    )
    assert later.endswith("Plugin hook feedback:\n[demo] 3 tests failed")
    assert hooks.take_async_context("chat-1") == []


def test_async_hook_output_reaches_the_next_prompt(monkeypatch):
    from core.plugins import hooks

    monkeypatch.setattr(hooks, "_all_hooks", lambda: {})
    with hooks._pending_lock:
        hooks._pending_async["chat-2"] = ["[demo] The build finished."]
    text = hooks.prompt_context(
        [{"role": "user", "content": "next"}], session_id = "chat-2", workdir = "/tmp"
    )
    assert text == "Plugin hooks:\n[demo] The build finished."
    assert (
        hooks.prompt_context(
            [{"role": "user", "content": "x"}], session_id = "chat-2", workdir = "/tmp"
        )
        is None
    )
