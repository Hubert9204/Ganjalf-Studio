# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the stuck shapes of the November model tests, each with a way out."""

import os
import sys
import uuid

from core.inference import stall_guards, thought_loops
from core.inference.tool_loop_controller import ToolLoopController

TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
    for name in ("read_file", "edit_file", "glob", "grep", "terminal")
]


def _controller():
    return ToolLoopController(tools = TOOLS, session_id = str(uuid.uuid4()))


def _run(controller, name, arguments, result):
    decision = controller.prepare_call(
        {"id": "c", "function": {"name": name, "arguments": arguments}}
    )
    if decision.action != "execute":
        return decision, controller.record_noop(decision)
    return decision, controller.record_result(decision, result)


def test_the_same_preamble_round_after_round_ends_the_rounds():
    """L2Radianza-try6: 'Fammi controllare alcuni file aggiuntivi…' 97 times, 174 reads."""
    controller = _controller()
    said = "Fammi controllare alcuni file aggiuntivi per verificare eventuali problemi specifici."
    notes = []
    for n in range(6):
        controller.note_preamble(said)
        _, completion = _run(controller, "read_file", {"path": f"f{n}.java"}, "class A {}")
        notes.append(completion.guard_note)
    assert notes[:2] == ["", ""]
    assert "3 times before a tool call" in notes[2]
    assert "No more tools this turn" in notes[5]
    assert controller.force_final_answer
    # Short or varied preambles never count.
    other = _controller()
    for n in range(8):
        other.note_preamble(
            "Leggo:" if n % 2 else f"Ora apro il file numero {n} per vedere la classe principale"
        )
        _run(other, "read_file", {"path": f"a{n}"}, f"x{n}")
    assert not other.force_final_answer


def test_paging_a_file_in_small_windows_gets_a_search_hint():
    controller = _controller()
    notes = [
        _run(
            controller,
            "read_file",
            {"path": "chatStyles.css", "offset": 455 - 10 * n, "limit": 30},
            "css",
        )[1].guard_note
        for n in range(3)
    ]
    assert notes[:2] == ["", ""] and "grep -n '.bella-settings-panel' chatStyles.css" in notes[2]
    # Big reads are fine.
    assert _run(controller, "read_file", {"path": "x.css", "limit": 400}, "css")[1].guard_note == ""


def test_the_same_no_op_edit_is_not_run_a_third_time():
    """BellaIsBest-try9: six identical edits in a row."""
    controller = _controller()
    same = {"path": "chatInterface.js", "edits": [{"old_string": "a()", "new_string": "a()"}]}
    error = "Error: edit 1 has identical 'old_string' and 'new_string'; nothing to change."
    assert _run(controller, "edit_file", same, error)[0].action == "execute"
    assert _run(controller, "edit_file", same, error)[0].action == "execute"
    decision, completion = _run(controller, "edit_file", same, error)
    assert decision.action == "retired" and completion.result == stall_guards.IDENTICAL_EDIT_REFUSED
    # A real edit still runs.
    real = {"path": "chatInterface.js", "edits": [{"old_string": "a()", "new_string": "b()"}]}
    assert _run(controller, "edit_file", real, "Edited")[0].action == "execute"
    assert not stall_guards.is_identical_edit(real) and stall_guards.is_identical_edit(same)


def test_searches_that_find_nothing_are_put_away():
    """L2Radianza-try7: over 50 globs for Java sources that were not in the folder."""
    controller = _controller()
    notes = []
    for n in range(stall_guards.EMPTY_SEARCH_RETIRE_AT):
        notes.append(
            _run(controller, "glob", {"pattern": f"**/X{n}.java"}, f"No files match **/X{n}.java.")[
                1
            ].guard_note
        )
    assert "8 searches in a row found nothing" in notes[7]
    assert "put away" in notes[-1]
    assert _run(controller, "grep", {"pattern": "x"}, "")[0].action == "retired"
    # A search that finds something starts the count again.
    fresh = _controller()
    for n in range(10):
        _run(fresh, "glob", {"pattern": "*"}, "No files match *." if n != 5 else "a.java")
    assert "glob" not in fresh.retired_tools


def test_an_answer_repeating_itself_is_cut_and_the_model_asked_once(monkeypatch):
    """BellaIsBest-try8: one paragraph 29 times, then 'An error occurred'."""
    sys.path.insert(0, os.path.dirname(__file__))
    import test_llama_cpp_tool_loop as h

    paragraph = (
        "**Risultato finale**: Nessun errore di sintassi trovato nel file `script.js`. "
        "Tuttavia, per completezza, verifico se ci sono problemi con i log `console` o parentesi non chiuse. "
    )
    read = [h._tool_call_sse("read_file", {"path": "script.js"}, "c1"), h._done()]
    looping = [h._sse({"content": paragraph}) for _ in range(40)] + [h._done()]
    final = [h._sse({"content": "Nessun errore: script.js è a posto."}), h._done()]
    backend, payloads = h._backend_and_payloads(monkeypatch, [read, looping, final])
    h._record_tool_calls(monkeypatch, "1\tconsole.log('ok');")
    events = h._run_tool_loop(
        backend,
        [{"role": "user", "content": "verifica script.js"}],
        [{"type": "function", "function": {"name": "read_file"}}],
        max_tool_iterations = 3,
        max_tokens = 4096,
    )
    assert len(payloads) == 3
    sent = payloads[2]["messages"]
    assert sent[-1]["content"] == thought_loops.answer_loop_message()
    assert sent[-2]["role"] == "assistant" and sent[-2]["content"].count("Risultato finale") == 1
    assert any(
        e.get("type") == "status" and "repeating itself" in str(e.get("text")) for e in events
    )


def test_a_first_reply_that_echoes_itself_is_kept_as_cut(monkeypatch):
    """No tool ran yet: the cut reply is the answer, with no extra pass (upstream's echo rule)."""
    sys.path.insert(0, os.path.dirname(__file__))
    import test_llama_cpp_tool_loop as h

    paragraph = "The user wants to see the HTML inline, so I will show the file now. "
    looping = [h._sse({"content": paragraph}) for _ in range(40)] + [h._done()]
    backend, payloads = h._backend_and_payloads(monkeypatch, [looping])
    h._run_tool_loop(
        backend,
        [{"role": "user", "content": "show it"}],
        [{"type": "function", "function": {"name": "read_file"}}],
        max_tool_iterations = 3,
        max_tokens = 4096,
    )
    assert len(payloads) == 1


def test_an_answer_ended_for_repeating_itself_says_so(monkeypatch):
    """Ended with a plain stop, it passed for a whole answer that broke off in the middle of a word."""
    sys.path.insert(0, os.path.dirname(__file__))
    import test_llama_cpp_tool_loop as h

    words = [h._sse({"content": "In quattro_AI. "}) for _ in range(400)] + [h._done()]
    asked = [{"role": "user", "content": "scrivi una guida all'orto"}]
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    # It is taken up from before the slip twice (test_ganjalf_thought_loops.py); one that slips every time ends.
    backend, payloads = h._backend_and_payloads(monkeypatch, [words] * 3)
    events = h._run_tool_loop(backend, asked, tools, max_tool_iterations = 3, max_tokens = 4096)
    assert len(payloads) == 3
    assert [e for e in events if e.get("type") == "quote_cut"] == [
        {"type": "quote_cut", "looped": True}
    ]
    shown = max((e["text"] for e in events if e.get("type") == "content"), key = len)
    assert shown.count("quattro") < 5

    # The same without tools, where nothing stopped it at all.
    backend, _ = h._backend_and_payloads(monkeypatch, [words])
    plain = list(backend.generate_chat_completion(messages = asked, max_tokens = 4096))
    assert {"type": "quote_cut", "looped": True} in plain
    assert max(len(one) for one in plain if isinstance(one, str)) < 1700


def _creative_loop():
    from core.inference.tool_loop_controller import ToolLoopController

    names = ("view_image", "creative_suite", "creative_cad")
    tools = [{"type": "function", "function": {"name": n, "parameters": {}}} for n in names]
    loop = ToolLoopController(tools = tools, auto_heal_tool_calls = True)

    def go(name, arguments):
        import json

        function = {"name": name, "arguments": json.dumps(arguments)}
        call = loop.prepare_call({"id": "a", "type": "function", "function": function})
        if call.action == "execute":
            loop.record_result(call, "ok")
        else:
            loop.record_noop(call)
        return call

    return loop, go


def test_a_picture_can_be_looked_at_again_after_each_creative_change():
    loop, go = _creative_loop()
    for step in range(5):
        assert go("creative_suite", {"steps": [step]}).action == "execute"
        assert go("view_image", {"path": "page.png"}).action == "execute"
    assert go("view_image", {"path": "page.png"}).action == "duplicate"  # nothing new to see
    assert not loop.force_final_answer


def test_one_wrong_tool_name_does_not_end_the_work():
    loop, go = _creative_loop()
    first = go("render_page", {"page": 1})
    assert first.action == "disabled" and "creative_suite" in first.noop_result
    assert not loop.force_final_answer
    go("render_page", {"page": 1})
    assert "final answer" in go("render_page", {"page": 1}).noop_result
    assert loop.force_final_answer


def _edited(tmp_path, monkeypatch, **arguments):
    from core.inference import tools
    monkeypatch.setattr(tools, "_get_workdir", lambda _s: str(tmp_path))
    return tools._edit_file(arguments, session_id = "s")


SCRIPT = "\n".join(f"var value_{i} := {i}" for i in range(300))


def test_a_long_edit_says_how_it_ends(tmp_path, monkeypatch):
    target = tmp_path / "main.gd"
    target.write_text("start\n", encoding = "utf-8")
    long_lines = "\n".join(["x" * 180] * 90)
    for old, new, end in (("start", SCRIPT, "var value_299 := 299"), (SCRIPT, long_lines, "x")):
        said = _edited(
            tmp_path,
            monkeypatch,
            path = "main.gd",
            edits = [{"old_string": old, "new_string": new}],
        )
        assert said.startswith("Edited main.gd (1 replacement)"), said
        assert "all you sent was written; it ends with: " in said and said.endswith(f"{end})")
        assert len(said) < 4600


def test_a_text_cut_by_a_quote_is_told_with_the_way_to_go_on(tmp_path, monkeypatch):
    """Seen live: a quote without its backslash ended the text inside the JSON of 'edits'."""
    cut = SCRIPT + '\n\t_flash("Fermati del tutto nella stazione!'
    for path, how in (
        ("a.gd", {"edits": [{"old_string": "", "new_string": cut}]}),
        ("b.gd", {"content": cut}),
    ):
        said = _edited(tmp_path, monkeypatch, path = path, **how)
        assert "stops in the middle of a line" in said and "Fermati del tutto" in said
        assert (tmp_path / path).read_text(encoding = "utf-8") == cut
    whole = _edited(tmp_path, monkeypatch, path = "c.gd", content = SCRIPT)
    assert whole.startswith("Created c.gd (300 lines)") and "middle of a line" not in whole


def test_one_replacement_is_sent_as_plain_text(tmp_path, monkeypatch):
    """Added to a file with 'edits', 200 lines of a game stopped at the quote after ["C."""
    from core.plugins.hooks import claude_tool

    target = tmp_path / "main.gd"
    target.write_text("start\n#__MORE__\n", encoding = "utf-8")
    piece = 'var voices := [\n\t["C", "Class"],\n]\n'
    one = {"path": "main.gd", "old_string": "#__MORE__\n", "new_string": piece}
    assert _edited(tmp_path, monkeypatch, **one).startswith("Edited main.gd (1 replacement)")
    assert target.read_text(encoding = "utf-8") == "start\n" + piece
    named, sent = claude_tool("edit_file", one, None)
    assert named == "Edit" and sent["new_string"] == piece
    for extra in ({"content": "x"}, {"edits": [{"old_string": "a", "new_string": "b"}]}):
        assert "only one of the three" in _edited(tmp_path, monkeypatch, **one, **extra)
    # Nothing to replace was said: that is not "write the file again".
    said = _edited(tmp_path, monkeypatch, path = "main.gd", new_string = "x")
    assert said.startswith("Error") and "old_string" in said
    assert target.read_text(encoding = "utf-8") == "start\n" + piece


def test_a_whole_file_goes_in_content(tmp_path, monkeypatch):
    target = tmp_path / "main.gd"
    assert _edited(tmp_path, monkeypatch, path = "main.gd", content = "a\nb\n").startswith("Created")
    assert "__FILES__" in _edited(tmp_path, monkeypatch, path = "new.gd", content = "a")
    said = _edited(tmp_path, monkeypatch, path = "main.gd", content = 'say("ciao")\n' * 3)
    assert said.startswith("Wrote main.gd again (3 lines; it had 2)"), said
    assert target.read_text(encoding = "utf-8") == 'say("ciao")\n' * 3
    # Nothing is written by a call that makes no sense, or that would only empty the file.
    for wrong in (
        {"content": ""},
        {"content": 5},
        {"content": 'say("ciao")\n' * 3},
        {"content": "x", "edits": [{"old_string": "say", "new_string": "z"}]},
        {},
    ):
        assert _edited(tmp_path, monkeypatch, path = "main.gd", **wrong).startswith("Error"), wrong
    assert target.read_text(encoding = "utf-8") == 'say("ciao")\n' * 3
    outside = _edited(tmp_path, monkeypatch, path = "../out.gd", content = "x")
    assert outside.startswith("Error") and not (tmp_path.parent / "out.gd").exists()


def test_a_whole_file_in_content_is_seen_by_hooks():
    from core.plugins import hooks
    seen = hooks.claude_tool("edit_file", {"path": "a.py", "content": "x"}, "/w")
    assert seen == ("Write", {"file_path": "/w/a.py", "content": "x"})
