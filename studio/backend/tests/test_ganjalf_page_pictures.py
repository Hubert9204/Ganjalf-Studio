# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pictures of a page as files. Asked for a small program and a guide "with pictures of the screens", the
model tried the page at once, and then spent twenty minutes looking for a browser that would write a file."""

import json
import os

import pytest

from core.inference import page_check
from core.inference.agent_tools import apply_plan_mode

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 40


def _taken(name, png = PNG):
    return [{"step": "picture", "problem": None, "name": name, "png": png}]


@pytest.mark.parametrize(
    "value",
    [
        "../a.png",
        "/etc/a.png/../b.png",
        "a/../../b.png",
        ".hidden/a.png",
        "a.html",
        ".png",
        "",
        None,
        3,
    ],
)
def test_a_picture_has_a_name_inside_the_folder(value):
    answer = page_check._read_steps([{"action": "picture", "value": value}])
    assert isinstance(answer, str) and "needs a 'value'" in answer


def test_a_picture_is_written_once_taken_and_again(tmp_path):
    assert page_check._read_steps([{"action": "picture", "value": "./screens/1.png"}]) == [
        {"action": "picture", "target": "", "value": "screens/1.png"}
    ]
    for content in (PNG, PNG + b"new"):
        (told,) = page_check._keep_pictures(str(tmp_path), _taken("screens/1.png", content))
        assert told.startswith("Picture written: screens/1.png")
        assert (tmp_path / "screens" / "1.png").read_bytes() == content


def test_it_never_replaces_something_else_nor_leaves_the_folder(tmp_path):
    inside, outside = tmp_path / "in", tmp_path / "out"
    inside.mkdir()
    outside.mkdir()
    (inside / "notes.png").write_text("not a picture")
    (told,) = page_check._keep_pictures(str(inside), _taken("notes.png"))
    assert "not a PNG" in told and (inside / "notes.png").read_text() == "not a picture"
    os.symlink(outside, inside / "link")
    (told,) = page_check._keep_pictures(str(inside), _taken("link/a.png"))
    assert told.startswith("Not written") and list(outside.iterdir()) == []


def test_who_only_reads_is_not_offered_it():
    from core.inference.page_check import CHECK_PAGE_TOOL

    assert "picture" in json.dumps(CHECK_PAGE_TOOL)
    (tool, *_) = apply_plan_mode([CHECK_PAGE_TOOL])
    assert tool["function"]["name"] == "check_page"
    assert "picture:" not in json.dumps(tool) and "action: picture" not in json.dumps(tool)
    actions = tool["function"]["parameters"]["properties"]["steps"]["items"]["properties"]["action"]
    assert "picture" not in actions["enum"] and "click" in actions["enum"]
    # The shared definition is untouched.
    assert "picture" in json.dumps(CHECK_PAGE_TOOL)


@pytest.mark.skipif(
    os.environ.get("GANJALF_PAGE_CHECK_LIVE") != "1"
    or not page_check.check_page_available(refresh = True),
    reason = "set GANJALF_PAGE_CHECK_LIVE=1 with Playwright and Chromium installed",
)
def test_live_pictures_of_a_page_in_use(tmp_path):
    from PIL import Image

    (tmp_path / "index.html").write_text(
        "<!doctype html><body style='background:#fff'><input id=n><button onclick=\"l.textContent=n.value\">Add"
        "</button><div id=l style='width:200px;height:40px;background:#c00'></div>"
    )
    text = page_check.check_page(
        {
            "path": "index.html",
            "wait_seconds": 0.2,
            "steps": [
                {"action": "picture", "value": "screens/1-empty.png"},
                {"action": "fill", "target": "#n", "value": "Ada"},
                {"action": "click", "target": "text=Add"},
                {"action": "expect", "target": "#l", "value": "Ada"},
                {"action": "picture", "target": "#l", "value": "screens/2-list.png"},
            ],
        },
        str(tmp_path),
    )
    assert "Picture written: screens/1-empty.png" in text
    assert "Picture written: screens/2-list.png" in text
    with Image.open(tmp_path / "screens" / "2-list.png") as shown:
        assert shown.size == (200, 40)


def test_two_equal_pictures_are_pointed_out(tmp_path):
    """Seen live: "the form" and "the list" were the same window twice, taken without a target."""
    steps = [*_taken("form.png"), *_taken("list.png"), *_taken("done.png", PNG + b"x")]
    form, same, other = page_check._keep_pictures(str(tmp_path), steps)
    assert "same picture as form.png" in same and "Give a target" in same
    assert "same picture" not in form + other and (tmp_path / "list.png").exists()
