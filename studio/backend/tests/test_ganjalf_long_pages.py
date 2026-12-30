# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A long web page is read in parts, and Wikipedia is asked by name. On 30 December a chat after a libretto got the
first 16,000 characters and no way to the rest: it tried curl, then Python, then the terminal, all refused, and every
Wikipedia article answered 429."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

for _dir in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from core.inference import tools
from core.inference.tool_loop_controller import canonical_tool_call_key
from test_web_fetch_content_encoding import _FakeResp, _serve

_LINES = [f"Line {n} of an invented play." for n in range(4000)]
_NEXT = re.compile(r"\n\n\.\.\. \(truncated, \d+ chars total\. To read on, .* offset (\d+)\.\)$")


def _read_all(monkeypatch, body: bytes, kind: str) -> tuple[str, int]:
    monkeypatch.setattr(
        tools, "_validate_and_resolve_host", lambda host, port: (True, "", ["93.184.216.34"])
    )
    text, offset, parts = "", 0, 0
    while parts < 60:
        _serve(monkeypatch, [_FakeResp(body, {"Content-Type": kind}, step = 1 << 20)])
        arguments = {"url": "https://example.com/play"} | ({"offset": offset} if offset else {})
        part = tools.execute_tool("web_search", arguments)
        parts += 1
        more = _NEXT.search(part)
        if more is None:
            return text + part, parts
        assert len(part) <= tools._MAX_PAGE_CHARS, "the result's own cap would cut the note"
        text += part[: more.start()]
        offset = int(more[1])
    raise AssertionError("never reached the end")


def test_every_line_of_a_long_text_is_reached_once(monkeypatch):
    text, parts = _read_all(monkeypatch, "\n".join(_LINES).encode(), "text/plain")
    assert parts > 3
    assert text.split("\n") == _LINES


def test_a_long_page_with_links_is_counted_on_one_text(monkeypatch):
    rows = "".join(f'<p><a href="/line/{n}">{line}</a></p>' for n, line in enumerate(_LINES))
    page = f"<!doctype html><html><body><main><h1>Play</h1>{rows}</main></body></html>"
    text, parts = _read_all(monkeypatch, page.encode(), "text/html")
    assert parts > 3
    assert re.findall(r"Line (\d+) of", text) == [str(n) for n in range(len(_LINES))]


def test_a_long_pdf_goes_past_the_first_part(monkeypatch):
    from core.rag.parsers import Page

    pages = [
        Page(text = f"Scene {n} " + "x" * 3000, page_number = n, char_count = 3010) for n in range(1, 31)
    ]
    monkeypatch.setattr(
        "core.rag.parsers.parse_pdf_bytes", lambda data, *, max_pages = None: (pages, 30)
    )
    text, parts = _read_all(monkeypatch, b"%PDF-1.7 invented", "application/pdf")
    assert parts > 3
    assert re.findall(r"Scene (\d+) ", text) == [str(n) for n in range(1, 31)]


def test_a_place_past_the_end_says_so(monkeypatch):
    _serve(monkeypatch, [_FakeResp(b"short", {"Content-Type": "text/plain"})])
    said = tools.execute_tool("web_search", {"url": "https://example.com/a", "offset": 900})
    assert said == "(The page ends at character 5: there is nothing from 900 on.)"


def test_the_next_part_is_not_the_same_call_again():
    def key(**arguments):
        said = {"url": "https://example.com/a", **arguments}
        return canonical_tool_call_key("web_search", tools.canonicalize_web_search_arguments(said))

    assert key(offset = 15840) != key() != key(offset = 31680)
    assert key(offset = "15840") == key(offset = 15840)


@pytest.mark.parametrize("said", [0, -5, None, True, "", "the end", 1.5, [1]])
def test_a_place_that_is_none_reads_from_the_top(said):
    arguments = {"url": "https://example.com/a", "offset": said}
    assert tools.canonicalize_web_search_arguments(arguments) == {"url": "https://example.com/a"}


@pytest.mark.parametrize(
    "address, named",
    [
        ("https://it.wikipedia.org/wiki/Opera", True),
        ("https://upload.wikimedia.org/a.svg", True),
        ("https://wikidata.org/wiki/Q1", True),
        ("https://example.com/wikipedia.org", False),
        ("https://notwikipedia.org/", False),
        ("https://wikipedia.org.example.com/", False),
    ],
)
def test_wikimedia_is_told_who_is_asking(monkeypatch, address, named):
    sent = _serve(monkeypatch, [_FakeResp(b"text", {"Content-Type": "text/plain"})])
    tools.execute_tool("web_search", {"url": address})
    said = sent[0]["User-agent"]
    assert (said == tools._WIKIMEDIA_USER_AGENT) is named
    assert named or said in tools._USER_AGENTS


def test_the_name_does_not_follow_a_redirect_elsewhere(monkeypatch):
    import urllib.error
    from email.message import Message

    moved = Message()
    moved["Location"] = "https://example.com/there"
    sent = _serve(
        monkeypatch,
        [
            urllib.error.HTTPError("https://it.wikipedia.org/a", 302, "Found", moved, None),
            _FakeResp(b"text", {"Content-Type": "text/plain"}),
        ],
    )
    tools.execute_tool("web_search", {"url": "https://it.wikipedia.org/a"})
    assert sent[0]["User-agent"] == tools._WIKIMEDIA_USER_AGENT
    assert sent[1]["User-agent"] in tools._USER_AGENTS
