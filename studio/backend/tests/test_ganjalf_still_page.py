# SPDX-License-Identifier: AGPL-3.0-only
"""A notice that was just made is looked at without asking; a page that can do something asks."""

import pytest

from core.inference import tools
from state.tool_policy import needs_tool_confirmation

NOTICE = (
    '<!DOCTYPE html><html lang="it"><head><meta charset="utf-8"><title>Gita</title><style>@page { size: A4; }\n'
    "h1 { color: #222; } /* big */</style></head><body><h1>🚌 Gita</h1><img src='pullman.png'>€ 29,90</body></html>"
)


def asks(
    folder,
    page: str,
    name = "a.html",
    mode = "auto",
    **more,
) -> bool:
    (folder / "a.html").write_text(page, encoding = "utf-8")
    return needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = mode,
        name = "check_page",
        arguments = {"path": name, **more},
        session_id = "chat",
    )


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(tmp_path))
    return tmp_path


def test_a_notice_is_looked_at_without_asking(folder):
    assert not asks(folder, NOTICE)
    assert not asks(folder, NOTICE, wait_seconds = 1)
    assert asks(folder, NOTICE, mode = "ask")


@pytest.mark.parametrize(
    "piece",
    [
        "<script>1</script>",
        "<SCRIPT src=a.js></SCRIPT>",
        "<svg onload='x()'></svg>",
        "<img src=x onerror=x()>",
        "<img src='https://example.com/?a=1'>",
        "<img src=//example.com/a.png>",
        "<img srcset = 'http://example.com/a.png 2x'>",
        "<iframe src='b.html'></iframe>",
        "<object data='b.html'></object>",
        "<embed src='b.html'>",
        "<link rel=stylesheet href='b.css'>",
        "<link rel=dns-prefetch href='//a.example.com'>",
        "<base href='https://example.com/'>",
        "<meta http-equiv=refresh content='0;url=https://example.com'>",
        "<a href='javascript:x()'>a</a>",
        "<style>@import 'b.css';</style>",
        "<style>b { background: url(https://example.com/a) }</style>",
        "<style>b { background: u\\72l(https://example.com/a) }</style>",
        "<style>b { background: image-set('https://example.com/a' 1x) }</style>",
        "<a href='&#106;avascript:x()'>a</a>",
    ],
)
def test_what_does_or_fetches_something_asks(folder, piece):
    assert asks(folder, NOTICE.replace("<h1>", piece + "<h1>"))


def test_a_step_an_address_and_another_place_ask(folder, tmp_path_factory):
    assert asks(folder, NOTICE, evaluate = "fetch('https://example.com')")
    assert asks(folder, NOTICE, steps = [{"action": "click", "text": "Gita"}])
    assert asks(folder, NOTICE, name = "https://example.com/a.html")
    assert asks(folder, NOTICE, name = "file:///etc/a.html")
    assert asks(folder, NOTICE, name = "missing.html")
    outside = tmp_path_factory.mktemp("other") / "b.html"
    outside.write_text(NOTICE, encoding = "utf-8")
    (folder / "link.html").symlink_to(outside)
    assert asks(folder, NOTICE, name = "link.html") and asks(folder, NOTICE, name = str(outside))
    (folder / "c.html").write_bytes(NOTICE.encode("utf-16"))
    assert asks(folder, NOTICE, name = "c.html")
