# SPDX-License-Identifier: AGPL-3.0-only
"""A long request through Cloudflare is answered in the end; every other one is as before."""

import asyncio
import base64
import json

import pytest

from utils.late_answer import LateAnswerMiddleware

ASKED = [(b"x-ganjalf-waits", b"1"), (b"cf-ray", b"1")]


def _run(
    seconds,
    headers = ASKED,
    path = "/api/inference/images/generate",
    status = 200,
    body = b'{"a":1}',
    fails = False,
    gone = False,
    method = "POST",
):
    sent, ended = [], []

    async def app(scope, receive, send):
        await asyncio.sleep(seconds)
        if fails:
            raise RuntimeError("private detail")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [(b"content-type", b"x/y"), (b"content-length", b"7")],
            }
        )
        await send({"type": "http.response.body", "body": body[:3], "more_body": True})
        await send({"type": "http.response.body", "body": body[3:]})
        ended.append(True)

    async def send(message):
        if gone and message["type"] == "http.response.body":
            raise OSError("gone")
        sent.append(message)

    scope = {"type": "http", "method": method, "path": path, "headers": headers}
    asyncio.run(LateAnswerMiddleware(app, first = 0.05, every = 0.05)(scope, None, send))
    return sent, ended


def _whole(sent):
    text = b"".join(m["body"] for m in sent[1:]).decode()
    return text, json.loads(text.rsplit("data: ", 1)[1])


@pytest.mark.parametrize("status", [200, 409, 500])
def test_a_slow_one_says_it_is_there_and_ends_with_the_real_answer(status):
    sent, _ = _run(0.22, status = status, body = b"\xff\x00abcdef")
    assert sent[0]["status"] == 200 and (b"x-ganjalf-late", b"1") in sent[0]["headers"]
    text, whole = _whole(sent)
    assert text.count(": still here") >= 2
    assert whole["status"] == status
    assert whole["headers"] == [["content-type", "x/y"]]
    assert base64.b64decode(whole["body"]) == b"\xff\x00abcdef"
    assert [m.get("more_body") for m in sent[1:]] == [True] * (len(sent) - 2) + [False]


def test_a_failure_says_nothing_of_what_happened_inside():
    text, whole = _whole(_run(0.12, fails = True)[0])
    assert whole["status"] == 500 and "private" not in base64.b64decode(whole["body"]).decode()


def test_the_work_ends_even_if_the_page_is_gone():
    assert _run(0.15, gone = True)[1] == [True]


@pytest.mark.parametrize(
    "kw",
    [
        {"seconds": 0},
        {"seconds": 0.12, "headers": [(b"cf-ray", b"1")]},
        {"seconds": 0.12, "headers": [(b"x-ganjalf-waits", b"1")]},
        {"seconds": 0.12, "path": "/v1/chat/completions"},
        {"seconds": 0.12, "method": "GET"},
    ],
)
def test_every_other_one_is_as_before(kw):
    sent, _ = _run(**kw)
    assert [m["type"] for m in sent] == ["http.response.start"] + ["http.response.body"] * 2
    assert (b"content-length", b"7") in sent[0]["headers"]


def test_the_server_uses_it_outside_those_that_answer():
    import main

    # Only the one that rewrites a header, and answers nothing, is further out.
    assert [one.cls.__name__ for one in main.app.user_middleware[:2]] == [
        "XApiKeyMiddleware",
        LateAnswerMiddleware.__name__,
    ]
