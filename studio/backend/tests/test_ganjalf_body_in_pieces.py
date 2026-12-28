# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a large upload sent in pieces reaches the route as if it had come whole."""

from __future__ import annotations

import hashlib
import os
import time

import pytest
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from utils import body_in_pieces as pieces


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setattr(pieces, "_home", lambda: tmp_path / "pieces")
    monkeypatch.setattr(pieces, "LEFT_FREE", 0)
    monkeypatch.setattr(pieces, "limit_for", lambda path: 3_000_000)
    account = {"id": "anna"}
    monkeypatch.setattr("utils.account_context.current_account_id", lambda: account["id"])
    app = FastAPI()
    app.state.answer = 200

    @app.post("/files")
    async def files(file: UploadFile = File(...), who = Depends(lambda: "me")):
        if app.state.answer != 200:
            raise HTTPException(status_code = app.state.answer)
        data = await file.read()
        return {"name": file.filename, "sha": hashlib.sha256(data).hexdigest(), "size": len(data)}

    app.include_router(pieces.router, prefix = "/api/pieces")
    app.dependency_overrides[get_current_subject] = lambda: account["id"]
    app.add_middleware(pieces.BodyInPiecesMiddleware)
    client = TestClient(app)
    client.account = account
    client.home = tmp_path / "pieces"
    return client


def _multipart(data: bytes) -> tuple[bytes, str]:
    head = (
        b'--qa\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n'
        b"Content-Type: application/pdf\r\n\r\n"
    )
    return head + data + b"\r\n--qa--\r\n", "multipart/form-data; boundary=qa"


def _begin(web, body, kind):
    said = web.post("/api/pieces", json = {"size": len(body), "type": kind, "path": "/files"})
    assert said.status_code == 200, said.text
    return said.json()["id"]


def _send(
    web,
    name,
    body,
    step = 300_000,
):
    for at in range(0, len(body), step):
        said = web.put(f"/api/pieces/{name}", params = {"at": at}, content = body[at : at + step])
        assert said.json() == {"have": min(at + step, len(body))}


def test_it_arrives_whole_and_nothing_stays(web):
    data = os.urandom(1_500_000)
    body, kind = _multipart(data)
    name = _begin(web, body, kind)
    _send(web, name, body)
    said = web.post("/files", headers = {"x-ganjalf-pieces": name})
    assert said.json() == {
        "name": "a.pdf",
        "sha": hashlib.sha256(data).hexdigest(),
        "size": len(data),
    }
    assert list(web.home.iterdir()) == []
    assert web.post("/files", headers = {"x-ganjalf-pieces": name}).status_code == 410


def test_one_that_stops_half_way_goes_on_from_there(web):
    body, kind = _multipart(os.urandom(900_000))
    name = _begin(web, body, kind)
    url = f"/api/pieces/{name}"
    assert web.put(url, params = {"at": 0}, content = body[:400_000]).json() == {"have": 400_000}
    # Its answer was lost: the same piece comes again, a little longer.
    assert web.put(url, params = {"at": 0}, content = body[:500_000]).json() == {"have": 500_000}
    ahead = web.put(url, params = {"at": 600_000}, content = body[600_000:])
    assert ahead.status_code == 409 and ahead.json()["detail"] == {"have": 500_000}
    assert web.get(url).json() == {"have": 500_000, "size": len(body)}
    assert (
        web.post("/files", headers = {"x-ganjalf-pieces": name}).status_code == 410
    )  # not whole yet
    assert web.put(url, params = {"at": 500_000}, content = body[500_000:]).status_code == 200
    assert web.post("/files", headers = {"x-ganjalf-pieces": name}).status_code == 200


def test_what_can_be_asked_again_is_kept_and_what_is_refused_is_not(web):
    body, kind = _multipart(b"x" * 1000)
    name = _begin(web, body, kind)
    _send(web, name, body)
    for passing in (401, 429, 503):
        web.app.state.answer = passing
        assert web.post("/files", headers = {"x-ganjalf-pieces": name}).status_code == passing
        assert web.get(f"/api/pieces/{name}").status_code == 200
    web.app.state.answer = 422
    assert web.post("/files", headers = {"x-ganjalf-pieces": name}).status_code == 422
    assert web.get(f"/api/pieces/{name}").status_code == 404


def test_another_account_does_not_find_it(web):
    body, kind = _multipart(b"x" * 1000)
    name = _begin(web, body, kind)
    web.account["id"] = "bruno"
    assert web.get(f"/api/pieces/{name}").status_code == 404
    assert web.put(f"/api/pieces/{name}", params = {"at": 0}, content = body).status_code == 404
    assert web.delete(f"/api/pieces/{name}").status_code == 404
    web.account["id"] = "anna"
    assert web.get(f"/api/pieces/{name}").json()["have"] == 0
    # The name is what opens it, and it is not on the disk.
    assert all(name not in str(p) for p in web.home.rglob("*"))
    assert all(name not in p.read_text() for p in web.home.rglob("about.json"))


def test_the_limits(web, monkeypatch):
    ask = lambda size: web.post(  # noqa: E731
        "/api/pieces", json = {"size": size, "type": "a/b", "path": "/files"}
    ).status_code
    assert ask(3_000_001) == 413
    assert ask(0) == 422
    name = web.post("/api/pieces", json = {"size": 10, "type": "a/b", "path": "/f"}).json()["id"]
    too_much = web.put(f"/api/pieces/{name}", params = {"at": 0}, content = b"x" * 11)
    assert too_much.status_code == 409
    monkeypatch.setattr(pieces, "PIECE_MOST", 5)
    assert web.put(f"/api/pieces/{name}", params = {"at": 0}, content = b"x" * 6).status_code == 413
    for _ in range(pieces.MOST_AT_ONCE - 1):
        assert ask(10) == 200
    assert ask(10) == 429
    # Another person is not kept out by the first one's.
    web.account["id"] = "bruno"
    assert ask(10) == 200
    monkeypatch.setattr(pieces, "LEFT_FREE", 1 << 60)
    assert ask(10) == 507


def test_what_nobody_goes_on_with_is_thrown_away(web):
    body, kind = _multipart(b"x" * 1000)
    name = _begin(web, body, kind)
    old = time.time() - pieces.KEPT_SECONDS - 60
    os.utime(pieces._place(name) / "body", (old, old))
    _begin(web, body, kind)
    assert web.get(f"/api/pieces/{name}").status_code == 404
    assert len(list(web.home.iterdir())) == 1


def test_a_request_without_pieces_is_not_touched(web):
    said = web.post("/files", files = {"file": ("b.txt", b"hello", "text/plain")})
    assert said.json()["size"] == 5


def test_the_login_and_the_limits_of_the_app_are_further_in():
    import main

    order = [m.cls.__name__ for m in main.app.user_middleware]
    here = order.index("BodyInPiecesMiddleware")
    assert order.index("LateAnswerMiddleware") < here < order.index("MaxBodyMiddleware")
    assert pieces.limit_for("/api/rag/projects/x/documents") >= 200 * 1024 * 1024
