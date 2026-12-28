# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a large upload sent in pieces reaches the route as if it had come whole."""

from __future__ import annotations

import hashlib
import json
import os
import threading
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

    @app.post("/elsewhere")
    async def elsewhere(file: UploadFile = File(...)):
        return {"name": file.filename}

    async def asked_by(scope):
        return account["id"]

    # The real login is asked in test_ganjalf_body_in_pieces_accounts.py.
    monkeypatch.setattr(pieces, "_asked_by", asked_by)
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


def test_the_request_itself_must_come_from_who_sent_the_pieces(web):
    """The review of 28 December: the name alone was enough for the last step, and the upload was gone."""
    body, kind = _multipart(b"private " * 200)
    name = _begin(web, body, kind)
    _send(web, name, body)
    web.account["id"] = "bruno"
    said = web.post("/files", headers = {"x-ganjalf-pieces": name})
    assert said.status_code == 410 and "a.pdf" not in said.text
    web.account["id"] = "anna"
    assert web.get(f"/api/pieces/{name}").json()["have"] == len(body)
    assert web.post("/files", headers = {"x-ganjalf-pieces": name}).status_code == 200


def test_the_pieces_go_where_they_were_meant_to_and_nowhere_else(web):
    # The size was accepted for that path: another may take less.
    body, kind = _multipart(b"x" * 1000)
    name = _begin(web, body, kind)
    _send(web, name, body)
    assert web.post("/elsewhere", headers = {"x-ganjalf-pieces": name}).status_code == 410
    assert web.get(f"/api/pieces/{name}").json()["have"] == len(body)
    assert web.post("/files", headers = {"x-ganjalf-pieces": name}).status_code == 200


def test_pieces_from_before_an_update_are_sent_again(web):
    body, kind = _multipart(b"x" * 1000)
    name = _begin(web, body, kind)
    _send(web, name, body)
    about = pieces._place(name) / "about.json"
    about.write_text(json.dumps({"account": "anna", "size": len(body), "type": kind}))
    assert web.post("/files", headers = {"x-ganjalf-pieces": name}).status_code == 410


def _together(*jobs):
    """All of them past the same line at once, and what each came to."""
    line, out = threading.Barrier(len(jobs)), [None] * len(jobs)

    def go(n, job):
        line.wait(5)
        try:
            out[n] = job()
        except HTTPException as refused:
            out[n] = refused.status_code

    threads = [threading.Thread(target = go, args = (n, job)) for n, job in enumerate(jobs)]
    for one in threads:
        one.start()
    for one in threads:
        one.join(20)
    return out


def _slow_sweep(monkeypatch):
    """Whoever counts waits a little before adding: without the door the other counts in the meantime."""
    sweep = pieces._sweep

    def slow():
        alive = sweep()
        time.sleep(0.15)
        return alive

    monkeypatch.setattr(pieces, "_sweep", slow)


def test_two_at_once_for_the_last_place(web, monkeypatch):
    for _ in range(pieces.MOST_AT_ONCE - 1):
        pieces.begin(10, "a/b", "/files")
    _slow_sweep(monkeypatch)
    ask = lambda: pieces.begin(10, "a/b", "/files")  # noqa: E731
    came = _together(ask, ask)
    assert came.count(429) == 1 and sum(isinstance(one, str) for one in came) == 1
    assert len(list(web.home.iterdir())) == pieces.MOST_AT_ONCE


def test_two_at_once_for_the_last_of_the_disk(web, monkeypatch):
    free = 1_000_000
    monkeypatch.setattr(
        pieces.shutil, "disk_usage", lambda path: type("Disk", (), {"free": free})()
    )
    _slow_sweep(monkeypatch)
    ask = lambda: pieces.begin(600_000, "a/b", "/files")  # noqa: E731
    came = _together(ask, ask)
    assert came.count(507) == 1 and sum(isinstance(one, str) for one in came) == 1
    # The one refused has kept nothing for itself.
    assert len(list(web.home.iterdir())) == 1
    pieces.forget(next(web.home.iterdir()))
    assert isinstance(pieces.begin(900_000, "a/b", "/files"), str)


def test_what_has_arrived_is_not_counted_twice(web, monkeypatch):
    disk = {"free": 1_000_000}
    monkeypatch.setattr(pieces.shutil, "disk_usage", lambda path: type("Disk", (), disk)())
    name = pieces.begin(600_000, "a/b", "/files")
    pieces.add(name, 0, b"x" * 500_000)
    disk["free"] = 500_000  # they are on the disk now
    assert isinstance(pieces.begin(400_000, "a/b", "/files"), str)
    with pytest.raises(HTTPException) as refused:
        pieces.begin(1, "a/b", "/files")
    assert refused.value.status_code == 507


def test_a_place_that_cannot_be_made_holds_no_turn(web, monkeypatch):
    write = pieces.Path.write_text

    def full(path, *args, **kwargs):
        if path.name == "about.json":
            raise OSError(28, "No space left on device")
        return write(path, *args, **kwargs)

    monkeypatch.setattr(pieces.Path, "write_text", full)
    with pytest.raises(HTTPException) as refused:
        pieces.begin(10, "a/b", "/files")
    assert refused.value.status_code == 507 and list(web.home.iterdir()) == []


def test_pieces_being_taken_in_are_not_swept_dropped_or_taken_twice(web):
    body, kind = _multipart(b"x" * 1000)
    name = _begin(web, body, kind)
    _send(web, name, body)
    place = pieces._place(name)
    old = time.time() - pieces.KEPT_SECONDS - 60
    os.utime(place / "body", (old, old))
    assert pieces._take(place)
    pieces.begin(10, "a/b", "/files")
    assert web.delete(f"/api/pieces/{name}").status_code == 409
    assert web.post("/files", headers = {"x-ganjalf-pieces": name}).status_code == 409
    assert (place / "body").stat().st_size == len(body)
    pieces._leave(place)
    assert web.post("/files", headers = {"x-ganjalf-pieces": name}).status_code == 200
    assert not place.exists() and not pieces._in_use
