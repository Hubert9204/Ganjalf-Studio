# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: an upload in pieces and the real login: the whole app, two made up accounts, a made up file."""

from __future__ import annotations

import secrets

import pytest
from fastapi.testclient import TestClient

from auth import authentication, policy, storage
from utils import body_in_pieces as pieces
from utils.account_context import current_account_id

DATA = b"made up for the test " * 3000


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    monkeypatch.setattr(pieces, "_home", lambda: tmp_path / "pieces")
    monkeypatch.setattr(pieces, "LEFT_FREE", 0)
    policy.invalidate_account_cache()
    for name in ("unsloth", "anna", "bruno"):
        storage.create_initial_user(name, "account-password", secrets.token_urlsafe(32))
    import main

    # Not entered: the app's own start is not needed, and would look for models.
    client = TestClient(main.app)
    client.home = tmp_path / "pieces"
    yield client
    policy.invalidate_account_cache()


def _login(name):
    return {"Authorization": f"Bearer {authentication.create_access_token(subject = name)}"}


def _upload(
    web,
    who,
    path = "/api/library/uploads",
):
    body = (
        b'--qa\r\nContent-Disposition: form-data; name="files"; filename="qa.txt"\r\n'
        b"Content-Type: text/plain\r\n\r\n" + DATA + b"\r\n--qa--\r\n"
    )
    asked = {"size": len(body), "type": "multipart/form-data; boundary=qa", "path": path}
    said = web.post("/api/pieces", json = asked, headers = _login(who))
    assert said.status_code == 200, said.text
    name = said.json()["id"]
    sent = web.put(f"/api/pieces/{name}?at=0", content = body, headers = _login(who))
    assert sent.json() == {"have": len(body)}
    return name


def _finish(
    web,
    name,
    headers,
    path = "/api/library/uploads",
):
    return web.post(path, headers = {**headers, "x-ganjalf-pieces": name})


def test_only_the_account_that_sent_it_can_finish_it(web):
    name = _upload(web, "anna")
    stolen = _finish(web, name, _login("bruno"))
    assert stolen.status_code == 410 and "qa.txt" not in stolen.text
    # Nor the owner of the computer, nor who has no login, and none of them takes it away.
    assert _finish(web, name, _login("unsloth")).status_code == 410
    assert _finish(web, name, {}).status_code in (401, 403)
    assert _finish(web, name, {"Authorization": "Bearer not-a-login"}).status_code == 401
    assert web.get(f"/api/pieces/{name}", headers = _login("bruno")).status_code == 404
    here = web.get(f"/api/pieces/{name}", headers = _login("anna")).json()
    assert here["have"] == here["size"]

    done = _finish(web, name, _login("anna"))
    assert done.status_code == 200, done.text
    (made,) = done.json()["ids"]
    assert list(web.home.iterdir()) == []
    assert made in web.get("/api/library", headers = _login("anna")).text
    assert made not in web.get("/api/library", headers = _login("bruno")).text


def test_it_cannot_be_sent_to_another_route(web):
    name = _upload(web, "anna")
    other = _finish(web, name, _login("anna"), "/api/rag/knowledge-bases")
    assert other.status_code == 410
    assert _finish(web, name, _login("anna")).status_code == 200


def test_asking_who_it_is_leaves_no_account_behind(web):
    before = current_account_id()
    name = _upload(web, "anna")
    _finish(web, name, _login("bruno"))
    assert current_account_id() == before


def test_a_request_without_pieces_asks_nothing(web, monkeypatch):
    async def never(scope):
        raise AssertionError("asked")

    monkeypatch.setattr(pieces, "_asked_by", never)
    said = web.post(
        "/api/library/uploads",
        files = {"files": ("small.txt", b"hello", "text/plain")},
        headers = _login("anna"),
    )
    assert said.status_code == 200, said.text
