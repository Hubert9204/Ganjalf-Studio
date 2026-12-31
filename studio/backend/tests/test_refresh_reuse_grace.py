# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A spent refresh token rotates again within REFRESH_REUSE_GRACE_SECONDS, so a lost rotation answer
no longer signs every tab out; logout and password changes still end it at once."""

import secrets
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routes.auth as auth_routes
from auth import policy, storage
from auth.authentication import new_refresh_token_value


@pytest.fixture
def owner(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth" / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    policy.invalidate_account_cache()
    storage.create_initial_user(
        username = storage.DEFAULT_ADMIN_USERNAME,
        password = "human-password-123",
        jwt_secret = secrets.token_urlsafe(64),
        must_change_password = False,
    )
    yield storage.DEFAULT_ADMIN_USERNAME
    policy.invalidate_account_cache()


@pytest.fixture
def client(owner):
    app = FastAPI()
    app.include_router(auth_routes.router, prefix = "/api/auth")
    with TestClient(app) as http:
        yield http


def _issue(username):
    token, expires_at = new_refresh_token_value()
    storage.save_refresh_token(token, username, expires_at)
    return token


def _refresh(http, token):
    return http.post("/api/auth/refresh", json = {"refresh_token": token})


def _age_reuse_rows(seconds):
    conn = storage.get_connection()
    try:
        old = (datetime.now(timezone.utc) - timedelta(seconds = seconds)).isoformat()
        conn.execute("UPDATE refresh_token_reuse SET consumed_at = ?", (old,))
        conn.commit()
    finally:
        conn.close()


def test_a_lost_rotation_answer_does_not_strand_the_session(client, owner):
    spent = _issue(owner)
    first = _refresh(client, spent)
    assert first.status_code == 200
    # The browser never saw `first`, so it retries with the token it still holds.
    retry = _refresh(client, spent)
    assert retry.status_code == 200, retry.text
    pair = retry.json()
    assert pair["refresh_token"] not in (spent, first.json()["refresh_token"])
    # The pair handed out on the retry is a normal, live session.
    assert _refresh(client, pair["refresh_token"]).status_code == 200


def test_two_tabs_racing_on_one_token_both_rotate(client, owner):
    spent = _issue(owner)
    answers = [_refresh(client, spent) for _ in range(2)]
    assert [a.status_code for a in answers] == [200, 200]
    for answer in answers:
        assert _refresh(client, answer.json()["refresh_token"]).status_code == 200


def test_the_window_ends(client, owner):
    spent = _issue(owner)
    assert _refresh(client, spent).status_code == 200
    _age_reuse_rows(storage.REFRESH_REUSE_GRACE_SECONDS + 1)
    assert _refresh(client, spent).status_code == 401


def test_logout_inside_the_window_still_ends_the_session(client, owner):
    spent = _issue(owner)
    assert _refresh(client, spent).status_code == 200
    storage.revoke_user_refresh_tokens(owner)
    assert _refresh(client, spent).status_code == 401


def test_a_password_change_inside_the_window_still_ends_the_session(client, owner):
    spent = _issue(owner)
    assert _refresh(client, spent).status_code == 200
    storage.update_password(owner, "another-password-456", revoke_refresh_tokens = True)
    assert _refresh(client, spent).status_code == 401


def test_an_unknown_token_is_still_rejected(client, owner):
    assert _refresh(client, secrets.token_urlsafe(48)).status_code == 401


def test_a_spent_token_is_gone_from_the_table_older_builds_read(client, owner):
    # Downgrade safety: an older build only reads refresh_tokens, so it must not find the spent token.
    spent = _issue(owner)
    assert _refresh(client, spent).status_code == 200
    assert storage.verify_refresh_token(spent) is None


def test_strict_consume_stays_single_use(owner):
    spent = _issue(owner)
    assert storage.consume_refresh_token(spent) is not None
    assert storage.consume_refresh_token(spent) is None


def _raw(sql, *args):
    conn = storage.get_connection()
    try:
        conn.execute(sql, args)
        conn.commit()
    finally:
        conn.close()


def test_a_cli_reset_inside_the_window_still_ends_the_session(client, owner):
    # The CLI reset rotates the secret and deletes refresh_tokens with its own SQL, never this table.
    spent = _issue(owner)
    assert _refresh(client, spent).status_code == 200
    _raw("UPDATE auth_user SET jwt_secret = ? WHERE username = ?", secrets.token_urlsafe(64), owner)
    _raw("DELETE FROM refresh_tokens WHERE username = ?", owner)
    assert _refresh(client, spent).status_code == 401


def test_a_legacy_unstamped_token_gets_no_window(client, owner):
    spent = _issue(owner)
    _raw("UPDATE refresh_tokens SET secret_gen = NULL")
    assert _refresh(client, spent).status_code == 200
    assert _refresh(client, spent).status_code == 401


def test_one_spent_token_mints_a_bounded_number_of_pairs(client, owner):
    spent = _issue(owner)
    assert _refresh(client, spent).status_code == 200
    replays = [_refresh(client, spent).status_code for _ in range(storage.REFRESH_REUSE_MAX + 2)]
    assert replays == [200] * storage.REFRESH_REUSE_MAX + [401, 401]


def test_leaving_on_one_device_does_not_end_the_others(client, owner):
    """Seen live, twice: the account left in one browser, and another where it was at work was out within the hour."""
    phone, pc = _issue(owner), _issue(owner)
    before, phone = phone, _refresh(client, phone).json()["refresh_token"]
    storage.revoke_user_refresh_tokens(owner, only = phone)
    # Neither the one that left nor the one it had a moment before opens anything again.
    assert _refresh(client, phone).status_code == 401
    assert _refresh(client, before).status_code == 401
    assert _refresh(client, pc).status_code == 200


def test_leaving_with_a_token_that_is_not_live_ends_all(client, owner):
    """Its successor may be in other hands: the user who leaves is safe rather than comfortable."""
    spent, other = _issue(owner), _issue(owner)
    after = _refresh(client, spent).json()["refresh_token"]
    storage.revoke_user_refresh_tokens(owner, only = spent)
    assert [_refresh(client, one).status_code for one in (after, other)] == [401, 401]


def test_an_account_ends_only_its_own_sessions(client, owner):
    mine = _issue(owner)
    storage.revoke_user_refresh_tokens("somebody-else", only = mine)
    assert _refresh(client, mine).status_code == 200


def test_the_way_out_says_which_session_it_is(client, owner, monkeypatch):
    from auth.authentication import create_access_token

    said = []
    monkeypatch.setattr(
        storage, "revoke_user_refresh_tokens", lambda *args, **about: said.append(about["only"])
    )
    headers = {"Authorization": f"Bearer {create_access_token(owner)}"}
    for body in ({"json": {"refresh_token": "r1"}}, {"json": {"refresh_token": None}}, {}):
        assert client.post("/api/auth/logout", headers = headers, **body).status_code == 204
    assert said == ["r1", None, None]
