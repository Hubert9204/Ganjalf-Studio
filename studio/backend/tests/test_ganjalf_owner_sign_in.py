# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the owner signs in as "ganjalf", on new installs and on ones that were there before."""

from __future__ import annotations

import secrets

import pytest

from auth import storage
from run import _adopt_ganjalf_environment
from .test_account_lifecycle import auth_env, create, db_rows, login  # noqa: F401 - fixture


@pytest.mark.parametrize("name", ["ganjalf", "Ganjalf", "GANJALF", "unsloth"])
@pytest.mark.parametrize("others", [False, True])
def test_the_owner_signs_in_with_either_name(auth_env, name, others):  # noqa: F811
    client, _, _ = auth_env
    if others:
        assert create(client, "alice").status_code == 201
    before = db_rows("auth_user")
    session = login(client, name, "owner-password")
    assert session.status_code == 200
    assert session.json()["account_id"] == "owner"
    assert login(client, name, "wrong-password").status_code == 401
    # The database is the one it was: same owner, same password, nothing renamed.
    assert db_rows("auth_user") == before
    assert before[0]["username"] == "unsloth"


def test_a_session_from_before_still_works(auth_env):  # noqa: F811
    client, _, _ = auth_env
    old = login(client, "unsloth", "owner-password").json()["access_token"]
    new = login(client, "ganjalf", "owner-password").json()["access_token"]
    for token in (old, new):
        answer = client.get("/api/accounts", headers = {"Authorization": f"Bearer {token}"})
        assert answer.status_code == 200


def test_an_account_already_called_ganjalf_keeps_its_name(auth_env):  # noqa: F811
    client, _, _ = auth_env
    storage.create_initial_user("ganjalf", "their-password", secrets.token_urlsafe(64))
    assert storage.resolve_login_username("ganjalf") == "ganjalf"
    assert login(client, "ganjalf", "owner-password").status_code == 401
    theirs = login(client, "ganjalf", "their-password")
    assert theirs.status_code == 200 and theirs.json()["account_id"] != "owner"


def test_nobody_new_can_take_the_owners_name(auth_env):  # noqa: F811
    client, _, _ = auth_env
    assert create(client, "Ganjalf").status_code == 422


def test_both_names_share_one_rate_limit(auth_env):  # noqa: F811
    client, auth, _ = auth_env
    for _ in range(auth._LOGIN_MAX_FAILS):
        assert login(client, "ganjalf", "wrong").status_code == 401
    assert login(client, "unsloth", "owner-password").status_code == 429


def test_new_environment_names_work_and_the_old_ones_win():
    environ = {
        "GANJALF_STUDIO_HOME": "/new",
        "GANJALF_STUDIO_PASSWORD": "new",
        "UNSLOTH_STUDIO_PASSWORD": "old",
        "GANJALF_STUDIO_REVISION": "abc",
        "GANJALF_HOME": "/elsewhere",
    }
    assert _adopt_ganjalf_environment(environ) == ["UNSLOTH_STUDIO_HOME"]
    assert environ["UNSLOTH_STUDIO_HOME"] == "/new"
    assert environ["UNSLOTH_STUDIO_PASSWORD"] == "old"
    assert "UNSLOTH_STUDIO_REVISION" not in environ and "UNSLOTH_HOME" not in environ
