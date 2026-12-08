# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from auth import policy
from routes import chat_history, models as models_route
from storage import studio_db
from utils import host_policy
from utils.account_context import OWNER, AccountContext, as_api_caller, run_as


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setattr(host_policy, "_local_bind", True)
    monkeypatch.setattr(host_policy, "_remote_connector_active", False)
    monkeypatch.setattr(host_policy, "_lan_connector_active", False)


def test_permitted_only_for_the_owner_on_an_unpublished_loopback_server(local, monkeypatch):
    assert policy.server_folder_pick_permitted() is True
    assert run_as(as_api_caller(OWNER), policy.server_folder_pick_permitted) is False
    assert run_as(AccountContext("a" * 32, "alice"), policy.server_folder_pick_permitted) is False

    monkeypatch.setattr(host_policy, "_remote_connector_active", True)
    assert policy.server_folder_pick_permitted() is False
    monkeypatch.setattr(host_policy, "_remote_connector_active", False)
    monkeypatch.setattr(host_policy, "_lan_connector_active", True)
    assert policy.server_folder_pick_permitted() is False
    monkeypatch.setattr(host_policy, "_lan_connector_active", False)
    monkeypatch.setattr(host_policy, "_auto_enabled", False)
    assert policy.server_folder_pick_permitted() is True
    monkeypatch.setattr(host_policy, "_local_bind", False)
    assert policy.server_folder_pick_permitted() is False


def test_the_body_takes_exactly_one_of_grant_or_path():
    assert chat_history.ChatProjectWorkingFolder(serverPath = "/x").server_path == "/x"
    assert chat_history.ChatProjectWorkingFolder(nativePathLease = "l").native_path_lease == "l"
    with pytest.raises(ValidationError):
        chat_history.ChatProjectWorkingFolder()
    with pytest.raises(ValidationError):
        chat_history.ChatProjectWorkingFolder(serverPath = "/x", nativePathLease = "l")


def test_a_path_is_refused_once_the_server_is_published(local, monkeypatch, tmp_path):
    monkeypatch.setattr(host_policy, "_remote_connector_active", True)
    with pytest.raises(HTTPException) as exc_info:
        chat_history._resolve_server_working_folder(str(tmp_path))
    assert exc_info.value.status_code == 403


def test_a_path_goes_through_the_browser_allowlist_and_the_folder_checks(
    local, monkeypatch, tmp_path
):
    home = tmp_path / "home"
    repo = home / "code" / "app"
    repo.mkdir(parents = True)
    outside = tmp_path / "outside"
    outside.mkdir()
    studio = home / "studio"
    studio.mkdir()
    monkeypatch.setattr(models_route, "_build_browse_allowlist", lambda *_a, **_k: [home.resolve()])
    monkeypatch.setattr(studio_db, "is_denied_system_path", lambda _p: False)
    from hub.storage import scan_folders
    from utils.paths import storage_roots

    monkeypatch.setattr(scan_folders, "is_denied_system_path", lambda _p: False)
    for name in ("studio_root", "shared_project_workspaces_root", "shared_tmp_root"):
        monkeypatch.setattr(storage_roots, name, lambda: studio)
    from core.inference import tools

    monkeypatch.setattr(tools, "shared_sandbox_root", lambda: studio)

    path, identity = chat_history._resolve_server_working_folder(str(repo))
    assert path == str(repo.resolve())
    assert identity == (repo.stat().st_dev, repo.stat().st_ino)

    with pytest.raises(HTTPException) as exc_info:
        chat_history._resolve_server_working_folder(str(outside))
    assert exc_info.value.status_code == 403
    for reserved in (studio, home):
        with pytest.raises(HTTPException) as exc_info:
            chat_history._resolve_server_working_folder(str(reserved))
        assert exc_info.value.status_code == 400
    (home / ".ssh").mkdir()
    with pytest.raises(HTTPException) as exc_info:
        chat_history._resolve_server_working_folder(str(home / ".ssh"))
    assert exc_info.value.status_code == 403


class _Request:
    def __init__(self, server, client):
        self.scope = {"server": server, "client": client}


@pytest.fixture
def lan(local, monkeypatch):
    """The LAN listener on 192.168.1.9:8888."""
    import lan_access

    monkeypatch.setattr(host_policy, "_lan_connector_active", True)
    monkeypatch.setattr(
        lan_access,
        "lan_listener_status",
        lambda: {"running": True, "port": 8888, "addresses": ["192.168.1.9"]},
    )


def test_ganjalf_the_owner_may_choose_a_folder_from_every_address(lan, monkeypatch):
    """127.0.0.1 and the LAN address are the same Ganjalf for the owner who signed in."""
    from_pc = _Request(("127.0.0.1", 8888), ("127.0.0.1", 50000))
    from_phone = _Request(("192.168.1.9", 8888), ("192.168.1.20", 50000))
    assert policy.server_folder_pick_permitted() is False
    assert policy.server_folder_pick_permitted(from_pc) is True
    assert policy.server_folder_pick_permitted(from_phone) is True
    for other in (as_api_caller(OWNER), AccountContext("a" * 32, "alice")):
        assert run_as(other, policy.server_folder_pick_permitted, from_phone) is False
    # A public address, and one this listener does not serve, are not the local network.
    for server, client in (
        (("192.168.1.9", 8888), ("8.8.8.8", 50000)),
        (("192.168.1.50", 8888), ("192.168.1.20", 50000)),
    ):
        assert policy.server_folder_pick_permitted(_Request(server, client)) is False
    # A tunnel also arrives over loopback: never counts as this computer.
    monkeypatch.setattr(host_policy, "_remote_connector_active", True)
    assert policy.server_folder_pick_permitted(from_pc) is False
    monkeypatch.setattr(host_policy, "_remote_connector_active", False)
    monkeypatch.setenv("GANJALF_LAN_OWNER", "0")
    assert policy.server_folder_pick_permitted(from_phone) is False
    assert policy.server_folder_pick_permitted(from_pc) is True


def test_ganjalf_knows_its_own_computer_by_every_address(lan):
    def here(server, client):
        return host_policy.request_from_this_computer(_Request((server, 8888), (client, 50000)))

    assert here("127.0.0.1", "127.0.0.1")
    assert here("192.168.1.9", "192.168.1.9")
    assert not here("192.168.1.9", "192.168.1.20")


def test_ganjalf_a_launch_for_the_network_treats_its_addresses_alike(monkeypatch):
    """GANJALF_HOST=0.0.0.0: what the owner can do from the phone works at 127.0.0.1 too."""
    from types import SimpleNamespace

    monkeypatch.setattr(host_policy, "_local_bind", False)
    monkeypatch.setattr(host_policy, "_remote_connector_active", False)
    monkeypatch.setattr(host_policy, "_lan_connector_active", False)
    launch = dict(
        lan_access_launch_managed = True,
        lan_access_is_colab = False,
        lan_access_secure_launch = False,
        lan_access_port = 8888,
        lan_access_wildcard_bind = True,
    )

    def may(server, client, **other):
        request = _Request((server, 8888), (client, 50000))
        request.app = SimpleNamespace(state = SimpleNamespace(**{**launch, **other}))
        return policy.server_folder_pick_permitted(request)

    assert may("127.0.0.1", "127.0.0.1") and may("192.168.1.9", "192.168.1.20")
    assert not may("203.0.113.9", "8.8.8.8")
    for other in ("lan_access_is_colab", "lan_access_secure_launch"):
        assert not may("127.0.0.1", "127.0.0.1", **{other: True})
    monkeypatch.setattr(host_policy, "_remote_connector_active", True)
    assert not may("127.0.0.1", "127.0.0.1")
