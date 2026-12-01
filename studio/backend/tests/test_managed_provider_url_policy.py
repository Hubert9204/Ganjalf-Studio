# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Private provider URLs stay refused by default; the switch relaxes all three checks together."""

import threading

import pytest

from core.inference import external_provider, providers
from storage import studio_db
from utils import managed_provider_url_settings as setting
from utils.account_context import AccountContext, bind_account, reset_account

ALICE = AccountContext("a" * 32, "alice")

PRIVATE_URLS = [
    "http://127.0.0.1:11434/v1",
    "http://192.168.1.50:8000/v1",
    "http://10.1.2.3:8000/v1",
]
METADATA_URLS = [
    "http://169.254.169.254/v1",
    "http://metadata.google.internal/v1",
]


@pytest.fixture(autouse = True)
def _clean_resolver_state(monkeypatch, tmp_path):
    # Isolated per test, or the real setter writes to the machine's own installation.
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.delenv(setting.BLOCK_PRIVATE_ENV, raising = False)
    setting.forget_cached_setting()
    providers._dns_cache.clear()
    providers._dns_in_flight = threading.BoundedSemaphore(providers._DNS_MAX_IN_FLIGHT)
    yield
    setting.forget_cached_setting()
    providers._dns_cache.clear()


@pytest.fixture
def as_alice():
    token = bind_account(ALICE)
    try:
        yield
    finally:
        reset_account(token)


def _allow(monkeypatch, allowed: bool) -> None:
    """Answer the setting without a DB; the round trip through one is tested separately."""
    monkeypatch.setattr(
        setting, "get_managed_private_provider_urls_allowed", lambda: allowed, raising = True
    )


@pytest.mark.parametrize("url", PRIVATE_URLS)
def test_a_managed_account_is_refused_by_default(monkeypatch, as_alice, url):
    _allow(monkeypatch, False)
    with pytest.raises(ValueError) as refusal:
        providers.validate_provider_base_url(url)
    assert "public-network provider base URLs" in str(refusal.value)
    assert "Settings > Accounts" in str(refusal.value)


@pytest.mark.parametrize("url", PRIVATE_URLS)
def test_a_managed_account_may_use_a_private_url_once_the_owner_allows_it(
    monkeypatch, as_alice, url
):
    _allow(monkeypatch, True)
    assert providers.validate_provider_base_url(url) == url


@pytest.mark.parametrize("url", PRIVATE_URLS)
def test_the_owner_is_unaffected_either_way(monkeypatch, url):
    for allowed in (False, True):
        _allow(monkeypatch, allowed)
        assert providers.validate_provider_base_url(url) == url


@pytest.mark.parametrize("url", METADATA_URLS)
def test_cloud_metadata_stays_refused_with_the_setting_on(monkeypatch, as_alice, url):
    """The switch is about the owner's LAN, never about the host's credentials endpoint."""
    _allow(monkeypatch, True)
    with pytest.raises(ValueError) as refusal:
        providers.validate_provider_base_url(url)
    assert "metadata" in str(refusal.value).lower()


@pytest.mark.parametrize("url", PRIVATE_URLS)
def test_the_environment_opt_in_outranks_the_setting(monkeypatch, as_alice, url):
    """A shared host says no for everyone, and a settings page does not undo the environment."""
    monkeypatch.setenv(setting.BLOCK_PRIVATE_ENV, "1")
    setting.set_managed_private_provider_urls_allowed(True)
    assert setting.get_managed_private_provider_urls_allowed() is False
    with pytest.raises(ValueError):
        providers.validate_provider_base_url(url)


def test_the_owner_never_pays_for_the_setting_read(monkeypatch):
    """The owner path answers before the store is touched, so a single-user install reads nothing."""

    def _explode():
        raise AssertionError("the owner path must not read the setting")

    monkeypatch.setattr(setting, "get_managed_private_provider_urls_allowed", _explode)
    assert external_provider._client() is external_provider._http_client


@pytest.fixture
def settings_client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import routes.settings as settings_routes

    app = FastAPI()
    app.include_router(settings_routes.router)
    app.dependency_overrides[settings_routes.get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[settings_routes.authenticated_via_api_key] = lambda: False
    with TestClient(app, raise_server_exceptions = False) as client:
        yield client


def test_the_owner_route_reads_and_writes_the_real_store(settings_client):
    """The route module is unit-tested against a stub elsewhere; this is the round trip."""
    body = settings_client.get("/managed-provider-urls").json()
    assert body["allowed"] is False
    assert body["default_allowed"] is False
    assert body["locked_by_environment"] is False

    updated = settings_client.put("/managed-provider-urls", json = {"allowed": True})
    assert updated.status_code == 200, updated.text
    assert updated.json()["allowed"] is True
    assert settings_client.get("/managed-provider-urls").json()["allowed"] is True
    assert setting.get_managed_private_provider_urls_allowed() is True


def test_the_route_reports_the_environment_lock(monkeypatch, settings_client):
    """Stored on, held off by the environment: the UI needs to say why, not show a switch that lies."""
    settings_client.put("/managed-provider-urls", json = {"allowed": True})
    monkeypatch.setenv(setting.BLOCK_PRIVATE_ENV, "1")
    body = settings_client.get("/managed-provider-urls").json()
    assert body["allowed"] is False
    assert body["locked_by_environment"] is True


@pytest.mark.parametrize("url", PRIVATE_URLS)
def test_the_refusal_stops_naming_the_switch_when_the_environment_holds_it(
    monkeypatch, as_alice, url
):
    """Sending someone to a control their owner cannot use either is worse than saying nothing."""
    monkeypatch.setenv(setting.BLOCK_PRIVATE_ENV, "1")
    with pytest.raises(ValueError) as refusal:
        providers.validate_provider_base_url(url)
    assert "Settings > Accounts" not in str(refusal.value)

    monkeypatch.delenv(setting.BLOCK_PRIVATE_ENV)
    _allow(monkeypatch, False)
    with pytest.raises(ValueError) as refusal:
        providers.validate_provider_base_url(url)
    assert "Settings > Accounts" in str(refusal.value)


def test_a_link_local_provider_that_saves_can_also_be_dialled(monkeypatch, as_alice):
    """Save and dial must agree: DNS answers in 169.254.0.0/16 are LAN hosts; typed literals stay
    refused."""
    import socket

    from core.inference.providers import provider_address_excluding_metadata

    _allow(monkeypatch, True)

    def fake_getaddrinfo(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.3.7", port or 80))]

    # providers.py imports socket inside each function, so patching the stdlib module reaches it.
    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    saved = providers.validate_provider_base_url("http://printer.local:8000/v1")
    assert saved == "http://printer.local:8000/v1"
    assert provider_address_excluding_metadata(saved) == "169.254.3.7"

    for literal in ("http://169.254.169.254/v1", "http://169.254.3.7/v1"):
        with pytest.raises(ValueError):
            provider_address_excluding_metadata(literal)


def _hf_seed(endpoint):
    return {"seed_config": {"source": {"seed_type": "hf", "path": "a/b", "endpoint": endpoint}}}
