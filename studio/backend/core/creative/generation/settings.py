# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M5: how each kind of content is generated, and what it may cost.

Per kind (image, video, voice, music):
- ``mode``: ``local_only`` (never a remote provider; a busy GPU is waited for),
  ``local_then_remote`` (local, and the remote provider when the GPU is taken or the kind has no local
  model), ``remote_first`` (the remote provider, and local when it cannot be reached);
- ``local_model``: the downloaded model to use (a Ganjalf model id);
- ``remote``: ``{"provider_id", "model"}`` of a provider already configured in Ganjalf, and its price
  as the provider lists it (``price``: ``{"usd", "per"}`` with ``per`` one of image, second, 1k_chars),
  which Ganjalf has no list of for media. Nothing is remote until the user sets this.

Limits, in US dollars as the providers bill: per project and per month. Over a limit, or with a cost
Ganjalf cannot work out, a generation waits for the user's confirmation, in every mode.

Kept in Ganjalf's database, never in creative.json: an agent can edit the project, so it could raise
its own limits there. A project's own settings override the account's, kind by kind; the month limit
is the account's alone.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Optional

KINDS = ("image", "video", "voice", "music")
MODES = ("local_only", "local_then_remote", "remote_first")
PRICE_UNITS = ("image", "second", "1k_chars")
GLOBAL = "global"

DEFAULTS: dict = {
    "kinds": {kind: {"mode": "local_only", "local_model": None, "remote": None} for kind in KINDS},
    "limits": {"project_usd": 0.0, "month_usd": 0.0},
}


class SettingsError(ValueError):
    pass


def _money(value: Any, where: str) -> float:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        raise SettingsError(f"{where} must be an amount in US dollars") from None
    if not math.isfinite(amount) or amount < 0 or amount > 1_000_000:
        raise SettingsError(f"{where} must be between 0 and 1,000,000")
    return round(amount, 4)


def _kind(value: Any, where: str) -> dict:
    if not isinstance(value, dict):
        raise SettingsError(f"{where} must be an object")
    unknown = set(value) - {"mode", "local_model", "remote"}
    if unknown:
        raise SettingsError(f"{where} has unknown fields: {', '.join(sorted(unknown))}")
    out: dict = {}
    if "mode" in value:
        if value["mode"] not in MODES:
            raise SettingsError(f"{where}.mode must be one of {', '.join(MODES)}")
        out["mode"] = value["mode"]
    if "local_model" in value:
        model = value["local_model"]
        if model is not None and (
            not isinstance(model, str) or not model.strip() or len(model) > 300
        ):
            raise SettingsError(f"{where}.local_model must be a model id or null")
        out["local_model"] = model.strip() if isinstance(model, str) else None
    if "remote" in value:
        remote = value["remote"]
        if remote is None:
            out["remote"] = None
        else:
            if not isinstance(remote, dict):
                raise SettingsError(f"{where}.remote must be an object or null")
            unknown = set(remote) - {"provider_id", "model", "price"}
            if unknown:
                raise SettingsError(
                    f"{where}.remote has unknown fields: {', '.join(sorted(unknown))}"
                )
            provider, model = remote.get("provider_id"), remote.get("model")
            for name, text in (("provider_id", provider), ("model", model)):
                if not isinstance(text, str) or not text.strip() or len(text) > 300:
                    raise SettingsError(f"{where}.remote.{name} is needed")
            clean: dict = {"provider_id": provider.strip(), "model": model.strip(), "price": None}
            price = remote.get("price")
            if price is not None:
                if not isinstance(price, dict) or price.get("per") not in PRICE_UNITS:
                    raise SettingsError(
                        f"{where}.remote.price must be {{'usd': amount, 'per': one of {', '.join(PRICE_UNITS)}}}"
                    )
                clean["price"] = {
                    "usd": _money(price.get("usd"), f"{where}.remote.price.usd"),
                    "per": price["per"],
                }
            out["remote"] = clean
    return out


def validate(data: Any, *, project: bool) -> dict:
    """The settings as stored: only known fields, checked."""
    if not isinstance(data, dict):
        raise SettingsError("settings must be an object")
    unknown = set(data) - {"kinds", "limits"}
    if unknown:
        raise SettingsError(f"unknown fields: {', '.join(sorted(unknown))}")
    out: dict = {}
    if "kinds" in data:
        kinds = data["kinds"]
        if not isinstance(kinds, dict) or set(kinds) - set(KINDS):
            raise SettingsError(f"kinds must name only {', '.join(KINDS)}")
        out["kinds"] = {name: _kind(value, f"kinds.{name}") for name, value in kinds.items()}
    if "limits" in data:
        limits = data["limits"]
        allowed = {"project_usd"} if project else {"project_usd", "month_usd"}
        if not isinstance(limits, dict) or set(limits) - allowed:
            raise SettingsError(f"limits may set only {', '.join(sorted(allowed))}")
        out["limits"] = {name: _money(value, f"limits.{name}") for name, value in limits.items()}
    return out


def merged(*layers: Optional[dict]) -> dict:
    out = copy.deepcopy(DEFAULTS)
    for layer in layers:
        if not layer:
            continue
        for kind, values in (layer.get("kinds") or {}).items():
            out["kinds"][kind].update(values)
        out["limits"].update(layer.get("limits") or {})
    return out


def account_settings() -> dict:
    from storage import creative_db
    return merged(creative_db.generation_settings(GLOBAL))


def project_settings(project_id: str) -> dict:
    """What applies to a project: the defaults, the account's settings, the project's own."""
    from storage import creative_db
    return merged(
        creative_db.generation_settings(GLOBAL), creative_db.generation_settings(project_id)
    )


def save(scope: str, data: dict) -> dict:
    from storage import creative_db

    project = scope != GLOBAL
    clean = validate(data, project = project)
    current = creative_db.generation_settings(scope) or {}
    for kind, values in (clean.get("kinds") or {}).items():
        current.setdefault("kinds", {}).setdefault(kind, {}).update(values)
    if "limits" in clean:
        current.setdefault("limits", {}).update(clean["limits"])
    creative_db.set_generation_settings(scope, current)
    return project_settings(scope) if project else account_settings()


def stored(scope: str) -> dict:
    from storage import creative_db
    return creative_db.generation_settings(scope) or {}
