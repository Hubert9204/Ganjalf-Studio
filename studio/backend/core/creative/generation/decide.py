# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M5: the estimate before a generation, and where it runs.

Pure functions over what the service reads (settings, the ledger, the GPU queue), so every rule can be
tested without a GPU or a provider.

Where it runs:
- ``local_only``: here, waiting for the GPU when it is taken. Never a provider.
- ``local_then_remote``: here when the GPU is free; with the GPU taken (or no local model for the kind)
  the provider, when one is set and its cost fits the limits; over a limit, the user is asked first;
  with no provider set, here, waiting.
- ``remote_first``: the provider when its cost fits the limits, otherwise the user is asked first.
- In every mode a cost Ganjalf cannot work out (no price set) counts as over the limit.
- ``force_local`` (the caller's choice) always runs here: it never costs anything.
- A provider that cannot be reached falls back here when the kind has a local model (the service).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Optional

# Speech providers bill audio by the second; before the audio exists its length is worked out from the
# text at an ordinary speaking pace, and the estimate says so.
CHARS_PER_SECOND = 15.0


@dataclass
class Estimate:
    usd: Optional[float]
    source: str
    basis: str


@dataclass
class Decision:
    route: str  # "local" | "remote" | "confirm" | "refuse"
    reason: str
    fallback_local: bool = False
    estimate: Optional[Estimate] = None
    notes: list = field(default_factory = list)


def units_for(kind: str, params: dict) -> dict:
    if kind == "voice":
        chars = len(str(params.get("text") or ""))
        return {"chars": chars, "seconds": round(chars / CHARS_PER_SECOND, 2)}
    if kind == "video":
        return {"seconds": float(params.get("seconds") or 5.0)}
    if kind == "music":
        return {"seconds": float(params.get("duration_seconds") or 60.0)}
    return {"images": 1}


def remote_cost(
    remote: Optional[dict],
    units: dict,
    *,
    measured: bool = False,
) -> Estimate:
    """Cost from the price the user set for the provider; None when there is none to go by."""
    price = (remote or {}).get("price")
    if not price:
        return Estimate(None, "unknown", "no price is set for this provider and model")
    usd, per = float(price["usd"]), price["per"]
    if per == "image":
        count = units.get("images")
        basis = f"{count} image(s) at ${usd:g} each"
    elif per == "second":
        count = units.get("seconds")
        basis = f"{count} s of audio at ${usd:g}/s" + (
            "" if measured else " (length estimated from the text)"
        )
    else:
        count = (units.get("chars") or 0) / 1000.0
        basis = f"{units.get('chars')} characters at ${usd:g} per 1000"
    if count is None:
        return Estimate(None, "unknown", f"the price is per {per}, which this kind does not have")
    return Estimate(round(usd * float(count), 6), "configured_price", basis)


def local_estimate(history: list[dict]) -> dict:
    """Time and GPU memory from this model's earlier local runs; unknown before the first. The memory
    is the card's peak use while the generation held the GPU."""
    seconds = [h["seconds"] for h in history if h.get("seconds")]
    peaks = [h["peak_mib"] for h in history if h.get("peak_mib")]
    return {
        "runs": len(history),
        "seconds": round(statistics.median(seconds), 1) if seconds else None,
        "peak_mib": max(peaks) if peaks else None,
        "basis": (
            f"median of the last {len(seconds)} run(s) of this model"
            if seconds
            else "unknown until this model has generated once here"
        ),
    }


def fits(
    estimate: Estimate, *, spent_project: float, spent_month: float, limits: dict
) -> Optional[str]:
    """None when the cost fits both limits, else why it does not."""
    if estimate.usd is None:
        return "the cost is not known (" + estimate.basis + ")"
    cost = estimate.usd
    if spent_project + cost > float(limits.get("project_usd") or 0) + 1e-9:
        return (
            f"${cost:.4f} would bring this project to ${spent_project + cost:.4f}, over its limit of "
            f"${float(limits.get('project_usd') or 0):.2f}"
        )
    if spent_month + cost > float(limits.get("month_usd") or 0) + 1e-9:
        return (
            f"${cost:.4f} would bring this month to ${spent_month + cost:.4f}, over the limit of "
            f"${float(limits.get('month_usd') or 0):.2f}"
        )
    return None


def decide(
    *,
    kind: str,
    kind_settings: dict,
    limits: dict,
    gpu_busy: bool,
    spent_project: float,
    spent_month: float,
    units: dict,
    force_local: bool = False,
    local_runner: bool = True,
    remote_runner: bool = True,
) -> Decision:
    mode = kind_settings.get("mode") or "local_only"
    model = kind_settings.get("local_model")
    remote = kind_settings.get("remote")
    has_local = bool(model) and local_runner
    has_remote = bool(remote) and remote_runner and mode != "local_only"

    def local(reason: str) -> Decision:
        if not has_local:
            why = (
                "no local model is chosen for " + kind
                if local_runner
                else f"{kind} has no local generation yet"
            )
            return Decision("refuse", why)
        return Decision("local", reason)

    if force_local:
        return local("asked to generate locally")
    if mode == "local_only":
        return local("local only" + (": waiting for the GPU" if gpu_busy else ""))
    if mode == "local_then_remote" and has_local and not gpu_busy:
        return local("the GPU is free")
    if not has_remote:
        if mode == "remote_first" and not remote:
            return local("no remote provider is set: local")
        return local("no remote provider is set: waiting for the GPU" if gpu_busy else "local")
    estimate = remote_cost(remote, units)
    over = fits(estimate, spent_project = spent_project, spent_month = spent_month, limits = limits)
    why = (
        "the GPU is taken"
        if gpu_busy and mode == "local_then_remote"
        else ("remote first" if mode == "remote_first" else f"no local model for {kind}")
    )
    if over is None:
        return Decision("remote", why, fallback_local = has_local, estimate = estimate)
    return Decision("confirm", f"{why}, but {over}", fallback_local = has_local, estimate = estimate)
