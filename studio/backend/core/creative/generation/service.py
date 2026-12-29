# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M5: generate an image or a voice line for a creative project.

One path for the agent's ``creative_generate`` tool and the app's API: check the request, estimate it,
decide where it runs (decide.py), ask the user when it would cost more than the limits allow, run it
(runners.py) and record it: the file under assets/generated/, an entry in creative.json saying who
made it, with what and at what cost, and a line in Ganjalf's ledger, which the limits and the next
estimates are read from.

Blocking: call it off the event loop. The runners run on the server loop.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from typing import Any, Optional

from . import decide as rules
from . import runners
from . import settings as gen_settings

logger = logging.getLogger(__name__)

KINDS = ("image", "video", "voice", "music")
ASSET = {
    "image": ("image", "images"),
    "video": ("video", "video"),
    "voice": ("audio", "voice"),
    "music": ("audio", "music"),
}
# Used when the user has not chosen a model: the first of these that is on this machine. ACE-Step
# sings lyrics; Stable Audio Small is instrumental and fits a small card.
DEFAULT_MUSIC_MODEL = "audio-cpp/audio.cpp-gguf/ACE-Step1.5-GGUF"
MUSIC_MODELS = (DEFAULT_MUSIC_MODEL, "audio-cpp/audio.cpp-gguf/Stable-Audio-3-Small-Music-GGUF")
VIDEO_MODELS = ("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "unsloth/Wan2.2-TI2V-5B-FP8")
MAX_PROMPT = 4000
MAX_TEXT = 5000
RUN_SECONDS = 1800.0
VIDEO_RUN_SECONDS = 3600.0


class GenerationError(ValueError):
    """A request that cannot run, in words for the user."""


def month_now() -> str:
    return time.strftime("%Y-%m", time.gmtime())


def clean_params(kind: str, params: Any) -> dict:
    if kind not in KINDS:
        raise GenerationError(f"kind must be one of {', '.join(KINDS)}")
    if not isinstance(params, dict):
        raise GenerationError("params must be an object")
    out: dict = {}
    if kind == "image":
        allowed = {"prompt", "width", "height", "seed", "negative_prompt"}
        prompt = params.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT:
            raise GenerationError(f"an image needs a prompt of at most {MAX_PROMPT} characters")
        out["prompt"] = prompt.strip()
        for name in ("width", "height"):
            value = params.get(name)
            if value is not None:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not 256 <= value <= 2048
                ):
                    raise GenerationError(f"{name} must be a whole number from 256 to 2048")
                out[name] = value
        seed = params.get("seed")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
                raise GenerationError("seed must be a whole number from 0 to 4294967295")
            out["seed"] = seed
        negative = params.get("negative_prompt")
        if negative is not None:
            if not isinstance(negative, str) or len(negative) > MAX_PROMPT:
                raise GenerationError("negative_prompt must be text")
            out["negative_prompt"] = negative.strip()
    elif kind == "video":
        allowed = {"prompt", "negative_prompt", "seconds", "width", "height", "seed"}
        prompt = params.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT:
            raise GenerationError(f"a video needs a prompt of at most {MAX_PROMPT} characters")
        out["prompt"] = prompt.strip()
        negative = params.get("negative_prompt")
        if negative is not None:
            if not isinstance(negative, str) or len(negative) > MAX_PROMPT:
                raise GenerationError("negative_prompt must be text")
            out["negative_prompt"] = negative.strip()
        seconds = params.get("seconds")
        if seconds is not None:
            if (
                isinstance(seconds, bool)
                or not isinstance(seconds, (int, float))
                or not 1 <= seconds <= 30
            ):
                raise GenerationError("seconds must be a number from 1 to 30")
            out["seconds"] = float(seconds)
        if (params.get("width") is None) != (params.get("height") is None):
            raise GenerationError("give width and height together")
        for name in ("width", "height"):
            value = params.get(name)
            if value is not None:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not 128 <= value <= 2048
                ):
                    raise GenerationError(f"{name} must be a whole number from 128 to 2048")
                out[name] = value
        seed = params.get("seed")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
                raise GenerationError("seed must be a whole number from 0 to 4294967295")
            out["seed"] = seed
    elif kind == "music":
        allowed = {"prompt", "lyrics", "instrumental", "duration_seconds", "seed"}
        prompt = params.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT:
            raise GenerationError(f"music needs a prompt of at most {MAX_PROMPT} characters")
        out["prompt"] = prompt.strip()
        lyrics = params.get("lyrics")
        if lyrics is not None:
            if not isinstance(lyrics, str) or len(lyrics) > MAX_TEXT:
                raise GenerationError(f"lyrics must be text of at most {MAX_TEXT} characters")
            out["lyrics"] = lyrics.strip()
        instrumental = params.get("instrumental")
        if instrumental is not None:
            if not isinstance(instrumental, bool):
                raise GenerationError("instrumental must be true or false")
            out["instrumental"] = instrumental
        duration = params.get("duration_seconds")
        if duration is not None:
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or not 5 <= duration <= 600
            ):
                raise GenerationError("duration_seconds must be a number from 5 to 600")
            out["duration_seconds"] = float(duration)
        seed = params.get("seed")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31 - 1:
                raise GenerationError("seed must be a whole number from 0 to 2147483646")
            out["seed"] = seed
    else:
        allowed = {"text", "language", "voice", "instructions"}
        text = params.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
            raise GenerationError(f"a voice line needs text of at most {MAX_TEXT} characters")
        out["text"] = text.strip()
        for name, most in (("language", 32), ("voice", 200), ("instructions", 1000)):
            value = params.get(name)
            if value is not None:
                if not isinstance(value, str) or len(value) > most:
                    raise GenerationError(f"{name} must be text of at most {most} characters")
                out[name] = value.strip()
    unknown = set(params) - allowed
    if unknown:
        raise GenerationError(f"unknown {kind} parameters: {', '.join(sorted(unknown))}")
    return out


def gpu_busy() -> bool:
    """Something else holds or waits for the GPU: the queue is not empty, or a media model is busy."""
    from core.inference import gpu_coordinator

    if not gpu_coordinator.get().idle():
        return True
    try:
        from core.inference.chat_media_swap import _media_busy
        return bool(_media_busy())
    except Exception:  # noqa: BLE001 - no media backend: nothing running there
        return False


def _situation(
    project_id: str, kind: str, params: dict, *, force_local: bool
) -> tuple[dict, rules.Decision, dict]:
    from storage import creative_db

    conf = gen_settings.project_settings(project_id)
    kind_settings = conf["kinds"][kind]
    if kind == "voice" and runners.is_ready_voice(params.get("voice")):
        # These voices belong to one local model, whatever model the project speaks with.
        force_local, default = True, runners.READY_VOICE_MODEL
    else:
        default = None if kind_settings.get("local_model") else _default_model(kind, params)
    if default:
        kind_settings = {**kind_settings, "local_model": default}
        conf = {**conf, "kinds": {**conf["kinds"], kind: kind_settings}}
    units = rules.units_for(kind, params)
    decision = rules.decide(
        kind = kind,
        kind_settings = kind_settings,
        limits = conf["limits"],
        gpu_busy = gpu_busy(),
        spent_project = creative_db.spent_usd(project_id = project_id),
        spent_month = creative_db.spent_usd(month = month_now()),
        units = units,
        force_local = force_local,
        local_runner = kind in runners.LOCAL,
        remote_runner = kind in runners.REMOTE,
    )
    return conf, decision, units


def _default_model(kind: str, params: dict) -> Optional[str]:
    """The model for a kind the user has chosen none for: none for an image."""
    if kind == "voice" and runners.audio_model_downloaded(runners.READY_VOICE_MODEL):
        return runners.READY_VOICE_MODEL
    if kind == "music":
        models = MUSIC_MODELS
        # Stable Audio Small is far faster on a small card, but plays only, up to 120 s.
        if (
            params.get("instrumental")
            and not params.get("lyrics")
            and params.get("duration_seconds", 60) <= 120
        ):
            models = MUSIC_MODELS[::-1]
        found = next((m for m in models if runners.audio_model_downloaded(m)), None)
        # None on this machine: the runner then says which one to download.
        return found or DEFAULT_MUSIC_MODEL
    if kind == "video":
        from core.inference.media_model_index import VIDEO_TASK, resolve_local_media_model
        return next(
            (m for m in VIDEO_MODELS if resolve_local_media_model(m, task = VIDEO_TASK)), None
        )
    return None


def _local_view(kind: str, model: Optional[str]) -> dict:
    from core.inference import gpu_coordinator
    from storage import creative_db

    history = (
        creative_db.generations(kind = kind, model = model, route = "local", limit = 10) if model else []
    )
    view = rules.local_estimate(history)
    status = gpu_coordinator.get().status()
    view["gpu"] = status.get("gpu")
    view["queue"] = {
        "running": len(status.get("running") or []),
        "waiting": len(status.get("waiting") or []),
    }
    return view


def estimate(
    project_id: str,
    kind: str,
    params: Any,
    *,
    force_local: bool = False,
) -> dict:
    """What a generation would do now: where it would run, the time and GPU memory a local run took
    before, the cost a remote one would have, and how much of the limits is left."""
    from storage import creative_db

    clean = clean_params(kind, params)
    conf, decision, units = _situation(project_id, kind, clean, force_local = force_local)
    kind_settings = conf["kinds"][kind]
    remote = kind_settings.get("remote")
    remote_view = None
    if remote:
        cost = rules.remote_cost(remote, units)
        remote_view = {
            "provider": remote["provider_id"],
            "model": remote["model"],
            "usd": cost.usd,
            "source": cost.source,
            "basis": cost.basis,
        }
    spent_project = creative_db.spent_usd(project_id = project_id)
    spent_month = creative_db.spent_usd(month = month_now())
    return {
        "kind": kind,
        "mode": kind_settings["mode"],
        "route": decision.route,
        "reason": decision.reason,
        "local": {
            "model": kind_settings.get("local_model"),
            **_local_view(kind, kind_settings.get("local_model")),
        },
        "remote": remote_view,
        "limits": {
            **conf["limits"],
            "spent_project_usd": round(spent_project, 6),
            "spent_month_usd": round(spent_month, 6),
        },
    }


# --- running -----------------------------------------------------------------------------------------


def _on_loop(
    coro_factory,
    *,
    account,
    reservation,
    ctx: runners.Context,
    cancel: Optional[threading.Event],
    seconds: float = RUN_SECONDS,
):
    """Run a runner on the server loop, as this account and inside the GPU reservation; stop it when
    ``cancel`` is set."""
    from core.inference import gpu_coordinator
    from core.inference.media_chat_tools import server_loop
    from utils.account_context import arun_as

    loop = server_loop()
    if loop is None:
        raise runners.RunnerError("Ganjalf's server loop is not running; try again in a moment")

    async def inside():
        token = gpu_coordinator.enter(reservation) if reservation is not None else None
        try:
            return await coro_factory()
        finally:
            if token is not None:
                gpu_coordinator._inside.reset(token)  # noqa: SLF001

    future = asyncio.run_coroutine_threadsafe(arun_as(account, inside()), loop)
    deadline = time.monotonic() + seconds
    stopped = False
    while True:
        try:
            return future.result(timeout = 0.25)
        except concurrent.futures.TimeoutError:
            pass
        except runners.RunnerError:
            raise
        except Exception as exc:  # noqa: BLE001 - a bug: logged in full, told to the caller
            logger.exception("creative generation: the runner failed")
            raise runners.RunnerError(f"unexpected error: {type(exc).__name__}: {exc}") from None
        if not stopped and (
            (cancel is not None and cancel.is_set()) or time.monotonic() > deadline
        ):
            stopped = True
            ctx.cancel.set()
            for stop in ctx.on_stop:
                try:
                    stop()
                except Exception:  # noqa: BLE001
                    pass
        # A stopped run still ends its own cleanup (unloading its model, loading the chat back).


def _chat_back(
    coordinator,
    cancel: Optional[threading.Event],
    seconds: float = 900.0,
) -> None:
    """A tool call returns to its chat turn, which goes on answering on the chat model: wait until
    the queue has loaded back the chat it unloaded (at once when nothing else is queued, else after
    the jobs ahead). Live, returning earlier failed the turn's next round (no chat server yet)."""
    deadline = time.monotonic() + seconds
    # Another generation of the same message follows: the chat comes back after the last one.
    while not coordinator.batching() and coordinator.chat_out() and time.monotonic() < deadline:
        if cancel is not None and cancel.is_set():
            return
        time.sleep(0.25)


def _displaces_chat(kind: str, peak_mib: Optional[int]) -> bool:
    """Whether the local model for ``kind`` takes the loaded chat model down while it works. It does
    where one model at a time is kept; with more kept (Settings, When they fit), only if this one is
    known not to fit beside the others, or has never been measured here."""
    from core.inference import gpu_arbiter, gpu_coordinator, gpu_residency

    if kind in ("voice", "music"):
        return True  # an audio model works in the chat's own slot
    if gpu_arbiter.CHAT not in gpu_arbiter.residents():
        return False
    if gpu_residency.current_policy() == "off" or not peak_mib:
        return True
    reading = gpu_coordinator.get().meter.read()
    return reading is None or reading.free_mib < peak_mib + gpu_residency.FIT_MARGIN_MIB


def _run_local(
    kind: str,
    params: dict,
    model: str,
    *,
    label: str,
    project_id: str,
    account,
    ctx,
    cancel,
    in_turn: bool = False,
):
    from core.inference import gpu_coordinator
    from storage import creative_db

    expected = rules.local_estimate(
        creative_db.generations(kind = kind, model = model, route = "local", limit = 10)
    )
    coordinator = gpu_coordinator.get()
    try:
        reservation = coordinator.begin(
            gpu_coordinator.GENERATION,
            label,
            project = project_id,
            seconds = expected["seconds"],
            cancelled = (cancel.is_set if cancel is not None else None),
            beside_turns = 1 if in_turn else 0,
            displaces_chat = _displaces_chat(kind, expected["peak_mib"]),
        )
    except (gpu_coordinator.NoRoom, gpu_coordinator.WaitedTooLong) as exc:
        raise runners.RunnerError(f"the GPU did not become free: {exc}") from None
    started = time.monotonic()
    failed = True
    try:
        output = _on_loop(
            lambda: runners.LOCAL[kind](params, model, ctx),
            account = account,
            reservation = reservation,
            ctx = ctx,
            cancel = cancel,
            seconds = VIDEO_RUN_SECONDS if kind == "video" else RUN_SECONDS,
        )
        failed = False
    finally:
        coordinator.end(reservation, failed = failed)
        if in_turn:
            _chat_back(coordinator, cancel)
    seconds = round(time.monotonic() - started, 2)
    info = reservation.as_dict()
    # The card's highest use while the generation held it (the chat it unloaded is not in it).
    peak = reservation.peak_used_mib
    return output, {
        "seconds": seconds,
        "peak_mib": int(peak) if isinstance(peak, (int, float)) and peak > 0 else None,
        "waited_seconds": info.get("waitedSeconds"),
        "unloaded": info.get("unloaded"),
    }


def _run_remote(kind: str, params: dict, remote: dict, *, account, ctx, cancel):
    started = time.monotonic()
    output = _on_loop(
        lambda: runners.REMOTE[kind](params, remote["provider_id"], remote["model"], ctx),
        account = account,
        reservation = None,
        ctx = ctx,
        cancel = cancel,
    )
    return output, {"seconds": round(time.monotonic() - started, 2)}


# --- recording -----------------------------------------------------------------------------------------


def _record(
    project_id: str, workdir: str, kind: str, output: runners.Output, generation: dict, by: str
) -> dict:
    """Move the file into assets/generated/, write the ledger line (the money is spent either way),
    then add the asset to creative.json with the ledger line's number."""
    from core.creative import assets, changes, layout, schema

    from storage import creative_db

    asset_kind, folder_name = ASSET[kind]
    folder = os.path.join(workdir, "assets", "generated", folder_name)
    os.makedirs(folder, exist_ok = True)
    doc, _, _ = layout.read(workdir)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    asset_id = assets._asset_id(doc, f"{kind}-{stamp}-{uuid.uuid4().hex[:6]}")  # noqa: SLF001
    target = os.path.join(folder, f"{asset_id}.{output.ext}")
    shutil.move(output.path, target)
    output.path = target
    rel = os.path.relpath(target, workdir).replace(os.sep, "/")
    generation["ledger"] = creative_db.record_generation(
        {
            "project_id": project_id,
            "kind": kind,
            "route": generation["route"],
            "provider": generation.get("provider"),
            "model": generation["model"],
            "usd": generation.get("usd") or 0.0,
            "usd_source": generation.get("usd_source") or "local",
            "seconds": generation.get("seconds"),
            "peak_mib": generation.get("peak_mib"),
            "asset_path": rel,
            "month": month_now(),
            "at": int(time.time() * 1000),
        }
    )
    st = os.stat(target)
    entry = {
        "id": asset_id,
        "path": rel,
        "origin": "generated",
        "kind": asset_kind,
        "sha256": assets.sha256_of(target),
        "bytes": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "added": schema.now(),
        "by": by,
        "generation": generation,
    }
    if kind == "music":
        from core.creative.pipeline import approvals
        approvals.record_music(workdir, entry["sha256"])
    if kind == "voice":
        voice = (generation.get("params") or {}).get("voice")
        local = generation["route"] == "local"
        creative_db.record_voice_take(
            project_id,
            entry["sha256"],
            rel,
            voice if local and creative_db.is_saved_voice(voice) else "",
            str(generation["model"]),
        )
    with layout.lock(workdir):
        for attempt in range(5):
            doc, sha, _ = layout.read(workdir)
            doc.setdefault("assets", []).append(entry)
            doc["updated"] = schema.now()
            try:
                layout.write(workdir, doc, expect = sha)
                break
            except layout.ConflictError:
                if attempt == 4:
                    raise
                time.sleep(0.05)
    changes.record(project_id, workdir)
    return entry


# --- the whole request ---------------------------------------------------------------------------------


def generate(
    project_id: str,
    workdir: str,
    kind: str,
    params: Any,
    *,
    confirmation: Optional[str] = None,
    force_local: bool = False,
    by: str = "agent",
    cancel: Optional[threading.Event] = None,
    account: Any = None,
    in_turn: bool = False,
    tell = None,
) -> dict:
    """``in_turn``: asked by a tool call, inside a chat turn that waits for it, and shows what ``tell`` is told."""
    from storage import creative_db
    from utils.account_context import current_account

    clean = clean_params(kind, params)
    account = account if account is not None else current_account()
    subject = getattr(account, "username", None) or "unsloth"
    conf, decision, units = _situation(project_id, kind, clean, force_local = force_local)
    kind_settings = conf["kinds"][kind]
    remote = kind_settings.get("remote")
    approved = None
    if confirmation:
        approved = _take_confirmation(project_id, confirmation, kind, clean, remote)
        decision = rules.Decision(
            "remote",
            "the user approved this cost",
            fallback_local = bool(kind_settings.get("local_model")) and kind in runners.LOCAL,
            estimate = rules.Estimate(
                approved.get("estimateUsd"),
                "configured_price" if approved.get("estimateUsd") is not None else "unknown",
                "approved by the user",
            ),
        )
    if decision.route == "refuse":
        return {"status": "refused", "kind": kind, "reason": decision.reason}
    if decision.route == "confirm":
        cid = uuid.uuid4().hex
        creative_db.add_confirmation(
            {
                "id": cid,
                "project_id": project_id,
                "kind": kind,
                "provider": remote["provider_id"],
                "model": remote["model"],
                "estimate_usd": decision.estimate.usd if decision.estimate else None,
                "reason": decision.reason,
                "request": {"kind": kind, "params": clean},
            }
        )
        return {
            "status": "needs_confirmation",
            "kind": kind,
            "confirmation": cid,
            "reason": decision.reason,
            "estimate": _estimate_dict(decision.estimate),
            "local_alternative": decision.fallback_local,
        }

    notes: list[str] = []
    title = _title(workdir)
    with tempfile.TemporaryDirectory(prefix = "ganjalf-gen-") as scratch:
        ctx = runners.Context(subject = subject, scratch = scratch, in_turn = in_turn, tell = tell)
        if decision.route == "remote":
            try:
                output, timing = _run_remote(
                    kind, clean, remote, account = account, ctx = ctx, cancel = cancel
                )
                cost = rules.remote_cost(remote, {**units, **output.units}, measured = True)
                generation = {
                    "route": "remote",
                    "provider": remote["provider_id"],
                    "model": remote["model"],
                    "usd": cost.usd if cost.usd is not None else 0.0,
                    "usd_source": cost.source,
                    "usd_basis": cost.basis,
                }
            except runners.Unreachable as exc:
                if not decision.fallback_local:
                    return {
                        "status": "failed",
                        "kind": kind,
                        "reason": f"the provider could not be reached: {exc}",
                    }
                notes.append(
                    f"the provider could not be reached ({exc}); generated locally instead"
                )
                if approved is not None:
                    creative_db.decide_confirmation(confirmation, "unused", expect = "used")
                decision = rules.Decision("local", "the provider could not be reached")
            except runners.RunnerError as exc:
                if approved is not None:
                    # Nothing was generated: the approval stays for another try.
                    creative_db.decide_confirmation(confirmation, "approved", expect = "used")
                return {"status": "failed", "kind": kind, "reason": str(exc)}
        if decision.route == "local":
            model = kind_settings["local_model"]
            try:
                output, timing = _run_local(
                    kind,
                    clean,
                    model,
                    label = f"{kind} for {title}",
                    project_id = project_id,
                    account = account,
                    ctx = ctx,
                    cancel = cancel,
                    in_turn = in_turn,
                )
            except runners.RunnerError as exc:
                return {"status": "failed", "kind": kind, "reason": str(exc), "notes": notes}
            generation = {"route": "local", "model": model, "usd": 0.0, "usd_source": "local"}
        generation.update(
            {
                "params": clean,
                "reason": decision.reason,
                "by": by,
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "seconds": timing.get("seconds"),
                "peak_mib": timing.get("peak_mib"),
                **({"confirmation": confirmation} if confirmation else {}),
                **({"output": output.meta} if output.meta else {}),
            }
        )
        if timing.get("waited_seconds"):
            generation["waited_seconds"] = timing["waited_seconds"]
        entry = _record(project_id, workdir, kind, output, generation, by)
        notes.extend(ctx.notes)
    return {"status": "done", "kind": kind, "asset": entry, "notes": notes}


def _estimate_dict(estimate: Optional[rules.Estimate]) -> Optional[dict]:
    if estimate is None:
        return None
    return {"usd": estimate.usd, "source": estimate.source, "basis": estimate.basis}


def _title(workdir: str) -> str:
    try:
        from core.creative import layout
        doc, _, _ = layout.read(workdir)
        return str(doc.get("title") or os.path.basename(workdir))[:80]
    except Exception:  # noqa: BLE001
        return os.path.basename(workdir)


def _take_confirmation(
    project_id: str, cid: str, kind: str, params: dict, remote: Optional[dict]
) -> dict:
    """The user's approval of exactly this request, used once."""
    from storage import creative_db

    found = [c for c in creative_db.confirmations(project_id = project_id) if c["id"] == cid]
    if not found:
        raise GenerationError("no such confirmation for this project")
    item = found[0]
    if item["state"] == "pending":
        raise GenerationError("the user has not approved this cost yet")
    if item["state"] != "approved":
        raise GenerationError(f"this confirmation is {item['state']}, not approved")
    if item["request"] != {"kind": kind, "params": params}:
        raise GenerationError("the confirmation was for a different request")
    if not remote or (remote["provider_id"], remote["model"]) != (item["provider"], item["model"]):
        raise GenerationError("the provider or model changed since the user approved; ask again")
    if not creative_db.decide_confirmation(cid, "used", expect = "approved"):
        raise GenerationError("this confirmation was already used")
    return item


def decide_confirmation(project_id: str, cid: str, approve: bool) -> dict:
    """The user's answer. Only from the app (routes/creative.py), never from an agent or an API key."""
    from storage import creative_db

    found = [c for c in creative_db.confirmations(project_id = project_id) if c["id"] == cid]
    if not found:
        raise GenerationError("no such confirmation for this project")
    if not creative_db.decide_confirmation(cid, "approved" if approve else "declined"):
        raise GenerationError(f"this confirmation is already {found[0]['state']}")
    return [c for c in creative_db.confirmations(project_id = project_id) if c["id"] == cid][0]


# --- the agent's tool ----------------------------------------------------------------------------------

TOOL = {
    "type": "function",
    "function": {
        "name": "creative_generate",
        "description": (
            "Generate an image, a short video clip from a description (no pictures needed), a voice "
            "line or a piece of music (a song or an instrumental) for this Creative Studio project. When the user asks for only one of these, call this and give "
            "them the file: no brief, storyboard or film is needed. It goes into "
            "assets/generated/ and is recorded in creative.json with the model, the parameters and the "
            "cost. Where it runs (this machine's GPU or a remote provider) follows the user's settings; "
            "a cost over the user's limits is never spent without the user: the result then says "
            "needs_confirmation with an id, and you tell the user, who approves it in the app; once they "
            "have, call again with the same kind and params and that confirmation. local: true always "
            "generates on this machine (it waits for the GPU and costs nothing). estimate_only: true says "
            "where it would run, how long it took before and what it would cost, without generating."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": list(KINDS)},
                "params": {
                    "type": "object",
                    "description": (
                        "image: prompt (the full prompt), width, height (256-2048; for a film, its main shape: the other formats are cut from it), seed, negative_prompt. "
                        "video: prompt, negative_prompt, seconds (1-30, short is much faster), width and height together, seed. "
                        "voice: text, language (e.g. 'it'), voice (a saved voice id or, for local generation, 'saved:Exact voice name', or a ready voice, nobody's recording: 'ready:F1' to 'ready:F5' female, 'ready:M1' to 'ready:M5' male), instructions. "
                        "music: prompt (genre, mood, instruments, tempo), lyrics (optional, with [verse] / [chorus] lines; write them for a sung song), instrumental (true when nobody sings), duration_seconds (5-600), seed; a sound such as rain or a fire can be asked for the same way, then checked. audio.mix of creative_app puts them together."
                    ),
                },
                "local": {"type": "boolean"},
                "estimate_only": {"type": "boolean"},
                "confirmation": {"type": "string"},
            },
            "required": ["kind", "params"],
        },
    },
}


def offered(workdir: Optional[str]) -> bool:
    from core.creative.apps import service as apps
    return apps.offered(workdir)


def tool(
    arguments: Any,
    workdir: str,
    cancel: Optional[threading.Event] = None,
    tell = None,
) -> str:
    """``tell``: where the badge of the running tool is kept up to date (tool_stream_exec)."""
    from storage import creative_db

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return "Error: creative_generate arguments are not valid JSON"
    if not isinstance(arguments, dict):
        return "Error: creative_generate needs an object with kind and params"
    real = os.path.realpath(workdir or "")
    project_id = creative_db.project_for_workdir(real)
    if project_id is None:
        return "Error: this chat's folder is not a Creative Studio project"
    kind = str(arguments.get("kind") or "")
    try:
        if arguments.get("estimate_only"):
            result: dict = {
                "status": "estimate",
                **estimate(
                    project_id,
                    kind,
                    arguments.get("params"),
                    force_local = bool(arguments.get("local")),
                ),
            }
        else:
            result = generate(
                project_id,
                real,
                kind,
                arguments.get("params"),
                confirmation = arguments.get("confirmation") or None,
                force_local = bool(arguments.get("local")),
                by = "agent",
                cancel = cancel,
                in_turn = True,
                tell = tell,
            )
    except GenerationError as exc:
        return f"Error: {exc}"
    if result["status"] == "done":
        asset = result["asset"]
        gen = asset["generation"]
        cost = (
            "no cost (local)"
            if gen["route"] == "local"
            else f"${gen['usd']:.4f} ({gen.get('usd_basis')})"
        )
        text = (
            f"Generated {asset['path']} (asset {asset['id']}) with {gen['model']}"
            f"{' on ' + gen['provider'] if gen.get('provider') else ' on this machine'}, {cost}, "
            f"in {gen.get('seconds')} s."
        )
        if result.get("notes"):
            text += " " + " ".join(result["notes"])
        return text + "\n" + json.dumps(result, ensure_ascii = False)
    if result["status"] == "needs_confirmation":
        return (
            "Not generated: the user must approve this cost first ("
            + result["reason"]
            + "). Tell the "
            f"user; they approve it in the app. Then call again with confirmation '{result['confirmation']}'."
            + (
                ""
                if not result.get("local_alternative")
                else " Or call again with local: true to generate it on this machine at no cost."
            )
            + "\n"
            + json.dumps(result, ensure_ascii = False)
        )
    if result["status"] in ("refused", "failed"):
        return (
            f"Error: not generated: {result['reason']}"
            + "\n"
            + json.dumps(result, ensure_ascii = False)
        )
    return json.dumps(result, ensure_ascii = False)
