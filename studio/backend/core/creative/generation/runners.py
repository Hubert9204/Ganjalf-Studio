# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M5: what actually generates an image or a voice line, locally or through a
provider already configured in Ganjalf.

Each runner is a coroutine run on the server loop, and returns an ``Output``: a file in a scratch
folder, which the service moves into the project. They reuse Ganjalf's own paths, so nothing here
loads a model or reaches a provider in a way Ganjalf did not already:

- local image: the image model chosen for the project is loaded through the same load route the image
  auto-switch uses (it saves the chat's KV and unloads the chat through the arbiter), the image is
  rendered by the same core as the Images page, and the model this runner loaded is unloaded after;
- local voice: the TTS model loads in the chat slot through /audio/speech with this request allowed to
  switch; the chat model loaded before is snapshotted with its KV first and loaded back after;
- remote image and voice: /images/generate and /audio/speech with ``provider_id``, the paths the
  Images and Audio pages use for a saved connection.

The local runners run inside a GPU reservation the service takes (core/inference/gpu_coordinator.py),
so the queue orders them with renders, exports and other generations.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import math
import os
import shutil
import tempfile
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger(__name__)

VIDEO_LOAD_SECONDS = 900.0


class RunnerError(RuntimeError):
    """The generation failed; the message is for the user."""


class Unreachable(RunnerError):
    """The provider could not be reached (no network, DNS, a timeout, a 5xx from the gateway)."""


@dataclass
class Output:
    path: str
    ext: str
    meta: dict = field(default_factory = dict)
    # Units the provider is paid by: images, seconds of audio, characters of text.
    units: dict = field(default_factory = dict)


@dataclass
class Context:
    subject: str
    scratch: str
    cancel: threading.Event = field(default_factory = threading.Event)
    on_stop: list = field(default_factory = list)
    # What the user should know about a generation that still succeeded.
    notes: list = field(default_factory = list)
    # Asked by a tool call: the chat turn that asked is itself an active generation.
    in_turn: bool = False
    # Takes {"status": ...} for the badge of the running tool; None where nobody is looking.
    tell: Optional[Callable[[dict], None]] = None

    def stopped(self) -> bool:
        return self.cancel.is_set()

    def told(self, status: str) -> None:
        if self.tell is None:
            return
        try:
            self.tell({"status": status})
        except Exception:  # noqa: BLE001 - a badge never costs a generation
            logger.debug("the badge was not updated", exc_info = True)


class _HowFar:
    """The share done and the time left, by the pace of the steps since the first one: that one also pays for the
    text encoder, and four minutes for ten were promised with it."""

    def __init__(self, clock = time.monotonic) -> None:
        self._clock = clock
        self._first: Optional[tuple[int, float]] = None
        self._said = ""

    def after(self, progress: Optional[dict]) -> str:
        """What the badge says now; "" while there is nothing new to say."""
        step, total = (int((progress or {}).get(key) or 0) for key in ("step", "total"))
        if step <= 0 or total <= 0:
            return ""
        now = self._clock()
        if self._first is None or step < self._first[0]:
            self._first = (step, now)
        done, began = self._first
        said = f"{min(99, round(100 * step / total))}%"
        if step > done:
            left = (now - began) / (step - done) * (total - step)
            said += f" · ~{math.ceil(left / 60)} min" if left >= 60 else " · <1 min"
        if said == self._said:
            return ""
        self._said = said
        return said


def _http_text(exc: Exception) -> str:
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict):
        error = detail.get("error")
        detail = detail.get("message") or (
            error.get("message") if isinstance(error, dict) else error
        )
    return str(detail or exc)


def _network_failure(exc: Optional[BaseException]) -> bool:
    """A provider we could not reach (no network, DNS, a refused connection, a timeout), as opposed to
    one that answered with an error. Ganjalf's routes answer both with a 502, so the cause decides."""
    import socket

    try:
        import httpx
        unreachable: tuple = (httpx.TransportError, httpx.TimeoutException)
    except ImportError:  # pragma: no cover
        unreachable = ()
    seen = 0
    while exc is not None and seen < 8:
        if unreachable and isinstance(exc, unreachable):
            return True
        if isinstance(exc, (ConnectionError, TimeoutError, socket.gaierror)):
            return True
        exc, seen = exc.__cause__ or exc.__context__, seen + 1
    return False


def _wav_seconds(data: bytes) -> Optional[float]:
    try:
        with wave.open(io.BytesIO(data), "rb") as handle:
            frames, rate = handle.getnframes(), handle.getframerate()
        return round(frames / float(rate), 3) if rate else None
    except (wave.Error, EOFError):
        return None


def _write(ctx: Context, data: bytes, ext: str) -> str:
    fd, path = tempfile.mkstemp(dir = ctx.scratch, suffix = "." + ext)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return path


def _copy_gallery_image(ctx: Context, image) -> str:
    from core.inference import image_gallery

    source = image_gallery.image_path(image.id)
    if source is None:
        raise RunnerError("the generated image is missing from the gallery")
    fd, path = tempfile.mkstemp(dir = ctx.scratch, suffix = ".png")
    os.close(fd)
    shutil.copyfile(source, path)
    return path


# --- images ----------------------------------------------------------------------------------------


async def local_image(params: dict, model: str, ctx: Context) -> Output:
    from fastapi import HTTPException

    from core.inference.chat_media_swap import StudioImage, SwapStopped, SwapUnavailable
    from core.inference.generate_image_tool import _build_request, _generate, offers_txt2img
    from core.inference import gpu_coordinator
    from core.inference.generation_ticket import GenerationTicket
    from core.inference.gpu_arbiter import DIFFUSION
    from core.inference.media_chat_tools import media_chat_status
    from core.inference.media_model_index import resident_is_pick
    from core.inference.media_switch_backends import backend_for

    coordinator = gpu_coordinator.get()
    ticket = GenerationTicket()
    ctx.on_stop.append(ticket.stop)
    image = StudioImage(ctx.subject, render = None)  # type: ignore[arg-type]
    try:
        await image.prepare(model)
    except SwapUnavailable as exc:
        raise RunnerError(str(exc).removeprefix("Error: ")) from None
    pick = image._prepared[1]  # noqa: SLF001
    status = await asyncio.to_thread(backend_for(DIFFUSION).status) or {}
    loaded_here = False
    if not (status.get("loaded") and resident_is_pick(status, model, pick)):
        try:
            await image.load(model, ctx.stopped)
        except SwapStopped:
            raise RunnerError("stopped") from None
        except HTTPException as exc:
            raise RunnerError(f"the image model did not load: {_http_text(exc)}") from None
        loaded_here = True
    try:
        status = await asyncio.to_thread(media_chat_status, "text-to-image")
        if status is None:
            raise RunnerError("the image model is not loaded")
        if not offers_txt2img(status):
            raise RunnerError(f"{model} only edits images")
        try:
            request = _build_request(params, params["prompt"], status)
        except (TypeError, ValueError) as exc:
            raise RunnerError(f"invalid image parameters: {exc}") from None
        if ctx.stopped():
            raise RunnerError("stopped")
        try:
            response = await _generate(request, ticket)
        except HTTPException as exc:
            raise RunnerError(_http_text(exc)) from None
        if not response.images:
            raise RunnerError("the image model returned no image")
        picture = response.images[0]
        path = await asyncio.to_thread(_copy_gallery_image, ctx, picture)
        return Output(
            path = path,
            ext = "png",
            meta = {"width": picture.width, "height": picture.height, "seed": picture.seed},
            units = {"images": 1},
        )
    finally:
        if (
            ctx.in_turn
            and coordinator.batching()
            and not ctx.stopped()
            and (loaded_here or coordinator.left(DIFFUSION))
        ):
            coordinator.leave(DIFFUSION, model)  # the next of this message uses it as it is
        elif loaded_here:
            try:
                await image.unload()
            except Exception as exc:  # noqa: BLE001 - the next load evicts it anyway
                logger.warning("creative generation: image model unload failed: %s", exc)


async def remote_image(params: dict, provider_id: str, model: str, ctx: Context) -> Output:
    from fastapi import HTTPException

    from core.inference.chat_media_swap import _in_process_request
    from models.inference import DiffusionGenerateRequest
    from routes.inference import _external_image_generation

    fields: dict[str, Any] = {
        "prompt": params["prompt"],
        "provider_id": provider_id,
        "model": model,
    }
    for name in ("width", "height"):
        if params.get(name) is not None:
            fields[name] = int(params[name])
    try:
        body = DiffusionGenerateRequest(**fields)
    except (TypeError, ValueError) as exc:
        raise RunnerError(f"invalid image parameters: {exc}") from None
    try:
        response = await _external_image_generation(body, _in_process_request())
    except HTTPException as exc:
        if _network_failure(exc):
            raise Unreachable(_http_text(exc)) from None
        raise RunnerError(_http_text(exc)) from None
    except Exception as exc:  # noqa: BLE001
        if _network_failure(exc):
            raise Unreachable(str(exc)) from None
        raise
    if not response.images:
        raise RunnerError("the provider returned no image")
    picture = response.images[0]
    path = await asyncio.to_thread(_copy_gallery_image, ctx, picture)
    return Output(
        path = path,
        ext = "png",
        meta = {"width": picture.width, "height": picture.height},
        units = {"images": 1},
    )


# --- video -----------------------------------------------------------------------------------------


# The words of a load refused for want of memory (core/inference/video.py).
_NO_ROOM = "GiB of available VRAM"
VIDEO_LOAD_TRIES = 3
VIDEO_SETTLE_SECONDS = 4.0


async def _load_video_model(model: str, ctx: Context) -> bool:
    """Load ``model``, again when it was refused for memory: for some seconds after the chat model is
    unloaded the card still reads as partly full, and a clip that fits was refused for it."""
    for left in range(VIDEO_LOAD_TRIES - 1, -1, -1):
        try:
            return await _load_video_model_once(model, ctx)
        except RunnerError as exc:
            if not left or _NO_ROOM not in str(exc) or ctx.stopped():
                raise
            logger.info("creative generation: %s; trying again", exc)
            await asyncio.sleep(VIDEO_SETTLE_SECONDS)
    raise AssertionError("unreachable")


async def _load_video_model_once(model: str, ctx: Context) -> bool:
    """Load ``model`` on the video backend. True when this call loaded it, so it unloads it after."""
    from fastapi import HTTPException

    from core.inference.gpu_arbiter import VIDEO
    from core.inference.media_auto_switch import _resolve_pick, _start_load
    from core.inference.media_model_index import VIDEO_TASK, resident_is_pick
    from core.inference.media_switch_backends import backend_for

    pick = await asyncio.to_thread(_resolve_pick, VIDEO, model, VIDEO_TASK)
    if pick is None:
        raise RunnerError(f"no downloaded video model matches '{model}': download it first")
    backend = backend_for(VIDEO)
    status = await asyncio.to_thread(backend.status) or {}
    if status.get("loaded") and resident_is_pick(status, model, pick):
        return False
    try:
        await _start_load(VIDEO, pick, ctx.subject)
    except HTTPException as exc:
        raise RunnerError(f"the video model did not load: {_http_text(exc)}") from None
    deadline = time.monotonic() + VIDEO_LOAD_SECONDS
    while True:
        if ctx.stopped():
            await _unload_video_model()
            raise RunnerError("stopped")
        progress = await asyncio.to_thread(backend.load_progress) or {}
        phase = progress.get("phase")
        if phase == "error":
            raise RunnerError(f"the video model did not load: {progress.get('error')}")
        if phase in (None, "ready"):
            status = await asyncio.to_thread(backend.status) or {}
            if resident_is_pick(status, model, pick):
                return True
            raise RunnerError("the video model was replaced by another load")
        if time.monotonic() >= deadline:
            await _unload_video_model()
            raise RunnerError("the video model took too long to load")
        await asyncio.sleep(0.25)


async def _unload_video_model() -> None:
    from core.inference.gpu_arbiter import VIDEO, release_if
    from core.inference.media_switch_backends import backend_for

    backend = backend_for(VIDEO)
    try:
        await asyncio.to_thread(backend.unload)
        await asyncio.to_thread(
            release_if,
            VIDEO,
            lambda: not backend.loading_repo_ids() and not backend.status()["loaded"],
        )
    except Exception as exc:  # noqa: BLE001 - the next load evicts it anyway
        logger.warning("creative generation: video model unload failed: %s", exc)


def _video_body(params: dict):
    from models.inference import VideoJobCreateRequest

    fields: dict[str, Any] = {"prompt": params["prompt"]}
    if params.get("seconds"):
        fields["seconds"] = f"{params['seconds']:g}"
    if params.get("width"):
        fields["size"] = f"{params['width']}x{params['height']}"
    for name in ("seed", "negative_prompt"):
        if params.get(name) is not None and params.get(name) != "":
            fields[name] = params[name]
    try:
        return VideoJobCreateRequest(**fields)
    except (TypeError, ValueError) as exc:
        raise RunnerError(f"invalid video parameters: {exc}") from None


def _video_progress() -> Optional[dict]:
    """Of this account's own job; a badge is not worth an error."""
    from core.inference.video import get_video_backend
    from utils.account_context import current_account

    try:
        return get_video_backend().generate_progress(expected_account = current_account().account_id)
    except Exception:  # noqa: BLE001
        return None


async def _render_video(body, ctx: Context) -> Output:
    """One job on the loaded video model; it is also listed on the Video page."""
    from fastapi import HTTPException

    from core.inference import media_keepwarm, video_gallery
    from core.inference.gpu_arbiter import VIDEO
    from core.inference.video import get_video_backend
    from routes.video import _create_openai_video, _lookup_video
    from utils.account_context import current_account

    await media_keepwarm.begin_request(VIDEO)
    created = False
    try:
        job = await _create_openai_video(body, None, ctx.subject, None)
        created = True
    except HTTPException as exc:
        raise RunnerError(_http_text(exc)) from None
    finally:
        media_keepwarm.end_request(VIDEO, counted = created)
    stopped = False
    how_far = _HowFar()
    while True:
        view = await asyncio.to_thread(_lookup_video, job.id)
        if view is None:
            raise RunnerError("stopped" if stopped else "the video was removed before it finished")
        if view.status == "completed":
            break
        if view.status == "failed":
            reason = view.error.message if view.error else "video generation failed"
            raise RunnerError("stopped" if stopped else reason)
        if ctx.stopped() and not stopped:
            stopped = True
            account = current_account()
            try:
                await asyncio.to_thread(
                    get_video_backend().cancel_generate,
                    expected_video_id = job.id,
                    expected_account = account.account_id,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("creative generation: video job not stopped: %s", exc)
        if ctx.tell is not None and not stopped:
            said = how_far.after(await asyncio.to_thread(_video_progress))
            if said:
                ctx.told(f"Generating video: {said}")
        await asyncio.sleep(1.0)
    source = await asyncio.to_thread(video_gallery.owned_video_path, job.id)
    if source is None:
        raise RunnerError("the finished video is missing from the Video page")
    target = os.path.join(ctx.scratch, "out.mp4")
    await asyncio.to_thread(shutil.copyfile, source, target)
    try:
        seconds = float(view.seconds)
    except (TypeError, ValueError):
        seconds = 0.0
    return Output(
        path = target,
        ext = "mp4",
        meta = {"seconds": seconds, "size": view.size},
        units = {"seconds": seconds},
    )


def _fitting_size(params: dict, model: str, ctx: Context) -> dict:
    """A size the video model was not trained for becomes its nearest one: the shape asked for first,
    then the number of pixels. Asking for Full HD is not a reason to have no video."""
    from core.inference.video_families import (
        VideoShapeError,
        detect_video_family,
        validate_video_request_shape,
    )

    width, height = params.get("width"), params.get("height")
    family = detect_video_family(model) if width and height else None
    if family is None:
        return params
    try:
        validate_video_request_shape(family, width, height)
        return params
    except VideoShapeError:
        pass
    sizes = [(int(w), int(h)) for w, h in family.resolution_presets]
    if not sizes:
        return params

    def far(size: tuple[int, int]) -> tuple[float, int]:
        shape = abs(math.log((size[0] / size[1]) / (width / height)))
        return round(shape, 1), abs(size[0] * size[1] - width * height)

    best = min(sizes, key = far)
    ctx.notes.append(
        f"{width}x{height} is not a size this video model makes: the clip is {best[0]}x{best[1]}. "
        "A film fits it to its own frame."
    )
    return {**params, "width": best[0], "height": best[1]}


async def local_video(params: dict, model: str, ctx: Context) -> Output:
    body = _video_body(_fitting_size(params, model, ctx))
    loaded_here = await _load_video_model(model, ctx)
    try:
        if ctx.stopped():
            raise RunnerError("stopped")
        return await _render_video(body, ctx)
    finally:
        if loaded_here:
            await _unload_video_model()


# --- voice -----------------------------------------------------------------------------------------


def _speech_body(params: dict, **extra):
    from models.inference import AudioSpeechRequest

    fields: dict[str, Any] = {"input": params["text"], "response_format": "wav", **extra}
    for name in ("language", "voice", "instructions"):
        if params.get(name):
            fields[name] = params[name]
    try:
        return AudioSpeechRequest(**fields)
    except (TypeError, ValueError) as exc:
        raise RunnerError(f"invalid voice parameters: {exc}") from None


def _voice_output(ctx: Context, response, text: str) -> Output:
    data = getattr(response, "body", None)
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise RunnerError("the voice model returned no audio")
    seconds = _wav_seconds(bytes(data))
    if seconds is None:
        raise RunnerError("the voice model did not return a WAV file")
    return Output(
        path = _write(ctx, bytes(data), "wav"),
        ext = "wav",
        meta = {"seconds": seconds},
        units = {"seconds": seconds, "chars": len(text)},
    )


def _resolve_saved_voice(params: dict) -> dict:
    """Resolve an explicitly named saved local voice in the current account, never a remote voice.

    Keep plain IDs and model-native voice arguments unchanged. The prefix avoids accidentally
    selecting a user's saved voice when a built-in voice happens to have the same name.
    """
    voice = params.get("voice")
    if not isinstance(voice, str) or not voice.startswith("saved:"):
        return params
    from core.inference import audio_voices

    name = voice.removeprefix("saved:").strip()
    matches = [item["id"] for item in audio_voices.list_voices() if item["name"] == name]
    if len(matches) != 1:
        raise RunnerError(
            "saved voice name is not unique; use its id" if matches else "saved voice not found"
        )
    return {**params, "voice": matches[0]}


async def _in_chat_slot(
    ctx: Context,
    run: Callable[[Any], Awaitable[Any]],
    model: str = "",
    *,
    stays: bool = False,
) -> Any:
    """Run an audio model in the chat slot, and load back the chat model that was there.

    ``run(request)`` gets an in-process request allowed to switch models. The chat model is
    snapshotted with its KV first and restored after, whatever happens.

    Inside a chat turn the chat model is also unloaded first, as for an image: a load over a
    resident chat model is refused while that very turn counts as generating. Never when another
    chat is generating too.

    When more generations of the same message follow, the chat model stays out and, with ``stays``,
    the audio model stays in for the next one: the queue puts both right after the last.
    """
    from core.inference.chat_media_swap import (
        StudioChat,
        SwapUnavailable,
        _in_process_request,
    )
    from core.inference.llama_keepwarm import end_in_process_request
    from routes.inference import allow_model_switch_for_request

    from core.inference import gpu_arbiter, gpu_coordinator

    coordinator = gpu_coordinator.get()
    kept = coordinator.left("chat")
    if kept and kept != model:
        # The audio model of the call before, and this one is another: its load would be refused.
        await asyncio.to_thread(coordinator.residents.evict_left, "chat")
        coordinator.gone("chat")
    chat = StudioChat(ctx.subject)
    try:
        snap = await chat.snapshot()
    except SwapUnavailable as exc:
        raise RunnerError(str(exc).removeprefix("Error: ")) from None
    take_down = snap is not None and ctx.in_turn
    if take_down:
        _require_only_this_turn()
    kv = await chat.save_kv(snap, ctx.stopped) if snap is not None else None
    request = _in_process_request()
    allow_model_switch_for_request(request.scope)
    answered = False
    try:
        if take_down:
            # Again after the KV save: another chat may have started meanwhile.
            _require_only_this_turn()
            try:
                await asyncio.to_thread(gpu_arbiter.evict_resident, "chat")
            except Exception as exc:  # noqa: BLE001 - another account is generating
                raise RunnerError(f"the chat model could not make room: {exc}") from None
        result = await run(request)
        answered = True
        return result
    finally:
        end_in_process_request(request.scope, answered = answered)
        together = ctx.in_turn and coordinator.batching() and not ctx.stopped()
        if stays and ctx.in_turn and (together or (snap is None and coordinator.set_aside())):
            # Also after the last one, when an earlier generation took the chat down: with this model
            # in its slot, the chat would find a model loaded and load nothing.
            coordinator.leave("chat", model)
        if together and snap is not None and not await chat.is_resident(snap):
            coordinator.keep_chat((snap, kv), f"chat: {snap.model or 'model'}")
        elif snap is not None:
            if await chat.is_resident(snap):
                await chat.discard_kv(kv)
            else:
                # The voice model now holds the chat slot (an audio.cpp model loads in the audio
                # worker): a reload-only request would find a model loaded and load nothing, so
                # unload it first. Only the voice model this request switched to is in that slot.
                try:
                    await asyncio.to_thread(gpu_arbiter.evict_resident, "chat")
                except Exception as exc:  # noqa: BLE001 - the reload below says what is wrong
                    logger.warning("creative generation: voice model not unloaded: %s", exc)
                last = None
                for attempt in range(2):
                    try:
                        await chat.reload(snap, kv if attempt == 0 else None)
                        last = None
                        break
                    except Exception as exc:  # noqa: BLE001
                        last = exc
                if last is not None:
                    logger.warning("creative generation: chat model not loaded back: %s", last)
                    ctx.notes.append(
                        f"the chat model could not be loaded back ({last}); load it again"
                    )


# Voices nobody recorded: they come with this model, which reads 31 languages, Italian included.
READY_VOICE_MODEL = "audio-cpp/audio.cpp-gguf/Supertonic-3-GGUF"
READY_VOICE = "ready:"


def is_ready_voice(voice: Any) -> bool:
    return isinstance(voice, str) and voice.startswith(READY_VOICE)


def _ready_voices() -> tuple[str, ...]:
    from core.inference.audio_cpp_models import FAMILIES
    return FAMILIES["supertonic"].voices


def _resolve_ready_voice(params: dict) -> dict:
    voice = params.get("voice")
    if not is_ready_voice(voice):
        return params
    name = voice.removeprefix(READY_VOICE).strip().upper()
    if name not in _ready_voices():
        names = ", ".join(f"'{READY_VOICE}{v}'" for v in _ready_voices())
        raise RunnerError(f"there is no ready voice {name!r}; the ready voices are {names}")
    if not audio_model_downloaded(READY_VOICE_MODEL):
        raise RunnerError(f"the ready voices are not on this machine: {_GET_READY_VOICES}")
    return {**params, "voice": name}


_GET_READY_VOICES = (
    "the user can download Supertonic 3, once, from the Audio page (Text to Speech, choose a model)"
)


def _saved_voices_hint(ctx: Context) -> str:
    """Which voices could be named: an agent cannot list them by itself."""
    from core.inference import audio_voices

    names = [f"'saved:{item['name']}'" for item in audio_voices.list_voices()[:20]]
    hint = f" Saved voices: {', '.join(names)}." if names else ""
    if audio_model_downloaded(READY_VOICE_MODEL):
        ready = ", ".join(f"'{READY_VOICE}{name}'" for name in _ready_voices())
        hint += f" Ready voices, nobody's recording (F female, M male): {ready}."
    else:
        hint += f" For a ready voice, without any recording, {_GET_READY_VOICES}."
    if ctx.in_turn:
        hint += (
            " Ask the user which one to use and pass it as 'voice'. Do not choose for them, "
            "and do not use another speech synthesizer instead."
        )
    return hint


def _require_only_this_turn() -> None:
    from core.inference.chat_media_swap import ERR_BUSY, ERR_LOAD_POLICY, _credential_can_swap
    from state import active_generations
    from utils.account_context import current_account

    if active_generations.count() > 1:
        raise RunnerError(ERR_BUSY.removeprefix("Error: "))
    if not _credential_can_swap(current_account()):
        raise RunnerError(ERR_LOAD_POLICY.removeprefix("Error: "))


async def local_voice(params: dict, model: str, ctx: Context) -> Output:
    from fastapi import HTTPException

    from routes.inference import openai_audio_speech

    params = await asyncio.to_thread(_resolve_ready_voice, params)
    body = _speech_body(await asyncio.to_thread(_resolve_saved_voice, params), model = model)

    async def speak(request):
        try:
            return await openai_audio_speech(body, request, ctx.subject)
        except HTTPException as exc:
            message = _http_text(exc)
            if not params.get("voice") and "cloned from a recording" in message:
                message += await asyncio.to_thread(_saved_voices_hint, ctx)
            raise RunnerError(message) from None

    response = await _in_chat_slot(ctx, speak, model, stays = True)
    return await asyncio.to_thread(_voice_output, ctx, response, params["text"])


# --- music -----------------------------------------------------------------------------------------


def _music_body(params: dict, model: Optional[str], cancel_id: str):
    from models.inference import AudioRunRequest

    fields: dict[str, Any] = {
        "workflow": "music",
        "mode": "song",
        "text": params["prompt"],
        "instrumental": bool(params.get("instrumental")),
        "cancel_id": cancel_id,
    }
    if model:
        fields["model"] = model
    if params.get("lyrics"):
        fields["lyrics"] = params["lyrics"]
    if params.get("duration_seconds"):
        fields["duration_s"] = params["duration_seconds"]
    if params.get("seed") is not None:
        fields["seed"] = params["seed"]
    try:
        return AudioRunRequest(**fields)
    except (TypeError, ValueError) as exc:
        raise RunnerError(f"invalid music parameters: {exc}") from None


def _music_output(ctx: Context, response) -> Output:
    """The first clip of a music run: from Audio history, or inline when it could not be kept."""
    from core.inference import audio_gallery

    seed = None
    if response.clips:
        clip = response.clips[0]
        source = audio_gallery.audio_path(clip.id)
        if source is None:
            raise RunnerError("the generated music is missing from the audio history")
        data = source.read_bytes()
        seed = clip.seed
    elif response.audio is not None:
        data = base64.b64decode(response.audio.data)
        seed = response.audio.seed
    else:
        raise RunnerError("the music model returned no audio")
    seconds = _wav_seconds(data)
    if seconds is None:
        raise RunnerError("the music model did not return a WAV file")
    ctx.notes.extend(response.warnings)
    return Output(
        path = _write(ctx, data, "wav"),
        ext = "wav",
        meta = {"seconds": seconds, **({"seed": seed} if seed is not None else {})},
        units = {"seconds": seconds},
    )


def audio_model_downloaded(model: str) -> bool:
    """Whether an audio.cpp model is on this machine. Read from the Hugging Face cache: the local
    model index does not key the folders of the audio.cpp repository."""
    from core.inference import audio_cpp_files
    from core.inference.audio_cpp_models import resolve

    try:
        found = resolve(model, network = False)
    except Exception:  # noqa: BLE001 - not resolvable from the cache: not downloaded
        return False
    return found is not None and audio_cpp_files.is_downloaded(found)


def _music_model_missing(model: str) -> bool:
    """A downloadable audio.cpp model that is not on this machine."""
    return model.startswith("audio-cpp/") and not audio_model_downloaded(model)


async def _load_music_model(model: str, request, ctx: Context) -> None:
    """Load an audio.cpp music model: on the GPU, else on the processor when it does not fit."""
    from fastapi import HTTPException

    from core.inference.audio_cpp_models import resolve
    from models.inference import LoadRequest
    from routes.inference import load_model_gated

    found = await asyncio.to_thread(resolve, model, network = False)
    variant = found.variant.key if found is not None else None

    async def load(device: Optional[str]) -> None:
        await load_model_gated(
            LoadRequest(model_path = model, gguf_variant = variant, audio_device = device),
            request,
            ctx.subject,
        )

    try:
        try:
            await load(None)
        except HTTPException as exc:
            if not (isinstance(exc.detail, dict) and exc.detail.get("code") == "out_of_memory"):
                raise
            await load("cpu")
            ctx.notes.append(
                "the music model does not fit in the free GPU memory: it ran on the processor, "
                "which takes longer"
            )
    except HTTPException as exc:
        raise RunnerError(f"the music model did not load: {_http_text(exc)}") from None


async def _unload_music_model(model: str, ctx: Context) -> None:
    from models.inference import UnloadRequest
    from routes.inference import _unload_model_impl
    try:
        if ctx.in_turn:
            # The user's own unload is refused while a chat generates, and this turn is one: the music
            # model stayed in the chat's place and the chat could not come back.
            from core.inference import gpu_arbiter
            await asyncio.to_thread(gpu_arbiter.evict_resident, "chat")
            return
        await _unload_model_impl(UnloadRequest(model_path = model), ctx.subject)
    except Exception as exc:  # noqa: BLE001 - the chat model's reload evicts it anyway
        logger.warning("creative generation: music model unload failed: %s", exc)


async def local_music(params: dict, model: str, ctx: Context) -> Output:
    from fastapi import HTTPException

    from routes.inference import _cancel_by_cancel_id_or_stash, _dispatch_audio_run

    cancel_id = uuid.uuid4().hex
    # An audio.cpp model is loaded here and the run uses the loaded one.
    ours = model.startswith("audio-cpp/")
    body = _music_body(params, None if ours else model, cancel_id)
    # Said before anything is unloaded: an absent model would only surface as a confusing refusal
    # from whatever model is loaded.
    if await asyncio.to_thread(_music_model_missing, model):
        raise RunnerError(
            f"the music model is not downloaded: download {model} from the model picker "
            "(audio.cpp, ACE-Step 1.5), then ask again"
        )

    async def compose(request):
        if not ours:
            return await run(request)
        await _load_music_model(model, request, ctx)
        try:
            if ctx.stopped():
                raise RunnerError("stopped")
            return await run(request)
        finally:
            await _unload_music_model(model, ctx)

    async def run(request):
        task = asyncio.ensure_future(_dispatch_audio_run(body, request, ctx.subject))
        stopped = False
        while not task.done():
            await asyncio.wait({task}, timeout = 0.5)
            if ctx.stopped() and not stopped and not task.done():
                stopped = True
                _cancel_by_cancel_id_or_stash(("audio", cancel_id))
        try:
            return task.result()
        except HTTPException as exc:
            raise RunnerError("stopped" if stopped else _http_text(exc)) from None

    response = await _in_chat_slot(ctx, compose)
    return await asyncio.to_thread(_music_output, ctx, response)


async def remote_voice(params: dict, provider_id: str, model: str, ctx: Context) -> Output:
    from fastapi import HTTPException

    from core.inference.chat_media_swap import _in_process_request
    from routes.inference import openai_audio_speech

    body = _speech_body(params, model = model, provider_id = provider_id)
    try:
        response = await openai_audio_speech(body, _in_process_request(), ctx.subject)
    except HTTPException as exc:
        if _network_failure(exc):
            raise Unreachable(_http_text(exc)) from None
        raise RunnerError(_http_text(exc)) from None
    except Exception as exc:  # noqa: BLE001
        if _network_failure(exc):
            raise Unreachable(str(exc)) from None
        raise
    return await asyncio.to_thread(_voice_output, ctx, response, params["text"])


LocalRunner = Callable[[dict, str, Context], Awaitable[Output]]
RemoteRunner = Callable[[dict, str, str, Context], Awaitable[Output]]

LOCAL: dict[str, LocalRunner] = {
    "image": local_image,
    "video": local_video,
    "voice": local_voice,
    "music": local_music,
}
REMOTE: dict[str, RemoteRunner] = {"image": remote_image, "voice": remote_voice}
