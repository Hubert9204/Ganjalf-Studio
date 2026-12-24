# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# OpenAI-compatible model catalog (/models, /loaded-models), /completions and /embeddings.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.

# =====================================================================
# Every /v1/models entry, loaded and available alike, carries the owned_by marker.
# =====================================================================
_OWNED_BY = "unsloth-studio"


def _openai_model_objects() -> list[dict]:
    def objects_and_quant():
        llama = get_llama_cpp_backend()
        loaded = getattr(llama, "is_loaded", False)
        return _slot_model_objects(), getattr(llama, "hf_variant", None) if loaded else None

    models: list[dict] = []
    for slot in (None, *model_slots.visible()):
        entries, quant = model_slots.in_slot(slot, objects_and_quant)
        for entry in entries:
            if quant and any(m["id"] == entry["id"] and m.get("quant") != quant for m in models):
                entry = {**entry, "id": f"{entry['id']}:{quant}", "quant": quant}
            models.append(entry)
    return models


def _slot_model_objects() -> list[dict]:
    """Shared by LIST and RETRIEVE so both report the same ids and shape; one per loaded local backend still answering to its advertised id"""
    from core.inference.audio_cpp_models import AUDIO_CPP_SEP_AUDIO_TYPE
    from core.inference.audio_workflows import status_audio_workflows

    if (
        routed_slot.get() is None
        and account_access.managed_account()
        and account_access.resident_hidden("chat", _loaded_slot_ident())
    ):
        return []
    models: list[dict] = []
    _created = int(time.time())

    from core.inference.npu_backend import peek_npu_backend

    _npu = peek_npu_backend()
    _npu_resident = _npu.resident() if _npu is not None and routed_slot.get() is None else None
    if _npu_resident is not None:
        _npu_model = _npu_resident.model
        _npu_entry = {
            "id": _npu_model.model_path,
            "object": "model",
            "created": _created,
            "owned_by": _OWNED_BY,
            "device": "npu",
        }
        if _npu_model.display_name:
            # The name the app shows; requests may name the model by it too.
            _npu_entry["display_name"] = _npu_model.display_name
        if _npu_resident.context_length:
            _npu_entry["context_length"] = _npu_resident.context_length
        if _npu_model.max_context_length:
            _npu_entry["max_context_length"] = _npu_model.max_context_length
        models.append(_npu_entry)

    # Check GGUF backend
    llama_backend = get_llama_cpp_backend()
    # Claiming a re-pulled tag would displace the scanned row holding its weights; the id published can differ from the recorded tag for an alias
    _resident_identifier = getattr(llama_backend, "model_identifier", None) or ""
    _stale_ollama_resident = (
        llama_backend.is_loaded
        and is_ollama_manifest_ref(_resident_identifier)
        and not _loaded_satisfies(_llama_public_model_id(llama_backend))
    )
    if llama_backend.is_loaded and not _stale_ollama_resident:
        # Advertise the recorded repo id, never the on-disk path, to avoid leaks and duplicates.
        entry = {
            # Recorded id after an auto-switch or Ollama load; else a clean id, as .gguf paths leak the host.
            "id": _llama_public_model_id(llama_backend),
            "object": "model",
            "created": _created,
            "owned_by": _OWNED_BY,
        }
        _quant = getattr(llama_backend, "hf_variant", None)
        if _quant and _quant_reference_resolves(entry["id"], _quant):
            entry["quant"] = _quant
        _ctx = _positive_int_or_none(getattr(llama_backend, "context_length", None))
        if _ctx is not None:
            entry["context_length"] = _ctx
        _max_ctx = _positive_int_or_none(getattr(llama_backend, "max_context_length", None))
        if _max_ctx is not None:
            entry["max_context_length"] = _max_ctx
        # Not the running window (context_length): omitted when no fit vouched for one (#12571).
        _fit_ctx = _positive_int_or_none(getattr(llama_backend, "vram_fit_context_length", None))
        if _fit_ctx is not None:
            entry["vram_fit_context_length"] = _fit_ctx
        _native_ctx = _positive_int_or_none(getattr(llama_backend, "native_context_length", None))
        if _native_ctx is not None:
            entry["native_context_length"] = _native_ctx
        # Same gate as /v1/audio/speech: _audio_type also matches whisper and audio_vlm.
        if getattr(llama_backend, "_is_audio", False) and (
            getattr(llama_backend, "_audio_type", None) in _GGUF_TTS_AUDIO_TYPES
        ):
            entry["task"] = _TTS_MODEL_TASK
            entry["audio_workflows"] = status_audio_workflows(True, llama_backend._audio_type)
        models.append(entry)

    # Must not construct an unused orchestrator: its cold init runs device detection.
    backend = _peek_inference_backend()
    if backend is not None and backend.active_model_name:
        model_info = backend.models.get(backend.active_model_name, {})
        entry = {
            # The alias, or an LM Studio model switched to by repo id loses its publisher.
            "id": _orchestrator_public_model_id(backend),
            "object": "model",
            "created": _created,
            "owned_by": _OWNED_BY,
        }
        _ctx = _positive_int_or_none(model_info.get("context_length"))
        if _ctx is None:
            for _candidate in (
                getattr(backend, "context_length", None),
                getattr(backend, "max_seq_length", None),
            ):
                _ctx = _positive_int_or_none(_candidate)
                if _ctx is not None:
                    break
        if _ctx is not None:
            entry["context_length"] = _ctx
        audio_type = model_info.get("audio_type")
        is_sep = audio_type == AUDIO_CPP_SEP_AUDIO_TYPE
        if (
            not model_info.get("is_mlx")
            and model_info.get("is_audio")
            and (audio_type in _TRANSFORMERS_TTS_AUDIO_TYPES or is_sep)
        ):
            # A resident separation model is not a chat model either.
            entry["task"] = _SEP_MODEL_TASK if is_sep else _TTS_MODEL_TASK
            entry["audio_workflows"] = model_info.get("audio_workflows") or (
                status_audio_workflows(True, audio_type)
            )

        for _field in ("native_context_length", "max_context_length", "context_length_fitted"):
            _value = _positive_int_or_none(model_info.get(_field))
            if _value is not None:
                entry[_field] = _value
        _serving = _unsloth_serving_fields(model_info)
        if _serving["context_length_enforced"] is not None:
            entry["context_length_enforced"] = bool(_serving["context_length_enforced"])
        if _serving["context_unbounded_when_batched"]:
            entry["context_unbounded_when_batched"] = True
        if _serving["parallel_slots"] is not None:
            entry["parallel_slots"] = _serving["parallel_slots"]
        models.append(entry)

    return models


# Short cache so repeated /v1/models calls do not rescan the HF cache and models dirs.
_CATALOG_CACHE: dict = {"at": 0.0, "models": []}
# Ids the last catalog scan listed, rebuilt only when that scan is replaced.
_ADVERTISED_CACHE: dict = {"at": None, "paths": {}}


def _quant_reference_resolves(model_id: Optional[str], quant: str) -> bool:
    """A standalone .gguf has no resolver quants, so an advertised pin dies when another model loads."""
    from core.inference.local_model_resolver import (
        index_is_built,
        recently_downloaded,
        resolve_local_gguf,
        warm_index_soon,
    )

    if not model_id:
        return False
    # A cold index proves nothing; warm so the next response carries the quant.
    warm_index_soon()
    return resolve_local_gguf(f"{model_id}:{quant}", allow_scan = False) is not None


def _advertised_local_path(model: str) -> Optional[str]:
    """Cache-only, never scans: a local model the catalog lists but the resolver index lacks is evidence the name means something other than the resident one"""
    if _account_advertised_cache()["at"] != _account_catalog_cache()["at"]:
        paths = {}
        for info in _account_catalog_cache()["models"] or ():
            cid = getattr(info, "model_id", None) or public_model_id(getattr(info, "id", None))
            path = getattr(info, "path", None)
            if cid and path:
                paths.setdefault(cid.strip().lower(), path)
        _account_advertised_cache().update(at = _account_catalog_cache()["at"], paths = paths)
    return _account_advertised_cache()["paths"].get(model.strip().lower())


_CATALOG_TTL_S = 30.0
# Per-loop lock: a module-level asyncio.Lock binds to the first loop and can hang others.
_catalog_locks: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_catalog_locks_guard = threading.Lock()


_managed_catalogs: dict[str, dict] = {}
_managed_catalogs_lock = threading.Lock()


def _account_catalog_cache():
    if not account_access.managed_account():
        return _CATALOG_CACHE
    with _managed_catalogs_lock:
        return _managed_catalogs.setdefault(current_account_id(), {"at": 0.0, "models": []})


def _account_advertised_cache():
    if not account_access.managed_account():
        return _ADVERTISED_CACHE
    return _account_catalog_cache().setdefault("advertised", {"at": None, "paths": {}})


def _catalog_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    with _catalog_locks_guard:
        lock = _catalog_locks.get(loop)
        if lock is None:
            lock = _catalog_locks[loop] = asyncio.Lock()
        return lock


def _classified_catalog(models: list) -> list:
    from hub.services.models.catalog_classification import _local_model_classification

    classified = []
    for model in models:
        if getattr(model, "task", None) is None and hasattr(model, "model_copy"):
            try:
                task, audio_type = _local_model_classification(model)
                model = model.model_copy(update = {"task": task, "audio_type": audio_type})
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "model task classification failed for %s: %s", getattr(model, "id", "?"), exc
                )
        classified.append(model)
    return classified


_MEDIA_MODEL_TASKS = ("text-to-image", "text-to-video")
_STT_MODEL_TASK = "automatic-speech-recognition"
_TTS_MODEL_TASK = "text-to-speech"
_SEP_MODEL_TASK = "audio-to-audio"


def _media_owner(task: str) -> str:
    from core.inference.gpu_arbiter import DIFFUSION, VIDEO
    return DIFFUSION if task == "text-to-image" else VIDEO


def _resident_media_status(task: str) -> Optional[dict]:
    if account_access.resident_hidden(_media_owner(task)):
        return None
    from core.inference.media_keepwarm import engine_if_imported

    try:
        engine = engine_if_imported(_media_owner(task))
        status = engine.status() if engine is not None else None
    except Exception as exc:  # noqa: BLE001
        logger.debug("%s status unavailable for /v1/models: %s", task, exc)
        return None
    if status and account_access.resident_hidden(_media_owner(task), status.get("repo_id")):
        return None
    return status if status and status.get("loaded") else None


_MEDIA_PICK_CACHE: dict = {"at": None, "picks": {}}
_MEDIA_PICK_CACHE_LOCK = threading.Lock()


def _validated_media_picks(catalog_at: float) -> dict:
    """Rebuilt only when the catalog scan changes; per-request resolving re-walked the media indexes."""
    if _MEDIA_PICK_CACHE["at"] == catalog_at:
        return _MEDIA_PICK_CACHE["picks"]
    with _MEDIA_PICK_CACHE_LOCK:
        if _MEDIA_PICK_CACHE["at"] == catalog_at:
            return _MEDIA_PICK_CACHE["picks"]
        from core.inference.media_locality import (
            _PLANNED_ORDINAL,
            catalog_gpu_ordinal,
            is_edit_only,
            missing_download_bytes,
        )
        from core.inference.media_model_index import (
            available_media_model_ids,
            resolve_local_media_model,
        )

        picks: dict = {}
        # One placement decision per refresh, never a live ranking per pick.
        planned = _PLANNED_ORDINAL.set(catalog_gpu_ordinal())
        try:
            for task in _MEDIA_MODEL_TASKS:
                rows = []
                for model_id in available_media_model_ids(task):
                    pick = resolve_local_media_model(model_id, task = task)
                    if pick is None:
                        continue
                    # The local catalog tags an instruction-editing checkpoint text-to-image, but it
                    # ships no txt2img workflow: the switch refuses it with a 400 and a resident one
                    # is refused by /v1/images/generations too.
                    if task == "text-to-image" and is_edit_only(pick):
                        continue
                    try:
                        local = missing_download_bytes(_media_owner(task), pick) == 0
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("media locality unavailable for %s: %s", model_id, exc)
                        local = False
                    rows.append((model_id, pick, local))
                picks[task] = rows
        finally:
            _PLANNED_ORDINAL.reset(planned)
        _MEDIA_PICK_CACHE.update(at = catalog_at, picks = picks)
        return picks


def _media_model_objects(catalog: list, created: int, catalog_at: float) -> list[dict]:
    """Built from the media index generation resolves against, so rejected entries are not advertised; residency via resident_is_pick, read per request"""
    from core.inference.media_model_index import (
        partition_matches,
        resident_is_gguf,
        satisfied_by,
    )
    from hub.utils.gguf import extract_quant_token

    display_by_id: dict[str, str] = {}
    for info in catalog:
        cid = getattr(info, "model_id", None) or public_model_id(getattr(info, "id", None))
        display = getattr(info, "display_name", None)
        if cid and display:
            display_by_id.setdefault(cid, display)

    picks_by_task = _validated_media_picks(catalog_at)
    objects: list[dict] = []
    for task in _MEDIA_MODEL_TASKS:
        status = _resident_media_status(task)
        for model_id, pick, local in picks_by_task.get(task, ()):
            if account_access.managed_account() and not account_access.model_visible(
                pick.model_path
            ):
                continue
            loaded = bool(status) and satisfied_by(status, model_id, pick)
            if not loaded and not local:
                continue
            obj = {
                "id": model_id,
                "object": "model",
                "created": created,
                "owned_by": _OWNED_BY,
                "task": task,
                "loaded": loaded,
            }
            quant = (status.get("gguf_variant") if loaded else None) or (
                extract_quant_token(pick.gguf_filename) if pick.gguf_filename else None
            )
            if quant:
                obj["quant"] = quant
            display = display_by_id.get(model_id)
            if display:
                obj["display_name"] = display
            objects.append(obj)
        resident_id = str((status or {}).get("repo_id") or "").strip()
        resident_workflows = (status or {}).get("workflows") or ()
        if (
            status
            and resident_id
            and not resident_is_gguf(status)
            and partition_matches(status)
            and (
                task != "text-to-image" or not resident_workflows or "txt2img" in resident_workflows
            )
            and public_model_id(resident_id) == resident_id
            and not any(obj["id"].lower() == resident_id.lower() for obj in objects)
        ):
            objects.append(
                {
                    "id": resident_id,
                    "object": "model",
                    "created": created,
                    "owned_by": _OWNED_BY,
                    "task": task,
                    "loaded": True,
                }
            )
    return objects


_CUSTOM_STT_CACHE: dict = {"at": None, "ids": ()}
_CUSTOM_STT_CACHE_LOCK = threading.Lock()


def _downloaded_custom_stt_ids(catalog_at: Optional[float]) -> tuple[str, ...]:
    if catalog_at is not None and _CUSTOM_STT_CACHE["at"] == catalog_at:
        return _CUSTOM_STT_CACHE["ids"]
    with _CUSTOM_STT_CACHE_LOCK:
        if catalog_at is not None and _CUSTOM_STT_CACHE["at"] == catalog_at:
            return _CUSTOM_STT_CACHE["ids"]
        from core.inference import stt_sidecar
        from hub.services.models.cache_inventory import _scan_cached_models

        try:
            ids = tuple(
                sorted(
                    row["repo_id"]
                    for row in _scan_cached_models()
                    if row.get("task") == _STT_MODEL_TASK
                    and not row.get("partial")
                    and isinstance(row.get("repo_id"), str)
                    and stt_sidecar.is_model_downloaded(row["repo_id"])
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("custom stt cache scan unavailable for /v1/models: %s", exc)
            ids = ()
        _CUSTOM_STT_CACHE.update(at = catalog_at, ids = ids)
        return ids


def _stt_model_objects(created: int, catalog_at: Optional[float] = None) -> list[dict]:
    """Only lists STT models this route can serve, gating each engine on its own runtime availability."""
    try:
        from core.inference import stt_audiocpp_sidecar, stt_mtmd_sidecar, stt_sidecar

        whisper_ready = stt_sidecar.is_available()
        mtmd_ready = stt_mtmd_sidecar.is_available()
        audiocpp_ready = stt_audiocpp_sidecar.is_available()
        loaded = set()
        if whisper_ready:
            whisper_loaded = stt_sidecar.get_stt_sidecar().loaded_model
            loaded.add(stt_sidecar.STT_MODELS.get(whisper_loaded, whisper_loaded))
        if mtmd_ready:
            loaded.add(stt_mtmd_sidecar.get_mtmd_stt_sidecar().loaded_model)
        if audiocpp_ready:
            # Status may name it by a legacy key; the listing names rows.
            loaded.add(
                stt_audiocpp_sidecar.acm_row_id(
                    stt_audiocpp_sidecar.get_audio_cpp_stt_sidecar().loaded_model
                )
                or None
            )
        loaded -= {None}

        ids: list[str] = []
        if whisper_ready:
            ids.extend(
                repo_id
                for model_id, repo_id in stt_sidecar.STT_MODELS.items()
                if stt_sidecar.is_model_downloaded(model_id)
            )
            ids.extend(
                model_id
                for model_id in _downloaded_custom_stt_ids(catalog_at)
                if model_id not in ids
            )
        if mtmd_ready:
            ids.extend(
                model_id
                for model_id in stt_mtmd_sidecar.MTMD_STT_MODELS
                if stt_mtmd_sidecar.is_model_downloaded(model_id)
            )
        audiocpp_ids: set[str] = set()
        if audiocpp_ready:
            audiocpp_ids = set(stt_audiocpp_sidecar.downloaded_model_ids())
            ids.extend(model_id for model_id in sorted(audiocpp_ids) if model_id not in ids)
        # A custom Whisper repo the route can still reload by name while it is resident.
        ids.extend(sorted(model_id for model_id in loaded if model_id not in ids))
    except Exception as exc:  # noqa: BLE001
        logger.debug("stt models unavailable for /v1/models: %s", exc)
        return []
    objects = []
    for model_id in ids:
        obj = {
            "id": model_id,
            "object": "model",
            "created": created,
            "owned_by": _OWNED_BY,
            "task": _STT_MODEL_TASK,
            "loaded": model_id in loaded,
            # Custom Whisper repos are not probed here, so only curated ones advertise translate.
            "audio_workflows": (
                ["transcribe", "translate"]
                if model_id in stt_sidecar.STT_MODELS.values()
                and stt_sidecar.can_translate(model_id)
                else ["transcribe"]
            ),
        }
        spec = stt_mtmd_sidecar.MTMD_STT_MODELS.get(model_id)
        if spec is not None:
            from hub.utils.gguf import extract_quant_token
            quant = extract_quant_token(spec.model_file)
            if quant:
                obj["quant"] = quant
        is_audio_cpp = model_id in audiocpp_ids
        if account_access.managed_account():
            if is_audio_cpp:
                from core.inference.audio_cpp_models import repo_of
                repo = repo_of(model_id) or model_id
            else:
                repo = spec.repo if spec is not None else model_id
            if not account_access.model_visible(repo):
                continue
            engine = (
                "audiocpp" if is_audio_cpp else ("mtmd" if spec is not None else "transformers")
            )
            if account_access.resident_hidden(f"stt:{engine}", model_id):
                obj["loaded"] = False
        objects.append(obj)
    return objects


async def _cached_local_catalog() -> list:
    """Runs the scan in a worker thread so the event loop is not blocked; a lock collapses bursts."""
    # Keyed on 'at' so an empty/errored scan is still cached.
    now = time.monotonic()
    if _account_catalog_cache()["at"] and (now - _account_catalog_cache()["at"]) <= _CATALOG_TTL_S:
        return _account_catalog_cache()["models"]
    async with _catalog_lock():
        now = time.monotonic()
        if (
            _account_catalog_cache()["at"]
            and (now - _account_catalog_cache()["at"]) <= _CATALOG_TTL_S
        ):
            return _account_catalog_cache()["models"]
        try:
            from routes.models import collect_local_models

            # By manifest reference: this catalog resolves rows rather than opening their ids.
            _account_catalog_cache()["models"] = await asyncio.to_thread(
                lambda: _classified_catalog(
                    collect_local_models(Path("./models").resolve(), materialize_ollama_links = False)
                )
            )
        except Exception as exc:
            logger.debug("model catalog scan failed: %s", exc)
            _account_catalog_cache()["models"] = []
        # Stamp after the scan, else a scan slower than the TTL leaves the cache already expired.
        _account_catalog_cache()["at"] = time.monotonic()
    return _account_catalog_cache()["models"]


# One tuple in one assignment so the lock-free fast path never reads a half-replaced stamp and rows; TTL bounds files changed outside Studio
_SERVABLE_SCAN_TTL_S = 5.0
_SERVABLE_SCAN_CACHE: dict = {"entry": None}  # (catalog_at, catalog, generation, at, rows)
_SERVABLE_SCAN_CACHE_LOCK = threading.Lock()


def _servability_generation() -> tuple[int, int, int]:
    """Three counters move independently, so one tuple keeps a stale row from outliving any of them; nothing is caught, since a missing counter pins the key"""
    from core.inference.local_model_resolver import index_generation
    from utils.hardware import hardware as hw

    from hub.utils.inventory_scan import hf_cache_scans_epoch

    return (
        index_generation(),
        int(hf_cache_scans_epoch()),
        int(hw.DETECTION_GENERATION),
    )


def _servable_catalog_scan(catalog, catalog_at: Optional[float]):
    """Rebuilt only on a catalog rescan, since local_servable_model stats many files per entry."""
    from core.inference.local_model_resolver import (
        index_generation,
        local_load_dir,
        local_servable_model,
    )
    from hub.services.models.catalog_classification import _UNSUPPORTED_DIFFUSION_TASK

    # Check catalog identity, not just its stamp (only the cached scan advances it), plus resolver index, HF cache epoch and device generation (MLX self-repair)
    def _fresh():
        """Generation is read before and after the entry, since invalidate_index does not take this lock."""
        before = _servability_generation()
        entry = _SERVABLE_SCAN_CACHE["entry"]  # one read, so the tuple cannot tear
        if entry is None or catalog_at is None:
            return None
        at, cached_catalog, cached_generation, scanned_at, rows = entry
        if cached_generation != before or _servability_generation() != before:
            return None
        # Own TTL too: hand-removed files move no counter, and root mtime misses nested edits.
        if time.monotonic() - scanned_at > _SERVABLE_SCAN_TTL_S:
            return None
        return rows if at == catalog_at and cached_catalog is catalog else None

    hit = _fresh()
    if hit is not None:
        return hit
    with _SERVABLE_SCAN_CACHE_LOCK:
        hit = _fresh()
        if hit is not None:
            return hit
        from utils.hardware import hardware as hw

        # Non-GGUF servability needs the device; undetected hardware would list GGUF only.
        hw.ensure_hardware_detected()
        # Captured before the scan so an invalidation during it leaves the entry stale.
        generation = _servability_generation()
        scanned = []
        for info in catalog:
            if getattr(info, "task", None) in (
                *_MEDIA_MODEL_TASKS,
                _STT_MODEL_TASK,
                _TTS_MODEL_TASK,
                # A separation GGUF: listed by _audio_cpp_speech_model_objects with its workflows.
                _SEP_MODEL_TASK,
                _UNSUPPORTED_DIFFUSION_TASK,
            ):
                continue
            servable = local_servable_model(info)
            if servable is None:
                continue
            is_gguf, quants = servable
            # Source path, not the resolved snapshot dir: HF snapshot pointers can move, and a cached snapshot would report a loaded model as unloaded
            row_id = getattr(info, "id", None)
            scanned.append(
                (
                    info,
                    is_gguf,
                    quants,
                    row_id if is_ollama_manifest_ref(row_id or "") else getattr(info, "path", None),
                )
            )
        if catalog_at is not None:
            # Read the generation before the scan, or a mid-scan invalidation gets cached as already seen.
            _SERVABLE_SCAN_CACHE["entry"] = (
                catalog_at,
                catalog,
                generation,
                time.monotonic(),
                scanned,
            )
        return scanned


def _servable_catalog_rows(
    catalog, catalog_at: Optional[float] = None
) -> list[tuple[object, bool, tuple[str, ...], bool]]:
    """Only the scan is cached; residency and the HF snapshot are read per request. Always call via asyncio.to_thread: it stats files and reads the singleton"""
    from core.inference.local_model_resolver import local_load_dir
    return [
        (
            info,
            is_gguf,
            quants,
            _resolves_to_resident(
                path if is_gguf else local_load_dir(path),
                llama_only = is_gguf,
                exact_only = not is_gguf,
            ),
        )
        for info, is_gguf, quants, path in _servable_catalog_scan(catalog, catalog_at)
    ]


def _with_openai_residency(entry: dict) -> dict:
    # Open WebUI's llama.cpp provider reads status.value and calls a row without one loaded (#10610).
    loaded = bool(entry.get("loaded"))
    return {**entry, "loaded": loaded, "status": {"value": "loaded" if loaded else "unloaded"}}


def _audio_cpp_speech_model_objects(created: int) -> list[dict]:
    """Finds audio.cpp GGUFs by header; the cache scan cannot key umbrella folders."""
    try:
        from core.inference import audio_cpp_server
        from core.inference.audio_cpp_models import downloaded_models

        binary = audio_cpp_server.find_audio_cpp_server_binary()
        if binary is None:
            return []
        objects = []
        for model in downloaded_models():
            if model.audio_type is None or model.task not in ("tts", "music", "sep"):
                continue
            if account_access.managed_account() and not account_access.model_visible(
                model.repo_id or model.id
            ):
                continue
            # An eSpeak model on a build without eSpeak would only 501.
            if audio_cpp_server.model_runtime_problem(model, binary) is not None:
                continue
            objects.append(
                {
                    "id": model.id,
                    "object": "model",
                    "created": created,
                    "owned_by": _OWNED_BY,
                    # Music stays text-to-speech, since /v1/audio/speech serves it.
                    "task": _SEP_MODEL_TASK if model.task == "sep" else _TTS_MODEL_TASK,
                    "display_name": model.display_name,
                    "loaded": False,
                    "audio_workflows": list(model.workflows),
                }
            )
        return objects
    except Exception as exc:  # noqa: BLE001 - a listing never fails for one engine
        logger.debug("audio.cpp models unavailable for /v1/models: %s", exc)
        return []


async def _openai_catalog_objects(quant_pins: bool = False) -> list[dict]:
    """Every model the server knows about for ``GET /v1/models``: the loaded
    model(s) plus locally available (downloaded/cached) models discovered by
    scanning. Loaded entries keep their context fields and are marked
    ``loaded: true``. All ids are clean public ids (never absolute paths). ``quant_pins``
    adds a ``<id>:<quant>`` row per on-disk quant of a multi-quant GGUF repo."""
    _created = int(time.time())
    # Loaded models first (clean ids + context fields), marked loaded.
    by_id: dict[str, dict] = {}
    # Off-loop: the per-entry quant probe reads the resolver index synchronously.
    for entry in await asyncio.to_thread(_openai_model_objects):
        by_id[entry["id"]] = {**entry, "loaded": True}
    orchestrator = _peek_inference_backend()
    resident_id = _orchestrator_public_model_id(orchestrator) if orchestrator else None

    # Downloaded but unloaded: GGUF via llama.cpp, other weights via the orchestrator.
    catalog = await _cached_local_catalog()
    catalog_at = _account_catalog_cache()["at"]
    rows = await asyncio.to_thread(_servable_catalog_rows, catalog, catalog_at)
    if account_access.managed_account():
        catalog = await asyncio.to_thread(account_access.filter_model_rows, catalog)
        visible = {id(info) for info in catalog}
        rows = [row for row in rows if id(row[0]) in visible]
    pins: dict[str, tuple[str, ...]] = {}
    for info, is_gguf, quants, loaded in rows:
        if account_access.resident_hidden("chat"):
            loaded = False
        cid = getattr(info, "model_id", None) or public_model_id(getattr(info, "id", None))
        if not cid:
            continue
        if is_gguf and len(quants) > 1:
            pins.setdefault(cid, quants)
        if cid in by_id:
            continue
        if loaded and not is_gguf:
            if resident_id in by_id:
                continue
        obj = {
            "id": cid,
            "object": "model",
            "created": _created,
            "owned_by": _OWNED_BY,
            "loaded": loaded,
        }
        # Resident model must advertise the quant actually loaded, not the preferred one on disk.
        resident_quant = getattr(get_llama_cpp_backend(), "hf_variant", None)
        if is_gguf and loaded and resident_quant:
            obj["quant"] = resident_quant
        elif quants:
            obj["quant"] = quants[0]
        display = getattr(info, "display_name", None)
        if display:
            obj["display_name"] = display
        by_id[cid] = obj

    media = await asyncio.to_thread(
        lambda: (
            _media_model_objects(catalog, _created, _account_catalog_cache()["at"])
            + _stt_model_objects(_created, _account_catalog_cache()["at"])
            + _audio_cpp_speech_model_objects(_created)
        )
    )
    for obj in media:
        by_id.setdefault(obj["id"], obj)

    rows = list(by_id.values())
    if quant_pins and pins:
        # Off-loop: a loaded row on a cold index reads residency from every slot.
        rows = await asyncio.to_thread(_with_quant_pin_rows, rows, pins)
    return [_with_openai_residency(entry) for entry in rows]


def _with_quant_pin_rows(objects: list[dict], pins: dict[str, tuple[str, ...]]) -> list[dict]:
    """*objects* plus, after each multi-quant repo's bare row, one ``<id>:<quant>`` row per on-disk
    quant, as ``GET /v1/models/<id>:<quant>`` returns it: dropdown clients cannot type a pin (#9340)."""
    from core.inference.local_model_resolver import (
        index_is_built,
        local_gguf_pinned_variant,
        warm_index_soon,
    )

    # Never rebuild per listing (5 s TTL, multi-root scan); build only if it never was, or a
    # client that lists once at connect sees no pins.
    allow_scan = not index_is_built()
    warm_index_soon()
    listed = {obj["id"] for obj in objects}
    resident_quants = functools.lru_cache(maxsize = 1)(_resident_gguf_quants)
    out: list[dict] = []
    for obj in objects:
        out.append(obj)
        if obj.get("task"):
            continue
        out.extend(
            _quant_pin_object(obj, quant, resident_quants)
            for quant in pins.get(obj["id"], ())
            if f"{obj['id']}:{quant}" not in listed
            and local_gguf_pinned_variant(f"{obj['id']}:{quant}", allow_scan = allow_scan) == quant
        )
    return out


@studio_router.get("/loaded-models")
async def loaded_inference_models(current_subject: str = Depends(get_current_subject)):
    """Loaded llama.cpp/orchestrator models for agent startup, without a disk catalog scan.

    Keep the public ids and context fields shared with /v1/models. The full catalog
    also discovers unloaded and media models, which an attaching coding agent does
    not need and which can take longer than its HTTP deadline on slow scan folders.
    """
    models = await asyncio.to_thread(_openai_model_objects)
    return {"object": "list", "data": [{**entry, "loaded": True} for entry in models]}


async def _openai_catalog_with_aliases(quant_pins: bool = False) -> list[dict]:
    from utils.model_aliases import alias_model_objects

    if quant_pins:
        objects = await _openai_catalog_objects(quant_pins = True)
    else:
        objects = await _openai_catalog_objects()
    aliases = await asyncio.to_thread(
        lambda: [
            _alias_row_for_its_launch(row)
            for row in alias_model_objects(objects, _pinned_quant_row)
        ]
    )
    # The rewrite gives an alias precedence, so a same-named model row would never be served.
    shadowed = {row["id"].lower() for row in aliases}
    return [o for o in objects if str(o.get("id", "")).lower() not in shadowed] + aliases


# Some OpenAI-compatible clients (notably DEVONthink) probe ``/v1/models/``
# literally and do not follow FastAPI's automatic slash redirect. Register the
# slash form directly so model discovery reaches authentication and returns the
# catalog in one response. Keep it out of the schema because it is only a wire
# compatibility alias for the canonical OpenAI path.
@router.get("/models/", include_in_schema = False)
@router.get("/models")
@in_scan_memo
async def openai_list_models(
    output_modalities: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
    request: Request = None,
):
    """
    OpenAI-compatible model listing endpoint (``GET /v1/models``).

    Lists every model available on this server -- the loaded model(s) plus
    locally available (downloaded/cached) models -- not only what is resident in
    memory. Each entry carries a clean public id and a ``loaded`` flag.
    """
    wanted = {m.strip() for m in (output_modalities or "").split(",")}
    if not wanted & {"all", "decisions"}:
        data = await _openai_catalog_with_aliases(quant_pins = True)
    else:
        from routes.systemone import decision_model_objects
        data = (
            [] if wanted == {"decisions"} else await _openai_catalog_with_aliases(quant_pins = True)
        )
        data += await asyncio.to_thread(decision_model_objects)
    return _with_anthropic_model_list({"object": "list", "data": data}, request)


def _wants_anthropic_shape(request) -> bool:
    """Anthropic SDKs always send anthropic-version; OpenAI clients never do."""
    headers = getattr(request, "headers", None)
    return bool(headers is not None and headers.get("anthropic-version"))


def _anthropic_model_fields(entry: dict) -> dict:
    """The fields an Anthropic Models API object adds: type, display_name, created_at (RFC 3339)."""
    from datetime import datetime, timezone

    created = entry.get("created")
    stamp = (
        datetime.fromtimestamp(created, tz = timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if isinstance(created, (int, float)) and not isinstance(created, bool)
        else "1970-01-01T00:00:00Z"
    )
    return {
        **entry,
        "type": "model",
        "display_name": entry.get("display_name") or entry.get("id"),
        "created_at": stamp,
    }


def _with_anthropic_model_list(body: dict, request) -> dict:
    """OpenAI's list, plus Anthropic's fields when an Anthropic client asks (both sets in one body)."""
    if not _wants_anthropic_shape(request):
        return body
    data = [_anthropic_model_fields(entry) for entry in body["data"]]
    return {
        **body,
        "data": data,
        "has_more": False,
        "first_id": data[0]["id"] if data else None,
        "last_id": data[-1]["id"] if data else None,
    }


def _resident_gguf_quants() -> dict[str, str]:
    """Lowercased public id -> loaded quant, per slot: outside a slot get_llama_cpp_backend() is the primary."""
    resident: dict[str, str] = {}

    def _probe():
        backend = get_llama_cpp_backend()
        quant = getattr(backend, "hf_variant", None)
        public = _llama_public_model_id(backend) if backend.is_loaded else None
        return (public, quant) if public and quant else None

    for slot in (None, *model_slots.visible()):
        found = model_slots.in_slot(slot, _probe)
        if found:
            resident.setdefault(found[0].lower(), found[1])
    return resident


def _pinned_quant_object(model_id: str, objects: list[dict]) -> Optional[dict]:
    """``<listed id>:<on-disk quant>``, the same pin chat completions accept (#9340), else None."""
    from core.inference.local_model_resolver import local_gguf_pinned_variant

    base, sep, _ = model_id.rpartition(":")
    if not sep or not base:
        return None
    listed = next(
        (m for m in objects if isinstance(m.get("id"), str) and m["id"].lower() == base.lower()),
        None,
    )
    if listed is None:
        return None
    variant = local_gguf_pinned_variant(f"{listed['id']}:{model_id[len(base) + 1:]}")
    if not variant:
        return None
    return _quant_pin_object(listed, variant, _resident_gguf_quants)


def _pinned_quant_row(model_id: str, objects: list[dict]) -> Optional[dict]:
    pinned = _pinned_quant_object(model_id, objects)
    return None if pinned is None else _with_openai_residency(pinned)


def _quant_pin_object(listed: dict, variant: str, resident_quants) -> dict:
    """*listed* pinned to its on-disk *variant*: the loaded row when that quant is resident."""
    pinned_id = f"{listed['id']}:{variant}"
    if listed.get("loaded"):
        # A cold index leaves "quant" off the loaded row until it can prove the pin.
        resident = listed.get("quant") or resident_quants().get(listed["id"].lower())
        if str(resident or "").lower() == variant.lower():
            return {**listed, "id": pinned_id, "quant": variant}
    # The listed row's context fields describe the resident quant, not this one.
    shared = {
        k: listed[k]
        for k in ("object", "created", "owned_by", "display_name", "task")
        if k in listed
    }
    return {"id": pinned_id, **shared, "loaded": False, "quant": variant}


@router.get("/models/{model_id:path}")
async def openai_retrieve_model(
    model_id: str,
    current_subject: str = Depends(get_current_subject),
    request: Request = None,
):
    """
    OpenAI-compatible single-model retrieval endpoint (``GET /v1/models/{id}``).

    Returns the bare model object when ``model_id`` matches a known model
    (loaded or locally available), or 404 model_not_found otherwise. Defined
    after the LIST route so it does not shadow it; ``{model_id:path}`` keeps ids
    with slashes intact. An Anthropic client (anthropic-version header) also gets
    the Models API fields (type, display_name, created_at).
    """

    async def _find():
        from core.inference.model_ids import model_id_matches

        # Loaded models resolve without a catalog scan (the common case); only build
        # the full catalog -- which may hit the filesystem -- for unloaded ids. Match
        # case-insensitively, like the catalog loop below and the resolver's index.
        # Off-loop like the catalog helper, and for the same sync resolver-index work.
        from utils.model_aliases import resolve_model_alias

        _loaded = await asyncio.to_thread(_openai_model_objects)
        # An alias wins over a same-named loaded model, as the request rewrite does.
        aliased = await asyncio.to_thread(resolve_model_alias, model_id)
        for entry in [] if aliased else _loaded:
            eid = entry["id"]
            resident = _resident_npu_model() if entry.get("device") == "npu" else None
            if isinstance(eid, str) and (
                eid.lower() == model_id.lower()
                or (
                    resident is not None
                    and resident.model_path == eid
                    and resident.answers_to(model_id)
                )
            ):
                return _with_openai_residency({**entry, "loaded": True})

        objects = await _openai_catalog_with_aliases()
        for model in objects:
            # Case-insensitive to match the resolver, which lowercases its index.
            mid = model.get("id")
            if isinstance(mid, str) and mid.lower() == model_id.lower():
                return model
        # Map legacy raw ids to the SAME public id /v1/models uses, without echoing the path; an auto-switch load lists a repo id, so the raw path would 404
        llama_backend = get_llama_cpp_backend()
        backend = await asyncio.to_thread(get_inference_backend)
        raw_to_public: list[tuple[str, Optional[str]]] = []
        if llama_backend.is_loaded and llama_backend.model_identifier:
            raw_to_public.append(
                (llama_backend.model_identifier, _llama_public_model_id(llama_backend))
            )
        if backend.active_model_name:
            raw_to_public.append(
                (backend.active_model_name, _orchestrator_public_model_id(backend))
            )
        for raw, clean in raw_to_public:
            if model_id_matches(model_id, raw):
                for entry in _loaded:
                    if entry["id"] == clean:
                        return _with_openai_residency({**entry, "loaded": True})
        pinned = await asyncio.to_thread(_pinned_quant_object, model_id, objects)
        if pinned is not None:
            return _with_openai_residency(pinned)
        raise HTTPException(
            status_code = 404,
            detail = openai_error_body(
                f"The model '{model_id}' does not exist",
                status = 404,
                code = "model_not_found",
                param = "id",
            ),
        )

    # =====================================================================

    # OpenAI-Compatible Completions Proxy  (/completions → /v1/completions)
    # =====================================================================

    found = await _find()
    return (
        _anthropic_model_fields(found)
        if _wants_anthropic_shape(request) and isinstance(found, dict)
        else found
    )


def _flatten_monitor_prompt(value) -> str:
    """Flatten an OpenAI prompt/input field (str or list) into the single
    string the api_monitor prompt preview expects."""
    if isinstance(value, list):
        return "\n".join(str(part) for part in value)
    return str(value)


# Unparsable body defers to the post-switch re-read; a non-object JSON is rejected early.
_UNPARSEABLE_BODY = object()


def _completions_prompt_present(body: dict) -> bool:
    """Whether a completions body carries a usable ``prompt`` (non-empty)."""
    prompt = body.get("prompt")
    if isinstance(prompt, str):
        return prompt != ""
    if isinstance(prompt, (list, tuple)):
        return len(prompt) > 0
    return prompt is not None


def _raise_ignored_completions_params(body: dict, echo: bool = True) -> None:
    # llama-server ignores echo; an MLX model serves it, so its caller passes ``echo = False``.
    if echo and body.get("echo"):
        _raise_unsupported_openai_parameter("echo", "echo is not supported for completions.")
    if body.get("suffix"):
        _raise_unsupported_openai_parameter("suffix", "suffix is not supported for completions.")
    if body.get("best_of") not in (None, 1, _llama_value(body, "n_cmpl")):
        _raise_unsupported_openai_parameter("best_of", "best_of is not supported for completions.")


def _is_token_id(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _completion_prompts(prompt) -> Optional[list]:
    """The prompts in a /v1/completions ``prompt``, split as llama-server's
    ``tokenize_input_prompts`` splits it, or None for a shape it rejects. A list holding
    any token id is one prompt; any other list is one prompt per element."""
    if isinstance(prompt, (str, dict)) or (
        isinstance(prompt, list) and any(_is_token_id(p) for p in prompt)
    ):
        prompts = [prompt]
    elif isinstance(prompt, list):
        prompts = prompt
    else:
        return None
    for one in prompts:
        pieces = one.get("prompt_string") if isinstance(one, dict) else one
        if not isinstance(pieces, str) and not (
            isinstance(pieces, list) and all(isinstance(p, str) or _is_token_id(p) for p in pieces)
        ):
            return None
    return prompts


def _llama_field(body: dict, name: str, default):
    value = body.get(name)
    return default if value is None else value


def _llama_dry_off(body: dict) -> bool:
    return (
        _llama_field(body, "dry_multiplier", 0.0) == 0
        or _llama_field(body, "dry_penalty_last_n", 64) == 0
    )


def _llama_grammar_off(body: dict) -> bool:
    # llama-server converts json_schema only while the body has no "grammar" key at all.
    if "grammar" not in body:
        return body.get("json_schema") is None
    return not (isinstance(body["grammar"], str) and body["grammar"])


_LLAMA_DEFAULT_SAMPLERS = (
    ["penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature"],
    "edskypmxt",
)

# /v1/completions fields that change the text or the response shape and that MLX cannot
# reproduce, each with the test for the value that leaves it off: llama-server's own
# (tools/server/server-schema.cpp) plus OpenAI's. A field llama-server reads only while another
# is on is off with it.
_MLX_COMPLETION_FIELDS_OFF = {
    # best_of equal to the choice count asks for no hidden candidates; llama-server ignores it.
    "best_of": lambda v, b: v in (1, _llama_value(b, "n_cmpl")),
    "suffix": lambda v, b: v == "",
    # A lazy grammar waits for a trigger; this one constrains from the first token.
    "grammar_lazy": lambda v, b: v is False or _llama_grammar_off(b),
    # Ours are pre-sampler; llama-server's post_sampling_probs flips that and renames fields,
    # but only with n_probs, so refuse only together.
    "post_sampling_probs": lambda v, b: v is False or not _llama_value(b, "n_probs"),
    "timings_per_token": lambda v, b: v is False,
    "return_tokens": lambda v, b: v is False,
    "return_progress": lambda v, b: v is False,
    "verbose": lambda v, b: v is False,
    "response_fields": lambda v, b: v == [],
    "lora": lambda v, b: v == [],
    # A raw reply decodes without special tokens, so none can be kept.
    "preserved_tokens": lambda v, b: v == [],
    "n_indent": lambda v, b: v == 0,
    "t_max_predict_ms": lambda v, b: v <= 0,
    "ignore_eos": lambda v, b: v is False,
    "min_keep": lambda v, b: v == 0,
    "samplers": lambda v, b: v in _LLAMA_DEFAULT_SAMPLERS,
    "typical_p": lambda v, b: v >= 1,
    "top_n_sigma": lambda v, b: v <= 0,
    # llama-server's XTC keeps one qualifying candidate chosen by an unspecified sort order.
    "xtc_probability": lambda v, b: v <= 0 or _llama_field(b, "xtc_threshold", 0.1) > 0.5,
    "xtc_threshold": lambda v, b: v > 0.5 or _llama_field(b, "xtc_probability", 0.0) <= 0,
    "dynatemp_range": lambda v, b: v <= 0,
    "dynatemp_exponent": lambda v, b: _llama_field(b, "dynatemp_range", 0.0) <= 0,
    "mirostat": lambda v, b: v <= 0,
    "mirostat_tau": lambda v, b: _llama_field(b, "mirostat", 0) <= 0,
    "mirostat_eta": lambda v, b: _llama_field(b, "mirostat", 0) <= 0,
    "dry_multiplier": lambda v, b: _llama_dry_off(b),
    "dry_base": lambda v, b: _llama_dry_off(b),
    "dry_allowed_length": lambda v, b: _llama_dry_off(b),
    "dry_penalty_last_n": lambda v, b: _llama_dry_off(b),
    "dry_sequence_breakers": lambda v, b: _llama_dry_off(b),
    "adaptive_target": lambda v, b: v < 0,
    "adaptive_decay": lambda v, b: _llama_field(b, "adaptive_target", -1.0) < 0,
    "reasoning_budget_tokens": lambda v, b: v == -1,
}

# n_cmpl's upper bound is llama-server's slot count there; here it is chat's cap on n.
_LLAMA_HARD_LIMITS = {
    "n_predict": (-1, 2**31 - 1),
    "n_cmpl": (1, 128),
    "repeat_last_n": (0, 2**31 - 1),
}


# llama-server reads only the first non-null name of each group.
_LLAMA_ALIASES = (
    ("n_predict", "max_completion_tokens", "max_tokens"),
    ("n_cmpl", "n"),
    ("n_probs", "logprobs"),
)


def _llama_read_fields(body: dict) -> dict:
    """*body* without the aliases llama-server passes over."""
    fields = dict(body)
    for names in _LLAMA_ALIASES:
        for name in [n for n in names if body.get(n) is not None][1:]:
            del fields[name]
    return fields


def _llama_value(body: dict, name: str):
    """*name*, or the alias of it llama-server reads."""
    names = next((group for group in _LLAMA_ALIASES if group[0] == name), (name,))
    return next((body[n] for n in names if body.get(n) is not None), None)


# llama-server's defaults for the fields no pin or per-model recommendation sets, so an MLX
# model samples a request as the GGUF route's llama-server would.
_LLAMA_SAMPLING_DEFAULTS = {
    "temperature": 0.8,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.05,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
}


def _llama_logit_bias(raw) -> Optional[dict]:
    """llama-server's ``logit_bias`` (an object or ``[token, bias]`` pairs; ``false`` bans the
    token) as ``{token id: bias}``. Raises ValueError for a token given as text, which needs
    the tokenizer."""
    if isinstance(raw, dict):
        pairs = list(raw.items())
    elif isinstance(raw, list):
        pairs = [p for p in raw if isinstance(p, list) and len(p) == 2]
    else:
        return None
    bias = {}
    for token, value in pairs:
        if isinstance(token, str) and token.lstrip("-").isdigit() and isinstance(raw, dict):
            token = int(token)
        if not _is_token_id(token):
            raise ValueError("logit_bias tokens given as text are not supported for MLX models.")
        if value is False:
            bias[token] = float("-inf")
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            bias[token] = bias.get(token, 0.0) + float(value)
    return bias or None


def _mlx_completion_grammar(body: dict) -> Optional[str]:
    """The llguidance grammar constraining a /v1/completions body, read in llama-server's
    precedence, with ``response_format`` (which llama-server ignores here) honored last.
    Raises ResponseFormatError for one that does not compile."""
    from core.inference.grammar_constraint import (
        ResponseFormatError,
        constraint_spec_from_response_format,
        grammar_from_gbnf,
        grammar_from_json_schema,
    )

    if "grammar" in body:
        gbnf = body["grammar"]
        if gbnf is not None and not isinstance(gbnf, str):
            raise ResponseFormatError("'grammar' must be a GBNF string.")
        return grammar_from_gbnf(gbnf) if gbnf else None
    schema = body.get("json_schema")
    if schema is not None:
        if not isinstance(schema, dict):
            raise ResponseFormatError("'json_schema' must be a JSON Schema object.")
        # llama.cpp reads an empty schema as any object, llguidance as any value.
        return grammar_from_json_schema(schema or {"type": "object"})
    spec = constraint_spec_from_response_format(body.get("response_format"))
    return spec.grammar if spec is not None else None


def _mlx_completions_refusal(body: dict) -> Optional[str]:
    """Why an MLX model cannot serve this /v1/completions body as llama-server would, or None."""
    prompts = _completion_prompts(body.get("prompt"))
    if not prompts:
        return (
            "'prompt' must be a string, a list of strings and token ids, a "
            '{"prompt_string": ...} object, or an array of those.'
        )
    if any(isinstance(p, dict) and p.get("multimodal_data") for p in prompts):
        return "'multimodal_data' is not supported for MLX models; send images to /v1/chat/completions."
    fields = _llama_read_fields(body)
    for name, off in _MLX_COMPLETION_FIELDS_OFF.items():
        value = fields.get(name)
        try:
            neutral = value is None or bool(off(value, fields))
        except (TypeError, ValueError):
            neutral = False
        if not neutral:
            return f"'{name}' is not supported for MLX models."
    for name, (low, high) in _LLAMA_HARD_LIMITS.items():
        value = _llama_value(body, name)
        if value is not None and not (_is_token_id(value) and low <= value <= high):
            return (
                f"Field '{name}': Value must be between {low} <= value <= {high}, but got {value}"
            )
    if body.get("stream") is True and len(prompts) * (_llama_value(body, "n_cmpl") or 1) > 1:
        return "Streaming more than one completion is not supported for MLX models."
    n_probs = _llama_value(body, "n_probs")
    if n_probs not in (None, False) and not (_is_token_id(n_probs) and n_probs >= 0):
        return f"Field 'n_probs': Value must be a non-negative integer, but got {n_probs}"
    if n_probs:
        # Only the reported tokens: a prompt's own logprobs (echo) are not computed.
        if body.get("stream") is True:
            return "'logprobs' is not supported with stream for MLX models."
        if body.get("echo") is True:
            return "'logprobs' is not supported with echo for MLX models."
        if len(prompts) * (_llama_value(body, "n_cmpl") or 1) > 1:
            return "'logprobs' is supported for one completion per request on MLX models."
    try:
        _llama_logit_bias(body.get("logit_bias"))
        _mlx_completion_grammar(body)
    except ValueError as exc:
        return str(exc)
    return None


def _active_mlx_backend():
    """The orchestrator while it holds an MLX model, else None."""
    backend = _peek_inference_backend()
    name = getattr(backend, "active_model_name", None)
    models = getattr(backend, "models", None)
    if name and isinstance(models, dict) and models.get(name, {}).get("is_mlx"):
        return backend
    return None


def _active_managed_engine_backend():
    backend = _peek_inference_backend()
    name = getattr(backend, "active_model_name", None)
    models = getattr(backend, "models", None)
    engine = getattr(backend, "_managed_engine", None)
    if (
        engine is not None
        and name
        and isinstance(models, dict)
        and models.get(name, {}).get("engine") in ("vllm", "sglang")
        and engine.alive()
    ):
        return backend
    return None


def _mlx_completion_sampling(body: dict, model_id) -> dict:
    """``generate_completion`` knobs for a /v1/completions body, read as llama-server reads
    them: its field names and aliases, its clamps, and its defaults for anything unset."""
    from utils.inference.inference_config import resolve_effective_sampling, SAMPLING_FIELD_NAMES

    explicit = {f: body.get(_COMPLETIONS_SAMPLING_BODY_KEY.get(f, f)) for f in SAMPLING_FIELD_NAMES}
    sampling = {
        **_LLAMA_SAMPLING_DEFAULTS,
        **resolve_effective_sampling(model_id, explicit, fill_defaults = False),
    }
    seed = body.get("seed")
    top_p = min(max(float(sampling["top_p"]), 0.0), 1.0)
    return dict(
        temperature = max(0.0, float(sampling["temperature"])),
        top_p = top_p,
        # llama-server's top-p keeps its one minimum candidate at p = 0; MLX reads 0 as off.
        top_k = 1 if top_p == 0 else max(0, int(sampling["top_k"])),
        min_p = min(max(float(sampling["min_p"]), 0.0), 1.0),
        repetition_penalty = float(sampling["repetition_penalty"]),
        presence_penalty = float(sampling["presence_penalty"]),
        frequency_penalty = float(_llama_field(body, "frequency_penalty", 0.0)),
        # llama-server draws a random seed for LLAMA_DEFAULT_SEED (0xFFFFFFFF, e.g. -1).
        seed = None if seed is None or (int(seed) & 0xFFFFFFFF) == 0xFFFFFFFF else int(seed),
        logit_bias = _llama_logit_bias(body.get("logit_bias")),
        stop = _normalize_stop_sequences(body.get("stop")),
        penalty_window = _llama_field(body, "repeat_last_n", 64),
        grammar = _mlx_completion_grammar(body),
    )


def _mlx_completion_error(failure, message: str, body: dict) -> tuple:
    """A failed MLX completion's status and OpenAI error body, typed as chat types them."""
    if isinstance(failure, context_refusal.ContextBudgetExceeded):
        code, param = "context_length_exceeded", "prompt"
    else:
        code, param = "unsupported_parameter", _refused_parameter(failure)
    if param == "response_format":
        # Name the field the grammar came from, in _mlx_completion_grammar's precedence.
        if "grammar" in body:
            param = "grammar"
        elif body.get("json_schema") is not None:
            param = "json_schema"
    if param is None:
        return 500, {"error": {"message": message, "type": "server_error"}}
    return 400, openai_error_body(message, status = 400, code = code, param = param)


def _text_completion_chunk(completion_id, created, model_name, text, finish_reason) -> dict:
    return {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": finish_reason}],
    }


async def _mlx_completions(request, current_subject, backend, body: dict, refusal):
    """Serve /v1/completions from the resident MLX model: one prompt, untemplated."""
    if refusal:
        raise HTTPException(
            status_code = 400,
            detail = openai_error_body(refusal, status = 400, code = "unsupported_parameter"),
        )
    n_predict = _llama_value(body, "n_predict")
    budget = None if n_predict == -1 else n_predict
    n = _llama_value(body, "n_cmpl") or 1
    stream_options = body.get("stream_options")
    include_usage = isinstance(stream_options, dict) and stream_options.get("include_usage") is True
    try:
        model_name = _orchestrator_public_model_id(backend) or backend.active_model_name
        sampling = _mlx_completion_sampling(body, model_name)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code = 400,
            detail = openai_error_body(f"Invalid sampling parameter: {exc}", status = 400),
        )
    completion_id = f"cmpl-{uuid.uuid4().hex}"
    cancel_event = threading.Event()
    # Resolving waits behind a running generation, so the request is cancellable from here on.
    tracker = _TrackedCancel(cancel_event, completion_id, model = model_name, kind = "completions")
    tracker.__enter__()
    watcher = asyncio.create_task(_await_disconnect_then_cancel(request, cancel_event))
    try:
        # Every prompt first (an invalid one is a 400), tracked until a cancel ends the thread.
        resolved = await _run_blocking_generation(
            lambda: [
                backend.resolve_completion_prompt(prompt, cancel_event = cancel_event)
                for prompt in _completion_prompts(body["prompt"])
            ],
            cancel_event,
            name = "openai-completions-prompt",
        )
    except BaseException as exc:
        tracker.__exit__(None, None, None)
        if isinstance(exc, InterruptedError):
            raise HTTPException(status_code = 499, detail = "Request cancelled.")
        if not isinstance(exc, ValueError):
            raise
        raise HTTPException(
            status_code = 400,
            detail = openai_error_body(str(exc), status = 400, param = "prompt"),
        )
    finally:
        await _stop_local_disconnect_cancel_watcher(watcher)
    n_vocab = resolved[0].get("n_vocab")
    if n_vocab and sampling["top_k"] >= n_vocab:
        # llama-server keeps every candidate here; mlx_lm's apply_top_k raises instead.
        sampling["top_k"] = 0
    echo = body.get("echo") is True
    created = int(time.time())
    stats_holder: dict = {}
    monitor_id = api_monitor.start(
        endpoint = request.url.path,
        via_api_key = _request_used_api_key(request),
        method = request.method,
        model = model_name,
        prompt = resolved[0]["text"]
        if len(resolved) == 1
        else "\n\n".join(f"Prompt {i + 1}:\n{r['text']}" for i, r in enumerate(resolved)),
        context_length = _monitor_context_length(),
        subject = current_subject,
    )

    n_probs = _llama_value(body, "n_probs") or 0

    def generate(prompt_ids, choice = 0):
        return backend.generate_completion(
            prompt_ids,
            cancel_event = cancel_event,
            stats_holder = stats_holder,
            max_new_tokens = budget,
            **{**sampling, "seed": _choice_seed(sampling["seed"], choice)},
            **({"n_probs": n_probs} if n_probs else {}),
        )

    def choice_end(prompt_ids, stats):
        if budget == 0:
            reason = "length"
        elif cancel_event.is_set():
            reason = "stop"
        else:
            reason = _stats_finish_reason(stats, token_budget = budget)
        usage = (stats or {}).get("usage") or {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": 0,
            "total_tokens": len(prompt_ids),
        }
        return reason, usage

    if body.get("stream") is True:
        prompt_ids = resolved[0]["ids"]

        def sse(obj) -> str:
            return f"data: {json.dumps(obj)}\n\n"

        async def stream_chunks():
            gen = None
            next_task = None
            watcher = asyncio.create_task(_await_disconnect_then_cancel(request, cancel_event))
            try:
                from core.inference.llama_keepwarm import mark_current_response_failed

                if echo:
                    yield sse(
                        _text_completion_chunk(
                            completion_id, created, model_name, resolved[0]["text"], None
                        )
                    )
                _DONE = object()
                gen = generate(prompt_ids) if budget != 0 else iter(())
                gen_step = ThreadStepper(gen).next
                prev = ""
                while True:
                    if cancel_event.is_set():
                        break
                    next_task = asyncio.create_task(gen_step(_DONE))
                    while not (
                        await asyncio.wait(
                            {next_task}, timeout = _LOCAL_TOOL_STREAM_STALL_KEEPALIVE_S
                        )
                    )[0]:
                        yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                    cumulative, next_task = next_task.result(), None
                    if cumulative is _DONE:
                        break
                    if isinstance(cumulative, GenStreamError):
                        backend.reset_generation_state(cancel_event)
                        message = _friendly_gen_stream_error(cumulative)
                        api_monitor.fail(monitor_id, message)
                        yield _openai_stream_error_sse(
                            _mlx_completion_error(cumulative, message, body)[1]
                        )
                        return
                    delta, prev = cumulative[len(prev) :], cumulative
                    if delta:
                        api_monitor.append_reply(monitor_id, delta)
                        yield sse(
                            _text_completion_chunk(completion_id, created, model_name, delta, None)
                        )
                if cancel_event.is_set():
                    backend.reset_generation_state(cancel_event)
                    mark_current_response_failed()
                stats = stats_holder.pop("stats", None)
                reason, usage = choice_end(prompt_ids, stats)
                api_monitor.set_perf(monitor_id, stop_reason = reason)
                _monitor_usage(monitor_id, usage, timings = (stats or {}).get("timings"))
                yield sse(_text_completion_chunk(completion_id, created, model_name, "", reason))
                if include_usage:
                    yield sse(
                        {
                            **_text_completion_chunk(completion_id, created, model_name, "", None),
                            "choices": [],
                            "usage": usage,
                        }
                    )
                api_monitor.finish(
                    monitor_id, "cancelled" if cancel_event.is_set() else "completed"
                )
                yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                cancel_event.set()
                backend.reset_generation_state(cancel_event)
                api_monitor.finish(monitor_id, "cancelled")
                raise
            except Exception as exc:
                backend.reset_generation_state(cancel_event)
                logger.error("MLX completions stream error: %s", exc, exc_info = True)
                message = _friendly_error(exc)
                api_monitor.fail(monitor_id, message)
                yield _openai_stream_error_sse(_mlx_completion_error(exc, message, body)[1])
            finally:
                await _stop_local_disconnect_cancel_watcher(watcher)
                await _drain_pending_worker(next_task, cancel_event)
                if gen is not None and hasattr(gen, "close"):
                    try:
                        await asyncio.to_thread(gen.close)
                    except (RuntimeError, ValueError):
                        pass
                tracker.__exit__(None, None, None)

        async def unstarted_cleanup():
            api_monitor.finish(monitor_id, "cancelled")
            tracker.__exit__(None, None, None)

        return _sse_streaming_response(stream_chunks(), unstarted_cleanup = unstarted_cleanup)

    # llama-server's order: each prompt's n choices in turn, choice j seeded as chat seeds it.
    rows = [
        {"prompt_ids": resolved[i // n]["ids"], "seed": _choice_seed(sampling["seed"], i % n)}
        for i in range(len(resolved) * n)
    ]

    def drain_rows(chunk):
        texts, batch_stats = [""] * len(chunk), {}
        if len(rows) == 1:
            events = (
                text if isinstance(text, GenStreamError) else (0, text)
                for text in generate(chunk[0]["prompt_ids"])
            )
        else:
            events = backend.generate_completion_batch(
                chunk,
                cancel_event = cancel_event,
                stats_holder = batch_stats,
                max_new_tokens = budget,
                **{k: v for k, v in sampling.items() if k != "seed"},
            )
        for event in events:
            if isinstance(event, GenStreamError):
                return event
            row, text = event
            if text is not None:
                texts[row] = text
        reported = (
            [stats_holder.pop("stats", None)] if len(rows) == 1 else batch_stats.get("stats") or []
        )
        return [
            (text, reported[row] if row < len(reported) else None) for row, text in enumerate(texts)
        ]

    def drain():
        """At most chat's n cap per batch, so many prompts cannot exhaust memory."""
        produced, width = [], _LLAMA_HARD_LIMITS["n_cmpl"][1]
        for start in range(0, len(rows), width):
            chunk = rows[start : start + width]
            if cancel_event.is_set() and produced:
                produced += [("", None)] * len(chunk)
                continue
            result = drain_rows(chunk)
            if isinstance(result, GenStreamError):
                return result
            produced += result
        return produced

    choices, replies, stats = [], [], None
    prompt_tokens = completion_tokens = 0
    cached_tokens: Optional[int] = None
    failure = None
    watcher = asyncio.create_task(_await_disconnect_then_cancel(request, cancel_event))
    try:
        produced = (
            [("", None)] * len(rows)
            if budget == 0 or cancel_event.is_set()
            else await _run_blocking_generation(drain, cancel_event, name = "openai-completions")
        )
        if isinstance(produced, GenStreamError):
            failure, produced = produced, []
        for index, (text, stats) in enumerate(produced):
            prompt_index, choice = divmod(index, n)
            reason, usage = choice_end(resolved[prompt_index]["ids"], stats)
            if not choice:
                prompt_tokens += usage["prompt_tokens"]
                cached = cached_prompt_tokens(usage)
                if cached is not None:
                    cached_tokens = (cached_tokens or 0) + cached
            completion_tokens += usage["completion_tokens"]
            prefix = resolved[prompt_index]["text"] if echo else ""
            token_logprobs = (stats or {}).get("token_logprobs") if n_probs else None
            choices.append(
                {
                    "text": prefix + text,
                    "index": index,
                    # llama-server's shape, null when nothing was generated.
                    "logprobs": {"content": token_logprobs} if token_logprobs else None,
                    "finish_reason": reason,
                }
            )
            replies.append(text)
    except asyncio.CancelledError:
        backend.reset_generation_state(cancel_event)
        api_monitor.finish(monitor_id, "cancelled")
        raise
    except Exception as exc:
        failure = exc
    finally:
        await _stop_local_disconnect_cancel_watcher(watcher)
        tracker.__exit__(None, None, None)
    if failure is not None:
        backend.reset_generation_state(cancel_event)
        message = (
            _friendly_gen_stream_error(failure)
            if isinstance(failure, GenStreamError)
            else _friendly_error(failure)
        )
        api_monitor.fail(monitor_id, message)
        status, error = _mlx_completion_error(failure, message, body)
        raise HTTPException(status_code = status, detail = message if status == 500 else error)
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    single = len(choices) == 1
    api_monitor.set_reply(
        monitor_id,
        replies[0]
        if single
        else "\n\n".join(f"Choice {i + 1}:\n{r}" for i, r in enumerate(replies)),
    )
    # One choice's reason and timings would misdescribe several.
    if single:
        api_monitor.set_perf(monitor_id, stop_reason = choices[0]["finish_reason"])
    _monitor_usage(monitor_id, usage, timings = (stats or {}).get("timings") if single else None)
    if cancel_event.is_set():
        from core.inference.llama_keepwarm import mark_current_response_failed
        mark_current_response_failed()
    api_monitor.finish(monitor_id, "cancelled" if cancel_event.is_set() else "completed")
    return {
        **_text_completion_chunk(completion_id, created, model_name, "", None),
        "choices": choices,
        "usage": usage,
    }


@router.post("/completions", dependencies = [Depends(_refuse_ignored_alias_load_settings)])
@account_access.gpu_busy_route
async def openai_completions(request: Request, current_subject: str = Depends(get_current_subject)):
    """
    OpenAI-compatible text completions endpoint (non-chat).

    Proxies to the running llama-server's ``/v1/completions`` when a GGUF model is
    loaded or to a managed vLLM/SGLang engine's, and serves an MLX model in process.
    """
    from utils.hardware import DeviceType, get_device

    try:
        _pre = await request.json()
    except (json.JSONDecodeError, ValueError):
        _pre = _UNPARSEABLE_BODY
    _mlx_device = await asyncio.to_thread(get_device) == DeviceType.MLX
    # MLX hosts only; grammar compiles off the event loop, as chat's does.
    _mlx_refusal = (
        await asyncio.get_running_loop().run_in_executor(
            _SCHEMA_VALIDATION_EXECUTOR, _mlx_completions_refusal, _pre
        )
        if _mlx_device and isinstance(_pre, dict)
        else None
    )

    # Reject a request with no prompt before any automatic load so an invalid request never
    # swaps or reloads the resident model (as chat/embeddings already validate before
    # switching). Gate on every automatic-load trigger, and on a preview-owned slot the switch
    # helper would claim even with both features off.
    if _should_validate_before_switch():
        if isinstance(_pre, dict):
            _pre_prompt = _pre.get("prompt")
            if _pre_prompt is not None and not (
                isinstance(_pre_prompt, (str, list, tuple))
                or (isinstance(_pre_prompt, dict) and "prompt_string" in _pre_prompt)
            ):
                # Any other prompt is a deterministic client error; reject it before the
                # switch so a bad shape can't load a model only to be rejected after.
                raise HTTPException(
                    status_code = 400,
                    detail = "'prompt' must be a string, an array or a {\"prompt_string\": ...} object.",
                )
            if not _completions_prompt_present(_pre):
                raise HTTPException(status_code = 400, detail = "'prompt' is required for completions.")
            # A resident managed engine serves echo; a switch to a GGUF still refuses it below.
            _raise_ignored_completions_params(
                _pre, echo = not (_mlx_device or _active_managed_engine_backend() is not None)
            )
        elif _pre is not _UNPARSEABLE_BODY:
            # Reject before the switch so the slot claim can't take a preview-owned model.
            raise HTTPException(status_code = 400, detail = "Request body must be a JSON object")

    # Opt-in: load the requested local model before the loaded-state check. Only an MLX model
    # serves a raw prompt in process, and only a request it can serve as llama-server would.
    body = await _auto_switch_from_request_body(
        request,
        current_subject,
        gguf_only = _mlx_refusal is not None or not _mlx_device,
        gguf_only_reason = _mlx_refusal,
        # echo, which the check above left to the target: a GGUF one refuses it unloaded.
        gguf_target_check = (
            (lambda: _raise_ignored_completions_params(_pre)) if isinstance(_pre, dict) else None
        ),
        audio_cpp_ok = False,
    )
    llama_backend = get_llama_cpp_backend()
    mlx_backend = None if llama_backend.is_loaded else _active_mlx_backend()
    engine_backend = (
        None
        if llama_backend.is_loaded or mlx_backend is not None
        else _active_managed_engine_backend()
    )
    if not llama_backend.is_loaded and mlx_backend is None and engine_backend is None:
        await _raise_no_model_loaded(
            "No GGUF model loaded. Load a GGUF model first.",
            _raw_body_model(body),
            request,
            status = 503,
        )
    if not isinstance(body, dict):
        # Re-read to re-raise a malformed-body error; a valid non-dict body gets a clean 400.
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code = 400, detail = "Request body must be a JSON object")
    if mlx_backend is not None:
        refusal = await asyncio.get_running_loop().run_in_executor(
            _SCHEMA_VALIDATION_EXECUTOR, _mlx_completions_refusal, body
        )
        return await _mlx_completions(request, current_subject, mlx_backend, body, refusal)
    if engine_backend is not None:
        _raise_ignored_completions_params(body, echo = False)
        from routes.managed_engine_chat import managed_engine_completions
        return await managed_engine_completions(request, current_subject, engine_backend, body)
    _raise_ignored_completions_params(body)

    # No claim here: middleware claims on 2xx, and llama-server can still non-2xx a valid body, which would strand a preview-owned model as Unsloth-owned

    _resolved_max_tokens = _effective_openai_max_tokens_from_values(body.get("max_tokens"))
    body["max_tokens"] = (
        _resolved_max_tokens
        if _resolved_max_tokens is not None
        else (llama_backend.context_length or _DEFAULT_MAX_TOKENS_FLOOR)
    )
    # Apply recommended sampling and any UNSLOTH_SAMPLING_* operator pin so /v1/completions honors the same pins as chat; otherwise it is a verbatim proxy
    _fill_recommended_sampling_completions(body, getattr(llama_backend, "model_identifier", None))
    is_stream = body.get("stream", False)
    prompt_text = _flatten_monitor_prompt(body.get("prompt", ""))
    monitor_model = _monitor_active_model() or str(
        body.get("model") or _llama_public_model_id(llama_backend) or "default"
    )
    monitor_id = api_monitor.start(
        endpoint = request.url.path,
        via_api_key = _request_used_api_key(request),
        method = request.method,
        model = monitor_model,
        prompt = prompt_text,
        context_length = llama_backend.context_length,
        subject = current_subject,
    )

    if is_stream:

        async def _stream():
            # Manual httpx lifecycle + explicit iterator close; see _anthropic_passthrough_stream.
            # Buffer whole SSE events so ids and include_usage can be rewritten per event.
            _include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
            # Always request usage internally; _cmpl_stream_event_out filters it per the caller's opt-in.
            upstream_body = dict(body)
            _client_wants_progress = bool(body.get("return_progress"))
            upstream_body["return_progress"] = True
            upstream_stream_options = dict(body.get("stream_options") or {})
            upstream_stream_options["include_usage"] = True
            upstream_body["stream_options"] = upstream_stream_options
            _keepalive_s = _openai_passthrough_stream_keepalive_interval()
            from core.inference.llama_cpp import LlamaCppBackend
            from core.inference.llama_keepwarm import mark_response_failed

            client = _llama_stream_client()
            resp = None
            bytes_iter = None
            items_iter = None
            disconnect_event = threading.Event()
            disconnect_watcher = None
            # Register with the swap gate or a non-forced /unload tears the server down mid-response.
            # Entered inside the body generator so an unstarted body leaves nothing behind.
            _tracker = _TrackedCancel(disconnect_event, model = monitor_model, kind = "completions")
            _tracker.__enter__()
            # Must stay the last statement before the try: a raise in between leaks a permanent +1.
            _direct_llama_request_started()
            try:
                # Same event the relay loop polls, so a forced swap ends the request during prefill
                # instead of only once headers arrive.
                upstream = _LlamaUpstream(llama_backend, "/v1/completions")
                async with aclosing(
                    upstream.stream_response(client, upstream_body, disconnect_event, request)
                ) as opening:
                    async for opened in opening:
                        if opened is _LLAMA_STREAM_KEEPALIVE:
                            yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE.encode()
                        else:
                            resp = opened
                first_token_deadline = upstream.first_token_deadline
                if resp is None:
                    api_monitor.finish(monitor_id, "cancelled")
                    return
                if resp.status_code != 200:
                    err_bytes = await resp.aread()
                    err_text = err_bytes.decode("utf-8", errors = "replace")
                    api_monitor.fail(monitor_id, err_text[:500])
                    raise RuntimeError(f"llama-server returned {resp.status_code}: {err_text}")
                disconnect_watcher = asyncio.create_task(
                    _await_disconnect_then_close(request, resp, disconnect_event)
                )
                bytes_iter = resp.aiter_bytes()
                buffer = b""
                # Bound, not inlined: teardown must aclose() this before bytes_iter.
                items_iter = _aiter_llama_stream_items(
                    bytes_iter,
                    cancel_event = disconnect_event,
                    request = request,
                    first_token_deadline = first_token_deadline,
                    response = resp,
                    track_prefill_progress = True,
                    keepalive_interval_s = _keepalive_s,
                )
                progress_keepalive = _ProgressKeepalive(_keepalive_s)
                async for chunk in items_iter:
                    # Out of `buffer`: the split below would hand it to the monitor.
                    if chunk is _LLAMA_STREAM_KEEPALIVE:
                        yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE.encode()
                        continue
                    buffer += chunk
                    while b"\n\n" in buffer:
                        event, buffer = buffer.split(b"\n\n", 1)
                        if (
                            _monitor_openai_sse_event(
                                monitor_id,
                                event,
                                llama_backend.context_length,
                            )
                            == "error"
                        ):
                            # HTTP-200 SSE error: flag failed so the middleware does not claim the slot.
                            mark_response_failed(getattr(request, "scope", None))
                        if (
                            not _client_wants_progress
                            and b'"prompt_progress"' in event
                            and _is_prefill_progress_only(
                                LlamaCppBackend._sse_event_payload(event.decode("utf-8", "replace"))
                            )
                        ):
                            if progress_keepalive.due():
                                yield _OPENAI_PREFILL_PROGRESS_SSE.encode()
                            continue
                        out = _cmpl_stream_event_out(event, _include_usage)
                        if out is not None:
                            yield out + b"\n\n"
                if not disconnect_event.is_set() and buffer:
                    if (
                        _monitor_openai_sse_event(
                            monitor_id,
                            buffer,
                            llama_backend.context_length,
                        )
                        == "error"
                    ):
                        mark_response_failed(getattr(request, "scope", None))
                    out = _cmpl_stream_event_out(buffer, _include_usage)
                    if out is not None:
                        # Re-add the separator the split consumed so a final event is terminated.
                        yield out + b"\n\n"
                if disconnect_event.is_set():
                    mark_response_failed(getattr(request, "scope", None))
                    api_monitor.finish(monitor_id, "cancelled")
                    return
                api_monitor.finish(monitor_id)
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.CloseError) as e:
                if not disconnect_event.is_set():
                    logger.error("openai_completions stream error: %s", e)
                    api_monitor.fail(monitor_id, _friendly_error(e))
                    error_chunk = _openai_stream_error_chunk(e)
                    yield _openai_stream_error_sse_bytes(error_chunk)
                    return
                mark_response_failed(getattr(request, "scope", None))
                api_monitor.finish(monitor_id, "cancelled")
                return
            except asyncio.CancelledError:
                disconnect_event.set()
                api_monitor.finish(monitor_id, "cancelled")
                raise
            except Exception as e:
                if disconnect_event.is_set():
                    mark_response_failed(getattr(request, "scope", None))
                    api_monitor.finish(monitor_id, "cancelled")
                    return
                logger.error("openai_completions stream error: %s", e)
                api_monitor.fail(monitor_id, _friendly_error(e))
                error_chunk = _openai_stream_error_chunk(e)
                yield _openai_stream_error_sse_bytes(error_chunk)
                return
            finally:
                # Nested so a close-time failure still unregisters; a phantom entry 409s swaps.
                try:
                    await _aclose_stream_resources(
                        watchers = (disconnect_watcher,),
                        items = items_iter,
                        iterator = bytes_iter,
                        resp = resp,
                        client = client,
                    )
                finally:
                    _direct_llama_request_finished()
                    _tracker.__exit__(None, None, None)

        return _sse_streaming_response(_stream(), monitor_id = monitor_id)
    else:
        async with _monitored_llama_call(
            llama_backend,
            "/v1/completions",
            request = request,
            monitor_id = monitor_id,
            model = monitor_model,
            kind = "completions",
        ) as upstream:
            resp = await upstream.post(body, timeout = _llama_non_streaming_generation_timeout())

        if resp.status_code != 200:
            api_monitor.fail(monitor_id, resp.text[:500])
            raise _openai_passthrough_error(resp.status_code, resp.text)
        try:
            _monitor_openai_chunk(monitor_id, resp.json(), llama_backend.context_length)
        except Exception:
            pass
        api_monitor.finish(monitor_id)

        return Response(
            content = _rewrite_cmpl_id(resp.content),
            status_code = resp.status_code,
            media_type = "application/json",
        )


# =====================================================================

# OpenAI-Compatible Embeddings Proxy  (/embeddings → /v1/embeddings)
# =====================================================================


_STUDIO_EMBED_CONCURRENCY = 4
_STUDIO_EMBED_MAX_INPUTS = 2048
_studio_embed_semaphores: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_studio_embed_semaphores_guard = threading.Lock()


def _studio_embed_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    with _studio_embed_semaphores_guard:
        semaphore = _studio_embed_semaphores.get(loop)
        if semaphore is None:
            semaphore = _studio_embed_semaphores[loop] = asyncio.Semaphore(
                _STUDIO_EMBED_CONCURRENCY
            )
        return semaphore


def _resident_serves_embeddings(llama_backend) -> bool:
    return bool(llama_backend.is_loaded and getattr(llama_backend, "is_embedding_gguf", True))


def _embeddings_items(body: dict, *, tokens_ok: bool) -> list:
    value = body.get("input")
    if isinstance(value, str):
        items = [value]
    # `type(...) is int`, not isinstance: bool subclasses int.
    elif (
        tokens_ok
        and isinstance(value, list)
        and value
        and all(type(token) is int for token in value)
    ):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = []
    if not items:
        raise HTTPException(status_code = 400, detail = "'input' is required for embeddings.")
    if not tokens_ok and len(items) > _STUDIO_EMBED_MAX_INPUTS:
        raise HTTPException(
            status_code = 400,
            detail = f"'input' may hold at most {_STUDIO_EMBED_MAX_INPUTS} items.",
        )

    def _ok(item) -> bool:
        if isinstance(item, str):
            return bool(item)
        return (
            tokens_ok
            and isinstance(item, list)
            and bool(item)
            and all(type(token) is int for token in item)
        )

    if not all(_ok(item) for item in items):
        raise HTTPException(
            status_code = 400,
            detail = "'input' must be a non-empty string or an array of non-empty strings.",
        )
    encoding_format = body.get("encoding_format")
    if encoding_format is not None and encoding_format not in ("float", "base64"):
        raise HTTPException(
            status_code = 400, detail = "'encoding_format' must be 'float' or 'base64'."
        )
    _embeddings_truncate(body)
    return items


def _embeddings_truncate(body: dict) -> bool:
    """``truncate`` (Ollama / TEI spelling), default on (#14309)."""
    truncate = body.get("truncate", True)
    if not isinstance(truncate, bool):
        raise HTTPException(status_code = 400, detail = "'truncate' must be a boolean.")
    return truncate


def _embeddings_texts(body: dict) -> list[str]:
    return _embeddings_items(body, tokens_ok = False)


def _public_embedding_name(model_name: str) -> str:
    """Basename alone collides: checkpoints in different dirs can be different embedding spaces."""
    from utils.paths import is_local_path

    if not is_local_path(model_name):
        return model_name
    import hashlib

    normalized = model_name.replace("\\", "/").rstrip("/")
    base = normalized.rsplit("/", 1)[-1] or "model"
    return f"{base}-{hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:8]}"


def _public_embedding_identity(identity: str, model_name: str, label: str) -> str:
    """Redacts whole segments only; a substring replace would also rewrite sentence-transformers."""
    from core.rag.config import (
        EMBEDDING_IDENTITY_TAGS,
        _escape_identity_segment,
        _unescape_identity_segment,
        effective_gguf_repo_for_embedding_model,
    )
    from utils.paths import is_local_path

    tag = next((t for t in EMBEDDING_IDENTITY_TAGS if identity.startswith(f"{t}:")), None)
    if tag is None:
        return identity
    repo = effective_gguf_repo_for_embedding_model(model_name)
    # Check both: a hub id GGUF companion can be a local path (RAG_EMBED_GGUF_REPO or a stored repo), and that path is a segment of the identity too
    if not is_local_path(model_name) and not is_local_path(repo):
        return identity
    public = {model_name: label, repo: _public_embedding_name(repo)}
    segments = [_unescape_identity_segment(s) for s in identity[len(tag) + 1 :].split(":")]
    redacted = [_escape_identity_segment(public.get(s, s)) for s in segments]
    return ":".join([tag, *redacted])


def _embedding_payload(vector, encoding_format: str):
    if encoding_format == "base64":
        import base64
        import numpy as np
        return base64.b64encode(np.asarray(vector, dtype = np.float32).tobytes()).decode("ascii")
    # float16/32/64 numpy rows only: longdouble tolist() keeps numpy scalars.
    if getattr(vector, "ndim", None) == 1 and getattr(
        getattr(vector, "dtype", None), "char", None
    ) in ("e", "f", "d"):
        return vector.tolist()
    return [float(x) for x in vector]


def _names_studio_embedder(requested: str) -> Optional[str]:
    from core.rag import config as rag_config
    from core.rag import embeddings as rag_embeddings
    from utils.paths import is_local_path

    model = rag_config.effective_embedding_model()
    repo = rag_config.effective_gguf_repo_for_embedding_model(model)
    label = _public_embedding_name(model)
    wanted = requested.strip()
    if rag_config.embedding_identity_model(wanted) is not None:
        current = rag_embeddings.embedding_identity(model)
        if wanted in (current, _public_embedding_identity(current, model, label)):
            return model
        return None
    for name in (model, repo, label, _public_embedding_name(repo)):
        if not name:
            continue
        if is_local_path(name) or is_local_path(wanted):
            if wanted == name:
                return model
        elif wanted.casefold() == name.casefold():
            return model
    return None


def _resident_absent(llama_backend) -> bool:
    return not getattr(llama_backend, "is_loaded", False)


def _stashed_gguf_embeds() -> bool:
    from core.inference.llama_keepwarm import get_last_unloaded_model
    from core.inference.local_model_resolver import resolve_local_gguf
    from hub.services.models.ollama import ollama_model_ref_files

    last = get_last_unloaded_model()
    if not last:
        return False
    target_id, variant = last[0], last[1]
    try:
        # The variant beside a manifest reference is its tag, so pinning it asks for no quant.
        pin_variant = variant and not is_ollama_manifest_ref(target_id)
        resolved = resolve_local_gguf(
            f"{target_id}:{variant}" if pin_variant else target_id, allow_scan = False
        )
        path = resolved[0] if resolved else None
        if not path:
            return False
        # Read the blob out rather than materializing a link: this only asks what was stashed.
        if is_ollama_manifest_ref(path):
            path = ollama_model_ref_files(path)[0]
        probe = memory_estimate._probe_backend()
        probe._read_gguf_metadata(path)
        return bool(probe.is_embedding_gguf)
    except Exception:  # noqa: BLE001 - an unreadable stash is not an embedding model
        return False


async def _default_embeddings_request_body(request: Request) -> Optional[dict]:
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(body, dict):
        return None
    requested = body.get("model")
    return body if requested is None or requested == "" else None


async def _embeddings_client_gone(request: Request) -> bool:
    is_disconnected = getattr(request, "is_disconnected", None)
    if is_disconnected is None:
        return False
    try:
        return bool(await is_disconnected())
    except Exception:  # noqa: BLE001 - a broken transport reads as still connected
        return False


async def _resident_answers_embeddings(llama_backend, requested: str) -> bool:
    if not _resident_serves_embeddings(llama_backend):
        return False
    return await asyncio.to_thread(_loaded_satisfies, requested)


def _reference_is_decisive(requested: str) -> bool:
    """Only a GGUF quant label or a repo on disk counts; bare vendor ids must fall through, not 404."""
    from core.inference.openai_auto_download import (
        looks_like_gguf_hub_repo_id,
        looks_like_quant,
        split_model_ref,
    )

    from core.rag.config import embedding_identity_model

    base, variant = split_model_ref(requested)
    # Shape alone decides, with no index: a quant label or GGUF hub repo id is never a vendor alias.
    if looks_like_quant(variant) or looks_like_gguf_hub_repo_id(base):
        return True
    # A tag names one exact vector space; never answer it from a different one.
    if embedding_identity_model(requested) is not None:
        return True
    try:
        from core.inference.local_model_resolver import (
            index_is_built,
            resolve_local_gguf,
            warm_index_soon,
        )
        from utils.paths import is_local_path

        if resolve_local_gguf(requested, allow_scan = False) is not None:
            return True
        if not index_is_built():
            # A cold index is missing evidence, not absence: do not pass a local-looking name through.
            warm_index_soon()
            return is_local_path(requested) or "/" in requested
        return False
    except Exception:  # noqa: BLE001 - a broken index cannot clear the name either
        return True


async def _studio_embedder_request_body(request: Request) -> Optional[tuple[dict, str]]:
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(body, dict):
        return None
    requested = body.get("model")
    if not isinstance(requested, str) or not requested.strip():
        return None
    model = await asyncio.to_thread(_names_studio_embedder, requested)
    return (body, model) if model else None


async def _studio_embeddings(
    request: Request,
    body: dict,
    current_subject: str,
    model_name: Optional[str] = None,
) -> Response:
    from core.inference.llama_keepwarm import (
        untrack_admitted_inference,
        untrack_current_request,
    )
    from core.rag import config as rag_config
    from core.rag import embeddings as rag_embeddings

    # Untrack before encoding, or a 2xx claims the llama slot and blocks preview swaps.
    _scope = getattr(request, "scope", None)
    untrack_current_request(_scope)
    # The auto-switch hook admitted this before the route knew it lands here, so untrack the admitted tally; the preview busy guard reads that tally
    untrack_admitted_inference(_scope)

    texts = _embeddings_texts(body)
    encoding_format = body.get("encoding_format")
    if encoding_format is None:
        encoding_format = "float"
    dimensions = body.get("dimensions")
    model_name = model_name or rag_config.effective_embedding_model()
    label = _public_embedding_name(model_name)

    def _embed():
        # Pass the captured model: defaults re-read the live setting and can mix models.
        limit = rag_embeddings.max_tokens(model_name)
        count = rag_embeddings.token_counter(model_name)
        inputs = texts
        token_counts = rag_embeddings._many(count, inputs)
        if limit and max(token_counts) > limit:
            if not _embeddings_truncate(body):
                raise HTTPException(
                    status_code = 400,
                    detail = f"'input' exceeds the {limit}-token limit of {label}.",
                )
            inputs = [text for text, _ in rag_embeddings.clip_many_to_limit(inputs, count, limit)]
            logger.warning(
                "Embedding input over the %d-token limit of %s truncated to fit", limit, label
            )
            token_counts = rag_embeddings._many(count, inputs)
        if dimensions is not None and dimensions != rag_embeddings.dim(model_name):
            raise HTTPException(
                status_code = 400, detail = f"'dimensions' is not supported by {label}."
            )
        # An ST failure can swap to llama-server mid-encode; report the identity actually used.
        vectors, identity = rag_embeddings.encode_with_identity(
            inputs, model_name = model_name, normalize = True
        )
        return vectors, identity, sum(token_counts), limit

    monitor_id = None
    if not getattr(request.state, "skip_api_monitor", False):
        monitor_id = api_monitor.start(
            endpoint = request.url.path,
            via_api_key = _request_used_api_key(request),
            method = request.method,
            model = label,
            prompt = _flatten_monitor_prompt(body.get("input", "")),
            subject = current_subject,
        )
    # Release on the worker's lifetime: cancelling does not stop the to_thread worker.
    semaphore = _studio_embed_semaphore()
    acquire = asyncio.ensure_future(semaphore.acquire())
    try:
        while not acquire.done():
            await asyncio.wait({acquire}, timeout = 0.25)
            if not acquire.done() and await _embeddings_client_gone(request):
                raise _NonStreamingRequestCancelled("Request cancelled.")
    except (asyncio.CancelledError, _NonStreamingRequestCancelled) as exc:
        if not acquire.done():
            acquire.cancel()
        elif not acquire.cancelled() and acquire.exception() is None:
            semaphore.release()
        api_monitor.finish(monitor_id, "cancelled")
        if isinstance(exc, _NonStreamingRequestCancelled):
            raise _openai_admission_http_exception(exc, status_code = 499)
        raise
    try:
        gone = await _embeddings_client_gone(request)
    except asyncio.CancelledError:
        semaphore.release()
        api_monitor.finish(monitor_id, "cancelled")
        raise
    if gone:
        semaphore.release()
        api_monitor.finish(monitor_id, "cancelled")
        raise _openai_admission_http_exception(
            _NonStreamingRequestCancelled("Request cancelled."), status_code = 499
        )
    worker = asyncio.ensure_future(asyncio.to_thread(_embed))

    def _release_embed_permit(finished) -> None:
        if not finished.cancelled():
            finished.exception()  # retrieved so a cancelled request logs no "never retrieved"
        semaphore.release()

    worker.add_done_callback(_release_embed_permit)
    try:
        vectors, identity, prompt_tokens, limit = await asyncio.shield(worker)
    except asyncio.CancelledError:
        api_monitor.finish(monitor_id, "cancelled")
        raise
    except HTTPException as exc:
        api_monitor.fail(monitor_id, str(exc.detail))
        raise
    # Surface actionable errors instead of _friendly_error's generic message. 409: not ready yet.
    except (
        rag_embeddings.EmbeddingModelDownloadRequiredError,
        rag_embeddings.UnsafeEmbeddingModelError,
    ) as exc:
        # The configured model may be a local path, which every other field here hashes.
        detail = str(exc).replace(repr(model_name), repr(label))
        api_monitor.fail(monitor_id, detail)
        raise HTTPException(status_code = 409, detail = detail) from exc
    except Exception as exc:
        api_monitor.fail(monitor_id, _friendly_error(exc))
        raise HTTPException(
            status_code = 502, detail = f"Embedding model failed: {_friendly_error(exc)}"
        ) from exc

    def _serialize():
        payload = {
            "object": "list",
            "data": [
                {
                    "object": "embedding",
                    "index": index,
                    "embedding": _embedding_payload(vector, encoding_format),
                }
                for index, vector in enumerate(vectors)
            ],
            "model": _public_embedding_identity(identity, model_name, label),
            "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
        }
        # json.dumps(payload) holds the GIL for the whole body; per row, the loop gets it back between rows.
        rows = ", ".join([json.dumps(row) for row in payload["data"]])
        content = json.dumps({**payload, "data": []}).replace('"data": []', f'"data": [{rows}]', 1)
        return payload, content

    try:
        payload, content = await asyncio.to_thread(_serialize)
    except asyncio.CancelledError:
        api_monitor.finish(monitor_id, "cancelled")
        raise
    # The gauge only makes sense for a single input; prompt_tokens sums the batch.
    _monitor_openai_chunk(monitor_id, payload, limit if len(texts) == 1 else None)
    api_monitor.finish(monitor_id)
    return Response(content = content, media_type = "application/json")


# llama-server's refusals past one micro-batch (500) or the slot context (400), server-context.cpp;
# a splittable slot (LAST pooling, e.g. Qwen3-Embedding) refuses n_tokens >= n_ctx instead.
_LLAMA_EMBED_OVERFLOW_RE = re.compile(
    r"input \(\d+ tokens\) is (?:too large to process\. increase the physical batch size "
    r"\(current batch size: (\d+)\)|larger than the max context size \((\d+) tokens\))"
    r"|request \(\d+ tokens\) exceeds the available context size \((\d+) tokens\)"
)


def _llama_embedding_overflow_limit(resp) -> Optional[int]:
    if resp.status_code not in (400, 500):
        return None
    try:
        match = _LLAMA_EMBED_OVERFLOW_RE.search(resp.json()["error"]["message"])
    except Exception:  # noqa: BLE001
        return None
    if not match:
        return None
    if match.group(3):
        return int(match.group(3)) - 1
    return int(match.group(1) or match.group(2))


async def _truncated_llama_embedding_inputs(
    upstream: _LlamaUpstream, value, limit, cache: dict
) -> Optional[list]:
    """Strings past ``limit`` cut to their first tokens, keeping the special tokens llama-server
    adds around a string. None when nothing was cut. ``cache`` spans the retries."""
    items = [value] if isinstance(value, str) else value
    # A top-level array holding numbers is one prompt (tokens, or tokens mixed with strings).
    if not isinstance(items, list) or any(not isinstance(item, (str, list)) for item in items):
        return None

    async def tokenize(text: str, add_special: bool) -> Optional[list]:
        r = await upstream.post(
            {"content": text, "add_special": add_special},
            timeout = _DEFAULT_FIRST_TOKEN_TIMEOUT_S,
            path = "/tokenize",
        )
        try:
            tokens = r.json()["tokens"] if r.status_code == 200 else None
        except (ValueError, KeyError, TypeError):
            tokens = None
        return tokens if isinstance(tokens, list) else None

    out, cut = [], False
    for index, item in enumerate(items):
        # Short ASCII skips /tokenize (>= 1 byte per token); normalization can expand non-ASCII.
        if isinstance(item, str) and (not item.isascii() or len(item) + 8 > limit):
            if index not in cache:
                cache[index] = [await tokenize(item, True), None]
            full, bare = cache[index]
            if full is None:
                return None
            if len(full) > limit:
                if bare is None:
                    bare = cache[index][1] = await tokenize(item, False)
                    if bare is None:
                        return None
                extra = len(full) - len(bare)
                head = next((h for h in range(extra + 1) if full[h : h + len(bare)] == bare), None)
                if head is not None and limit > extra:
                    item = full[:head] + bare[: limit - extra] + full[head + len(bare) :]
                    cut = True
        out.append(item)
    return out if cut else None


def _embedding_response_json(resp):
    """The parsed body, or the exception parsing raised (each caller swallows it)."""
    try:
        return resp.json()
    except Exception as exc:  # noqa: BLE001
        return exc


def _embedding_tail_usage(content: bytes) -> Optional[dict]:
    """``usage`` when it is the body's last top-level key, else None.

    llama-server's json keeps keys sorted, so usage follows the data rows (format_embeddings_response_oaicompat).
    """
    start = content.rfind(b'"usage"')
    before = start - 1
    while before >= 0 and content[before] in b" \t\r\n":
        before -= 1
    if before < 0 or content[before] not in b",{":
        return None
    try:
        tail = content[start + 7 :].decode().lstrip()
        if not tail.startswith(":"):
            return None
        tail = tail[1:].lstrip()
        usage, end = json.JSONDecoder().raw_decode(tail)
    except ValueError:
        return None
    return usage if isinstance(usage, dict) and tail[end:].strip() == "}" else None


def _embedding_width(data) -> Optional[int]:
    try:
        if isinstance(data, Exception):
            raise data
        embedding = data["data"][0]["embedding"]
        if isinstance(embedding, str):
            return len(base64.b64decode(embedding)) // 4
        return len(embedding)
    except Exception:  # noqa: BLE001
        return None


def _embeddings_input_present(body: dict) -> bool:
    """Whether an embeddings body carries a usable ``input`` (non-empty)."""
    inp = body.get("input")
    if isinstance(inp, str):
        return inp != ""
    if isinstance(inp, (list, tuple)):
        return len(inp) > 0
    return inp is not None


@router.post("/embeddings", dependencies = [Depends(_refuse_ignored_alias_load_settings)])
@account_access.gpu_busy_route
async def openai_embeddings(request: Request, current_subject: str = Depends(get_current_subject)):
    """OpenAI-compatible embeddings: the resident embedding GGUF when one is loaded,
    else Unsloth's configured embedding model."""
    if model_slots.slots:
        try:
            await _route_to_extra_slot(_raw_body_model(await request.json()))
        except (json.JSONDecodeError, ValueError):
            pass
    else:
        routed_slot.set(None)
    llama_backend = get_llama_cpp_backend()
    # Validate before any automatic load (auto-switch, idle TTL, or a preview-owned slot claim) so a bad request never swaps the resident model
    if _should_validate_before_switch():
        try:
            _pre = await request.json()
        except (json.JSONDecodeError, ValueError):
            _pre = _UNPARSEABLE_BODY
        if isinstance(_pre, dict):
            _pre_input = _pre.get("input")
            if _pre_input is not None and not isinstance(_pre_input, (str, list, tuple)):
                # Reject a bad shape before the switch so it can't load a GGUF just to be rejected.
                raise HTTPException(status_code = 400, detail = "'input' must be a string or array.")
            if not _embeddings_input_present(_pre):
                raise HTTPException(status_code = 400, detail = "'input' is required for embeddings.")
            _embeddings_items(_pre, tokens_ok = True)
        elif _pre is not _UNPARSEABLE_BODY:
            # Reject before the switch so the slot claim can't take a preview-owned model.
            raise HTTPException(status_code = 400, detail = "Request body must be a JSON object")
    # Best-effort auto-switch: GGUF pooling support has no reliable pre-load probe.
    studio_request = await _studio_embedder_request_body(request)
    if studio_request is not None and not await _resident_answers_embeddings(
        llama_backend, studio_request[0]["model"]
    ):
        return await _studio_embeddings(
            request, studio_request[0], current_subject, model_name = studio_request[1]
        )
    if studio_request is None and _resident_absent(llama_backend):
        default_body = await _default_embeddings_request_body(request)
        if default_body is not None and not await asyncio.to_thread(_stashed_gguf_embeds):
            return await _studio_embeddings(request, default_body, current_subject)
    body = await _auto_switch_from_request_body(request, current_subject, gguf_only = True)
    llama_backend = get_llama_cpp_backend()
    if not llama_backend.is_loaded:
        # With the slot empty, refuse a decisive repo:QUANT rather than answer from another space.
        _named = _raw_body_model(body)
        if not isinstance(_named, str):
            _named = None
        if _named and not await asyncio.to_thread(_names_studio_embedder, _named):
            _decisive = await asyncio.to_thread(_reference_is_decisive, _named)
        else:
            _decisive = False
        if _decisive or not isinstance(body, dict):
            await _raise_no_model_loaded(
                "No GGUF model loaded. Load a GGUF model first.",
                _named,
                request,
                status = 503,
            )
    if not isinstance(body, dict):
        # Re-read to re-raise a malformed-body error; a valid non-dict body gets a clean 400.
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code = 400, detail = "Request body must be a JSON object")

    if not _resident_serves_embeddings(llama_backend):
        return await _studio_embeddings(request, body, current_subject)

    # No claim here: middleware claims on 2xx, and llama-server can still non-2xx a valid body, stranding a preview model; it ignores dimensions.
    body = dict(body)
    if account_access.managed_account():
        # llama-server fetches media URLs inside multimodal items; a managed account sends text or tokens only.
        _embeddings_items(body, tokens_ok = True)
    dimensions = body.pop("dimensions", None)
    truncate = _embeddings_truncate(body)
    body.pop("truncate", None)
    prompt_text = _flatten_monitor_prompt(body.get("input", ""))
    monitor_id = None
    monitor_model = _monitor_active_model() or str(
        body.get("model") or _llama_public_model_id(llama_backend) or "default"
    )
    if not getattr(request.state, "skip_api_monitor", False):
        monitor_id = api_monitor.start(
            endpoint = request.url.path,
            via_api_key = _request_used_api_key(request),
            method = request.method,
            model = monitor_model,
            prompt = prompt_text,
            context_length = llama_backend.context_length,
            subject = current_subject,
        )

    async with _monitored_llama_call(
        llama_backend,
        "/v1/embeddings",
        request = request,
        monitor_id = monitor_id,
        model = monitor_model,
        kind = "embeddings",
    ) as upstream:
        resp = await upstream.post(body, timeout = _DEFAULT_FIRST_TOKEN_TIMEOUT_S)
        original, cache, limit = body.get("input"), {}, None
        for _ in range(2):
            reported = _llama_embedding_overflow_limit(resp) if truncate else None
            if not reported:
                break
            # Cut the client's inputs, not the token arrays the first retry sent.
            limit = min(limit or reported, reported)
            inputs = await _truncated_llama_embedding_inputs(upstream, original, limit, cache)
            if not inputs:
                break
            logger.warning("Embedding input over the %d-token limit truncated to fit", limit)
            body["input"] = inputs
            resp = await upstream.post(body, timeout = _DEFAULT_FIRST_TOKEN_TIMEOUT_S)
    # A full parse holds the GIL even in a thread; the monitor alone needs only the tail's usage.
    data = None
    if resp.status_code == 200 and monitor_id and dimensions is None:
        usage = _embedding_tail_usage(resp.content)
        data = None if usage is None else {"usage": usage}
    if resp.status_code == 200 and data is None and (dimensions is not None or monitor_id):
        try:
            data = await asyncio.to_thread(_embedding_response_json, resp)
        except asyncio.CancelledError:
            api_monitor.finish(monitor_id, "cancelled")
            raise
    if resp.status_code == 200 and dimensions is not None and dimensions != _embedding_width(data):
        detail = f"'dimensions' is not supported by {_llama_public_model_id(llama_backend)}."
        api_monitor.fail(monitor_id, detail)
        raise HTTPException(status_code = 400, detail = detail)
    if resp.status_code != 200:
        api_monitor.fail(monitor_id, resp.text[:500])
    else:
        if monitor_id and not isinstance(data, Exception):
            try:
                _monitor_openai_chunk(monitor_id, data, _monitor_context_length())
            except Exception:
                pass
        api_monitor.finish(monitor_id)
    return Response(
        content = resp.content,
        status_code = resp.status_code,
        media_type = "application/json",
    )
