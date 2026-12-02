# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Speech-to-text sidecar (/audio/transcribe, /audio/stt/*), audio cancel and analysis.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.

# =====================================================================

# Speech-to-text (STT) sidecar  (/audio/transcribe, /audio/stt/*)
# =====================================================================


def _stt_engine_for_model(model: Optional[str]) -> Optional[str]:
    """Qwen3-ASR runs only on the mtmd sidecar; without this an explicit id fell through to Whisper."""
    if not model:
        return None
    from core.inference.audio_cpp_models import looks_like_audio_cpp, resolve
    from core.inference.stt_mtmd_sidecar import is_mtmd_model

    # Only mtmd and audio.cpp ids are forced; Whisper ids also work on the Transformers sidecar.
    if is_mtmd_model(model.strip()):
        return "mtmd"
    if looks_like_audio_cpp(model.strip()):
        return "audiocpp"
    try:
        audio_cpp_model = resolve(model.strip(), network = False)
    except Exception:  # noqa: BLE001 - unreadable from the cache: leave the default
        audio_cpp_model = None
    if audio_cpp_model is not None and audio_cpp_model.task == "asr":
        return "audiocpp"
    return None


def _resolve_stt_engine(engine: Optional[str]) -> str:
    """Normalize the requested STT engine name; default is Transformers."""
    normalized = (engine or "transformers").strip().lower()
    if normalized in ("", "transformers", "whisper"):
        return "transformers"
    if normalized in ("gguf", "ggml", "whisper_cpp", "whisper.cpp"):
        return "gguf"
    if normalized in ("mtmd", "llama_cpp", "llama.cpp"):
        return "mtmd"
    if normalized in ("audiocpp", "audio_cpp", "audio.cpp"):
        return "audiocpp"
    raise HTTPException(
        status_code = 422,
        detail = (
            f"Unknown STT engine '{engine}'. Use 'transformers', 'gguf', 'mtmd', or 'audiocpp'."
        ),
    )


def _resolve_serving_stt_engine(engine: Optional[str]) -> str:
    """Falls back to Transformers when whisper-server is missing, instead of 501ing every recording."""
    resolved = _resolve_stt_engine(engine)
    if resolved == "gguf":
        from core.inference import stt_ggml_sidecar
        if not stt_ggml_sidecar.is_available():
            return "transformers"
    # mtmd models exist in no other engine, so there is nothing to fall back to.
    return resolved


def _prepare_runtime_fallback_checkpoint(
    requested_engine: Optional[str],
    serving_engine: str,
    model: Optional[str],
    hf_token: Optional[str] = None,
) -> None:
    """Fetches the Transformers snapshot a broken whisper.cpp falls back to; without it every retry raises SttModelNotDownloadedError."""
    if serving_engine != "transformers" or _resolve_stt_engine(requested_engine) != "gguf":
        return
    from core.inference import stt_ggml_sidecar, stt_sidecar

    if stt_ggml_sidecar.runtime_inference_failure() is None:
        return
    if stt_sidecar.is_model_downloaded(model):
        return
    try:
        if account_access.account_scope() is None:
            stt_sidecar.start_model_download(model, hf_token)
        else:
            _start_account_stt_download(
                stt_sidecar, "transformers", model, account_access.account_hf_token(hf_token)
            )
    except Exception as exc:  # noqa: BLE001 - preparation is best effort, never fatal
        # Another dictation model already downloading is common; the caller says not downloaded anyway.
        logger.info(
            "Could not start the Transformers fallback download for STT model %r: %s",
            model,
            exc,
        )


def _stt_download_module(engine: str):
    """Module owning download/status for an engine."""
    if engine == "mtmd":
        from core.inference import stt_mtmd_sidecar
        return stt_mtmd_sidecar
    if engine == "gguf":
        from core.inference import stt_ggml_sidecar
        return stt_ggml_sidecar
    if engine == "audiocpp":
        from core.inference import stt_audiocpp_sidecar
        return stt_audiocpp_sidecar
    from core.inference import stt_sidecar

    return stt_sidecar


def _stt_sidecar_for(engine: str):
    """The sidecar serving an engine. One resolver, shared with the orchestrator."""
    from core.inference import stt_registry
    return stt_registry.sidecar_for(engine)


def _stt_resident_model(engine: str) -> Optional[str]:
    """The model an engine holds right now, or None when that cannot be read."""
    try:
        return _stt_sidecar_for(engine).loaded_model
    except Exception:  # noqa: BLE001 - a broken sidecar holds nothing we can report
        return None


def _stt_lifecycle() -> tuple:
    """Uses stt_registry directly if no orchestrator exists; building one blocks on hardware detection."""
    from core.inference import stt_registry
    from core.inference.orchestrator import peek_inference_backend

    backend = peek_inference_backend()
    if backend is None:
        return stt_registry.load, stt_registry.unload
    return backend.load_stt_model, backend.unload_stt_model


_stt_download_accounts: dict[str, str] = {}
_stt_download_id_accounts: dict[str, dict[str, str]] = {}
_stt_download_lock = threading.Lock()
_stt_grant_pending: dict[str, threading.Event] = {}


def _start_account_stt_download(
    module,
    engine,
    model,
    hf_token,
    revision = None,
):
    args = (model, hf_token, revision) if engine == "transformers" else (model, hf_token)
    if account_access.account_scope() is None:
        return module.start_model_download(*args)
    from core.account_jobs import account_is_retired

    with _stt_download_lock:
        # Shares retire_stt_downloads' lock: a start is either swept by it or sees this tombstone.
        if account_is_retired():
            raise HTTPException(status_code = 403, detail = "Account is retired")
        if module.download_status().get("downloading"):
            if _stt_download_accounts.get(engine, OWNER_ACCOUNT_ID) != current_account_id():
                raise HTTPException(
                    status_code = 409, detail = {"error": "download_busy", "retry_after": 1}
                )
            return module.start_model_download(*args)
        pending = _stt_grant_pending.get(engine)
        if pending is not None and not pending.is_set():
            raise HTTPException(
                status_code = 409, detail = {"error": "download_busy", "retry_after": 1}
            )
        repo = _stt_repo_reference(model, engine)
        account_access.authorize_download(repo, "model", hf_token)
        download_id = module.start_model_download(*args)
        _stt_download_accounts[engine] = current_account_id()
        account = current_account_id()
        if download_id is not None:
            attempts = _stt_download_id_accounts.setdefault(engine, {})
            attempts[str(download_id)] = account
            while len(attempts) > 64:
                attempts.pop(next(iter(attempts)))
        settled = _stt_grant_pending[engine] = threading.Event()

        def watch():
            try:
                while True:
                    status = module.download_status()
                    if not status.get("downloading"):
                        break
                    time.sleep(0.1)
                if status.get("error") or status.get("cancelled"):
                    return
                with _stt_download_lock:
                    if _stt_download_accounts.get(engine) != account:
                        return
                    downloaded = getattr(module, "is_model_downloaded", None)
                    complete = (
                        downloaded(model)
                        if downloaded is not None
                        else module._cached_model_path(model) is not None
                    )
                    if complete:
                        account_access.record_model_grant(repo)

            finally:
                settled.set()

        account_thread(target = watch, name = f"stt-grant-{engine}", daemon = True).start()
        return download_id


def retire_stt_downloads() -> None:
    """Cancel and reap this account's dictation downloads, which keep their own registry."""
    if account_access.account_scope() is None:
        return
    account = current_account_id()
    claimed = []
    with _stt_download_lock:
        for engine, owner in list(_stt_download_accounts.items()):
            if owner != account:
                continue
            module = _stt_download_module(engine)
            try:
                module.cancel_model_download()
            finally:
                _stt_download_accounts.pop(engine, None)
            claimed.append((engine, module))
    stragglers = []
    for engine, module in claimed:
        deadline = time.monotonic() + 10
        while module.download_status().get("downloading"):
            if time.monotonic() >= deadline:
                stragglers.append(engine)
                break
            time.sleep(0.1)
        else:
            _stt_grant_pending.pop(engine, None)
    if stragglers:
        raise RuntimeError(
            f"Retired account dictation downloads have not stopped: {sorted(stragglers)}"
        )


def _cancel_account_stt_download(
    module,
    engine,
    model = None,
    download_id = None,
):
    with _stt_download_lock:
        if (
            account_access.account_scope() is not None
            and _stt_download_accounts.get(engine, OWNER_ACCOUNT_ID) != current_account_id()
        ):
            return {"downloading": False, "cancelled": False}
        if download_id is not None:
            cancelled = module.cancel_model_download(model, download_id)
        elif model is not None:
            cancelled = module.cancel_model_download(model)
        else:
            cancelled = module.cancel_model_download()
        return {**module.download_status(), "cancelled": cancelled}


def _stt_repo_reference(model, engine):
    from core.inference import stt_ggml_sidecar, stt_mtmd_sidecar, stt_sidecar

    selected = _resolve_serving_stt_engine(engine)
    if selected == "gguf":
        return stt_ggml_sidecar.GGML_STT_REPOS.get(
            model or stt_ggml_sidecar.DEFAULT_GGML_STT_MODEL, model
        )
    if selected == "mtmd":
        spec = stt_mtmd_sidecar.MTMD_STT_MODELS.get(model)
        return spec.repo if spec else model
    if selected == "audiocpp":
        from core.inference.audio_cpp_models import DEFAULT_AUDIO_CPP_STT_MODEL, repo_of
        return repo_of(model or DEFAULT_AUDIO_CPP_STT_MODEL) or model
    return stt_sidecar.resolve_model_repo(model)


def _stt_resolved_model_id(model, engine):
    """The id the sidecar records for this request, resolved as its loader does."""
    from core.inference import stt_ggml_sidecar, stt_mtmd_sidecar, stt_sidecar
    try:
        if engine == "gguf":
            return stt_ggml_sidecar.resolve_ggml_model_id(model)
        if engine == "mtmd":
            return stt_mtmd_sidecar.resolve_mtmd_model_id(model)
        if engine == "audiocpp":
            from core.inference import stt_audiocpp_sidecar
            return stt_audiocpp_sidecar.resolve_audio_cpp_stt_model_id(model)
        return stt_sidecar.resolve_model_id(model)
    except Exception:  # noqa: BLE001 - an id the loader would refuse is not what it loaded
        return None


def _account_stt_status(status):
    for engine in ("transformers", "gguf", "mtmd", "audiocpp"):
        section = status[engine]
        loaded = section.get("loaded_model")
        if account_access.resident_hidden(f"stt:{engine}", loaded):
            section["loaded_model"] = None
            section["loaded"], section["yours"] = True, False
            if engine == "transformers":
                status["loaded_model"] = None
        section["downloaded_models"] = [
            model
            for model in section.get("downloaded_models", [])
            if account_access.model_visible(_stt_repo_reference(model, engine))
        ]
        download = section.get("download", {})
        attempt_accounts = _stt_download_id_accounts.get(engine, {})
        completed_download_ids = [
            download_id
            for download_id in download.get("completed_download_ids", [])
            if attempt_accounts.get(download_id) == current_account_id()
        ]
        if _stt_download_accounts.get(engine, OWNER_ACCOUNT_ID) != current_account_id():
            # Opaque ids tell stale trackers the engine moved on; no other account's model leaks.
            section["download"] = {
                "downloading": False,
                "download_id": download.get("download_id"),
                "completed_download_ids": completed_download_ids,
            }
        else:
            download["completed_download_ids"] = completed_download_ids
    return status


_AUDIO_CPP_RUNTIME_MISSING = {
    "available": False,
    "espeak": False,
    "backend": None,
    "release_tag": None,
    "expected_tag": None,
    "outdated": False,
}


def _audio_cpp_runtime_status() -> dict:
    try:
        from core.inference import audio_cpp_server

        binary = audio_cpp_server.find_audio_cpp_server_binary()
        if binary is None:
            return dict(_AUDIO_CPP_RUNTIME_MISSING)
        record = audio_cpp_server.read_install_record(binary)
        backend = record.get("backend")
        release_tag = record.get("release_tag")
        try:
            launch_backend = audio_cpp_server.select_backend(binary, False)
        except Exception as exc:  # noqa: BLE001 - the build is there even if its launch cannot be told
            logger.debug("audio.cpp backend selection failed: %s", exc)
            launch_backend = None
        status = {
            "available": True,
            "espeak": audio_cpp_server.binary_has_espeak(binary),
            "backend": backend if isinstance(backend, str) else None,
            "launch_backend": launch_backend,
            "release_tag": release_tag if isinstance(release_tag, str) else None,
            "expected_tag": None,
            "outdated": False,
        }
    except Exception as exc:  # noqa: BLE001 - a status poll must not fail on a probe
        logger.debug("audio.cpp runtime probe failed: %s", exc)
        return dict(_AUDIO_CPP_RUNTIME_MISSING)
    try:
        from utils import audio_cpp_update
        status.update(audio_cpp_update.release_status(binary, record))
    except Exception as exc:  # noqa: BLE001 - cannot tell is not outdated
        logger.debug("audio.cpp release lookup failed: %s", exc)
    return status


@studio_router.get("/audio/stt/status")
async def stt_status(
    model: Optional[str] = None, current_subject: str = Depends(get_current_subject)
):
    """Report STT availability and which model, if any, is resident.

    ``model`` extends the Transformers ``downloaded_models`` check to a
    custom Hugging Face repository beyond the curated defaults.
    """
    if account_access.managed_account() and model:
        # Transformers resolver refuses mtmd/audio.cpp keys, which would 500 a status poll.
        engine = _stt_engine_for_model(model) or "transformers"
        try:
            repo = _stt_repo_reference(model, engine)
        except Exception as exc:  # noqa: BLE001 - an id no engine accepts is not a server error
            raise HTTPException(status_code = 422, detail = str(exc)) from exc
        await asyncio.to_thread(account_access.require_model_access, repo)
    from core.inference import (
        stt_audiocpp_sidecar,
        stt_ggml_sidecar,
        stt_mtmd_sidecar,
        stt_sidecar,
    )
    from core.inference.stt_sidecar import (
        DEFAULT_STT_MODEL,
        STT_MODELS,
        get_stt_sidecar,
        is_available,
    )

    sidecar = get_stt_sidecar()
    ggml = stt_ggml_sidecar.get_ggml_stt_sidecar()
    mtmd = stt_mtmd_sidecar.get_mtmd_stt_sidecar()
    audiocpp = stt_audiocpp_sidecar.get_audio_cpp_stt_sidecar()
    audiocpp_downloaded = await asyncio.to_thread(stt_audiocpp_sidecar.downloaded_model_ids)
    # Choosing the launch backend can run the binary's --version.
    audio_cpp_runtime = await asyncio.to_thread(_audio_cpp_runtime_status)
    # The first probe imports torch, Transformers and PyAV (seconds); keep it off the event loop.
    transformers_available = await asyncio.to_thread(is_available)

    def downloaded_ids() -> tuple[list[str], list[str], list[str]]:
        transformers = [
            model_id for model_id in STT_MODELS if stt_sidecar.is_model_downloaded(model_id)
        ]
        if model and model not in STT_MODELS and stt_sidecar.is_model_downloaded(model):
            transformers.append(model)
        mtmd_ids = [
            model_id
            for model_id in stt_mtmd_sidecar.MTMD_STT_MODELS
            if stt_mtmd_sidecar.is_model_downloaded(model_id)
        ]
        gguf_ids = [
            model_id
            for model_id in stt_ggml_sidecar.GGML_STT_MODELS
            if stt_ggml_sidecar._cached_model_path(model_id) is not None
        ]
        return transformers, mtmd_ids, gguf_ids

    transformers_downloaded, mtmd_downloaded, gguf_downloaded = await asyncio.to_thread(
        downloaded_ids
    )
    response = JSONResponse(
        content = {
            "available": transformers_available,
            "loaded_model": sidecar.loaded_model,
            "loading": sidecar.is_loading(),
            "device": sidecar.device,
            "keep_alive_seconds": sidecar.keep_alive_seconds,
            "default_model": DEFAULT_STT_MODEL,
            "models": list(STT_MODELS.keys()),
            # Transformers block mirrors the gguf shape so clients read either generically; top-level fields above are kept for old clients.
            "transformers": {
                "available": transformers_available,
                "loaded_model": sidecar.loaded_model,
                "loading": sidecar.is_loading(),
                "device": sidecar.device,
                "keep_alive_seconds": sidecar.keep_alive_seconds,
                "default_model": DEFAULT_STT_MODEL,
                "models": list(STT_MODELS.keys()),
                "downloaded_models": transformers_downloaded,
                "download": stt_sidecar.download_status(),
            },
            # llama.cpp (mtmd) engine: non-Whisper ASR models.
            "mtmd": {
                "available": stt_mtmd_sidecar.is_available(),
                "loaded_model": mtmd.loaded_model,
                "loading": mtmd.is_loading(),
                "device": mtmd.device,
                "keep_alive_seconds": mtmd.keep_alive_seconds,
                "default_model": None,
                "models": list(stt_mtmd_sidecar.MTMD_STT_MODELS),
                "downloaded_models": mtmd_downloaded,
                "download": stt_mtmd_sidecar.download_status(),
            },
            # whisper.cpp (GGUF) engine.
            "gguf": {
                "available": stt_ggml_sidecar.is_available(),
                "loaded_model": ggml.loaded_model,
                "loading": ggml.is_loading(),
                "device": ggml.device,
                "keep_alive_seconds": ggml.keep_alive_seconds,
                "default_model": stt_ggml_sidecar.DEFAULT_GGML_STT_MODEL,
                "models": list(stt_ggml_sidecar.GGML_STT_MODELS.keys()),
                "downloaded_models": gguf_downloaded,
                "download": stt_ggml_sidecar.download_status(),
            },
            # models: recommended list plus downloads; downloaded_models: found by GGUF header in the HF cache.
            "audiocpp": {
                "available": stt_audiocpp_sidecar.is_available(),
                "loaded_model": audiocpp.loaded_model,
                "loaded_variant": audiocpp.loaded_variant,
                "loading": audiocpp.is_loading(),
                "device": audiocpp.device,
                "keep_alive_seconds": audiocpp.keep_alive_seconds,
                "default_model": None,
                "models": list(
                    dict.fromkeys(
                        [*stt_audiocpp_sidecar.AUDIO_CPP_STT_MODELS, *audiocpp_downloaded]
                    )
                ),
                "downloaded_models": audiocpp_downloaded,
                "download": stt_audiocpp_sidecar.download_status(),
            },
            # The audio.cpp runtime itself, for the Audio page's TTS and music rows.
            "audio_cpp_runtime": audio_cpp_runtime,
        }
    )
    if account_access.managed_account():
        status = json.loads(response.body)
        status = await asyncio.to_thread(_account_stt_status, status)
        return JSONResponse(content = status)
    return response


@studio_router.post("/audio/stt/download")
async def stt_download(
    payload: SttLoadRequest,
    current_subject: str = Depends(get_current_subject),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
):
    """Start a background download of a dictation model.

    Both engines download directly (a GGML checkpoint is a single file the Model
    Hub's GGUF variant planner cannot express; a Transformers checkpoint is a
    whole snapshot). Progress is reported by /audio/stt/status.
    """
    hf_token = account_access.account_hf_token(hf_token)
    from core.inference import stt_ggml_sidecar, stt_sidecar
    from core.inference.stt_sidecar import (
        SttModelCompatibilityError,
        SttModelIdError,
        validate_remote_model,
    )

    engine = _resolve_serving_stt_engine(payload.engine)
    module = _stt_download_module(engine)
    try:
        # Confirm a custom repo is Whisper (metadata-only) before downloading into the shared cache.
        if engine == "transformers":
            validated = await asyncio.to_thread(validate_remote_model, payload.model, hf_token)
            # Pin the download to the commit that was just validated so the
            # repo cannot be swapped between validation and snapshot_download.
            download_id = await asyncio.to_thread(
                _start_account_stt_download,
                module,
                engine,
                payload.model,
                hf_token,
                validated.get("revision"),
            )
        else:
            download_id = await asyncio.to_thread(
                _start_account_stt_download, module, engine, payload.model, hf_token
            )
    except SttModelIdError as e:
        raise HTTPException(status_code = 422, detail = str(e))
    except SttModelCompatibilityError as e:
        raise HTTPException(status_code = 422, detail = str(e))
    return JSONResponse(content = {**module.download_status(), "download_id": download_id})


@studio_router.post("/audio/stt/download/cancel")
async def stt_download_cancel(
    payload: Optional[SttLoadRequest] = None, current_subject: str = Depends(get_current_subject)
):
    """Stop an in-flight dictation model download.

    Partial files stay cached, so the same download resumes. Cancelling when
    nothing is downloading is a no-op, so a double click cannot fail.
    """
    from core.inference import stt_ggml_sidecar, stt_sidecar

    engine = _resolve_serving_stt_engine(payload.engine if payload else None)
    module = _stt_download_module(engine)
    status = await asyncio.to_thread(
        _cancel_account_stt_download,
        module,
        engine,
        payload.model if payload else None,
        payload.download_id if payload else None,
    )
    return JSONResponse(content = status)


@studio_router.post("/audio/stt/load")
async def stt_load(
    payload: SttLoadRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """Load the selected STT model after the user starts local dictation."""
    if account_access.managed_account():
        await asyncio.to_thread(
            account_access.require_model_access, _stt_repo_reference(payload.model, payload.engine)
        )
    from core.inference.stt_sidecar import (
        SttContextSizeError,
        SttLoadCancelledError,
        SttModelBusyError,
        SttModelCompatibilityError,
        SttModelIdError,
        SttModelNotDownloadedError,
        SttTranscriptionCancelledError,
        SttUnavailableError,
        get_stt_sidecar,
    )

    engine = _resolve_serving_stt_engine(payload.engine)
    await asyncio.to_thread(
        _prepare_runtime_fallback_checkpoint,
        payload.engine,
        engine,
        payload.model,
    )
    sidecar = _stt_sidecar_for(engine)
    load_stt, _ = _stt_lifecycle()
    cancel_event = threading.Event()
    disconnect_watcher = asyncio.create_task(
        _await_stt_disconnect_then_cancel(request, sidecar, cancel_event)
    )
    try:
        await asyncio.to_thread(
            functools.partial(
                load_stt,
                payload.model,
                engine,
                cancel_event,
                device = payload.device,
                **({"context_length": payload.context_length} if engine == "mtmd" else {}),
            )
        )
    except SttModelNotDownloadedError as e:
        raise HTTPException(status_code = 409, detail = str(e))
    except SttUnavailableError as e:
        raise HTTPException(status_code = 501, detail = str(e))
    except (SttLoadCancelledError, SttTranscriptionCancelledError) as e:
        raise HTTPException(status_code = 409, detail = str(e))
    except SttModelBusyError as e:
        raise HTTPException(status_code = 409, detail = str(e))
    except SttContextSizeError as e:
        raise HTTPException(status_code = 422, detail = str(e))
    except SttModelIdError as e:
        raise HTTPException(status_code = 422, detail = str(e))
    except SttModelCompatibilityError as e:
        raise HTTPException(status_code = 422, detail = str(e))
    except Exception as e:
        logger.error(f"STT load error: {e}", exc_info = True)
        raise HTTPException(status_code = 500, detail = safe_error_detail(e))
    finally:
        await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
    # The load lock is released and another account may have switched engines, so claim only ours.
    loaded = sidecar.loaded_model
    if loaded is not None and loaded == _stt_resolved_model_id(payload.model, engine):
        account_access.note_resident_account(f"stt:{engine}", loaded)
    else:
        loaded = None
    return JSONResponse(
        content = {"loaded_model": loaded, "device": sidecar.device if loaded else None}
    )


@studio_router.post("/audio/stt/validate")
async def stt_validate(
    payload: SttLoadRequest,
    current_subject: str = Depends(get_current_subject),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
):
    """Verify a Hub repository is a Whisper checkpoint before downloading it."""
    hf_token = account_access.account_hf_token(hf_token)
    from core.inference.stt_sidecar import (
        SttModelCompatibilityError,
        SttModelIdError,
        validate_remote_model,
    )

    try:
        result = await asyncio.to_thread(validate_remote_model, payload.model, hf_token)
    except (SttModelIdError, SttModelCompatibilityError) as e:
        raise HTTPException(status_code = 422, detail = str(e))
    return JSONResponse(content = result)


@studio_router.post("/audio/stt/unload")
async def stt_unload(
    engine: Optional[str] = None,
    model: Optional[str] = None,
    wait: bool = True,
    current_subject: str = Depends(get_current_subject),
):
    """Release the local STT model when dictation is idle.

    Without an engine, both sidecars unload so an engine switch in Voice
    settings always frees whichever backend was resident. ``model`` scopes the
    release to the model the caller claims: a surface owns one model, and another
    can switch the same engine between that ownership check and this request
    arriving, so the sidecar re-checks under its own lock rather than releasing
    whatever happens to be resident by then. ``wait=false`` skips a sidecar that
    is mid-transcription instead of draining it: a caller freeing memory as a
    convenience must not cost the user a recording that is still being decoded.
    """
    if engine is None:
        engines = None
    else:
        # Serving resolver: a gguf pick without whisper-server is served by Transformers, so unload must target that engine or the resident model is never freed.
        engines = [_resolve_serving_stt_engine(engine)]
    if account_access.managed_account():
        engines = [
            candidate
            for candidate in (engines or ["transformers", "gguf", "mtmd", "audiocpp"])
            if not account_access.resident_hidden(
                f"stt:{candidate}", _stt_sidecar_for(candidate).loaded_model
            )
        ]
    from core.inference.stt_registry import STT_ENGINES

    targets = list(STT_ENGINES if engines is None else engines)
    before = {name: _stt_resident_model(name) for name in targets}
    # Every engine is attempted even if one raises, so failing to free one never
    # skips the other (both can be resident after a switch).
    _, unload_stt = _stt_lifecycle()
    # expected_model by keyword: the registry unload takes it keyword-only.
    failed: list[str] = await asyncio.to_thread(
        unload_stt, engines, expected_model = model, wait = wait
    )
    if failed:
        raise HTTPException(
            status_code = 500,
            detail = f"Failed to unload STT engine(s): {', '.join(failed)}",
        )
    # The sidecar keeps a model it does not recognise as the claimed one (or one
    # mid-request under wait=false, or one swapped in before its lock), so report
    # whether an engine that held a model is actually empty now.
    held = [name for name, model_id in before.items() if model_id is not None]
    released = not held or any(_stt_resident_model(name) is None for name in held)
    return JSONResponse(content = {"loaded_model": None, "device": None, "released": released})


async def _transcribe_audio_bytes(
    raw: bytes,
    model: Optional[str],
    language: Optional[str],
    fast: bool,
    engine: Optional[str] = None,
    request: Optional[Request] = None,
    device: Optional[str] = None,
    *,
    context_length: int = 0,
) -> JSONResponse:
    """Run STT for already-decoded request bytes."""
    return JSONResponse(
        content = await _transcribe_audio_result(
            raw, model, language, fast, engine, request, device, context_length = context_length
        )
    )


@holds_inference
async def _transcribe_audio_result(
    raw: bytes,
    model: Optional[str],
    language: Optional[str],
    fast: bool,
    engine: Optional[str] = None,
    request: Optional[Request] = None,
    device: Optional[str] = None,
    on_progress = None,
    *,
    source_path: Optional[Path] = None,
    timestamps: bool = False,
    translate: bool = False,
    context_length: int = 0,
    prompt: Optional[str] = None,
) -> dict:
    """source_path is read in place by audio.cpp; translate is honoured only by the Transformers sidecar."""
    if account_access.managed_account():
        await asyncio.to_thread(
            account_access.require_model_access, _stt_repo_reference(model, engine)
        )
    from core.inference.stt_sidecar import (
        SttContextSizeError,
        SttIncompleteTranscriptionError,
        SttAudioDecodeError,
        SttAudioTooLongError,
        SttLanguageError,
        SttLoadCancelledError,
        SttModelBusyError,
        SttModelCompatibilityError,
        SttModelIdError,
        SttModelNotDownloadedError,
        SttUnavailableError,
        SttTranscriptionCancelledError,
    )

    if source_path is None:
        if not raw:
            raise HTTPException(status_code = 400, detail = "Audio is empty.")
        if len(raw) > _MAX_AUDIO_RAW_BYTES:
            raise HTTPException(status_code = 413, detail = "Audio is too large.")

    serving_engine = _resolve_serving_stt_engine(engine)
    if source_path is not None and serving_engine != "audiocpp":
        # Prepared WAVs are capped at 30 min; the encoded-upload cap would refuse past ~13 min.
        raw = await asyncio.to_thread(source_path.read_bytes)
        source_path = None
        if not raw:
            raise HTTPException(status_code = 400, detail = "Audio is empty.")
    await asyncio.to_thread(
        _prepare_runtime_fallback_checkpoint,
        engine,
        serving_engine,
        model,
    )
    sidecar = _stt_sidecar_for(serving_engine)
    transcribe = (
        functools.partial(sidecar.transcribe, task = "translate") if translate else sidecar.transcribe
    )
    if serving_engine == "mtmd":
        transcribe = functools.partial(transcribe, context_length = context_length, prompt = prompt)
    elif serving_engine == "gguf" and timestamps:
        transcribe = functools.partial(transcribe, timestamps = True)
    cancel_event = threading.Event() if request is not None or on_progress is not None else None
    disconnect_watcher = (
        asyncio.create_task(_await_stt_disconnect_then_cancel(request, sidecar, cancel_event))
        if request is not None and cancel_event is not None
        else None
    )
    try:
        # Load via the registry, not the sidecar: only it releases other engines (avoids OOM).
        load_stt, _ = _stt_lifecycle()
        on_phase = (
            (lambda phase: on_progress({"text": "", "phase": phase}))
            if on_progress is not None and source_path is not None
            else None
        )
        load_options = {"on_phase": on_phase} if on_phase is not None else {}
        if serving_engine == "mtmd":
            load_options["context_length"] = context_length
            # Decode first so a cold Auto start is sized once, not 4096 then a restart.
            prepare = getattr(sidecar, "prepare_cold_start", None) if not context_length else None
            prepared = (
                await asyncio.to_thread(holds_inference(prepare), raw, model, cancel_event)
                if prepare
                else None
            )
            if prepared is not None:
                start_context, decoded_audio = prepared
                if start_context is not None:
                    load_options["auto_start_context"] = start_context
                transcribe = functools.partial(transcribe, decoded_audio = decoded_audio)
        if source_path is not None and timestamps:
            await asyncio.to_thread(
                holds_inference(sidecar.ensure_aligner), model, on_phase, cancel_event
            )
            # Started with its aligner now, or transcribe_path would restart it.
            load_options["timestamps"] = True
        await asyncio.to_thread(
            holds_inference(
                functools.partial(
                    load_stt, model, serving_engine, cancel_event, device = device, **load_options
                )
            )
        )
        loaded = getattr(sidecar, "loaded_model", None)
        if loaded is not None and loaded == _stt_resolved_model_id(model, serving_engine):
            account_access.note_resident_account(f"stt:{serving_engine}", loaded)
        if source_path is not None:
            result = await asyncio.to_thread(
                holds_inference(
                    functools.partial(
                        sidecar.transcribe_path,
                        source_path,
                        model,
                        language,
                        timestamps = timestamps,
                        cancel_event = cancel_event,
                        on_phase = on_phase,
                    )
                )
            )
        elif on_progress is not None and serving_engine in ("transformers", "mtmd"):
            result = await asyncio.to_thread(
                holds_inference(transcribe),
                raw,
                model,
                language,
                fast,
                cancel_event,
                on_progress = on_progress,
            )
        elif cancel_event is None:
            result = await asyncio.to_thread(
                holds_inference(transcribe), raw, model, language, fast
            )
        else:
            result = await asyncio.to_thread(
                holds_inference(transcribe),
                raw,
                model,
                language,
                fast,
                cancel_event,
            )
    except asyncio.CancelledError:
        if cancel_event is not None:
            # cancel_transcription takes a lock a load can hold, so inline would stall the loop.
            threading.Thread(
                target = sidecar.cancel_transcription,
                args = (cancel_event,),
                daemon = True,
            ).start()
        raise
    except SttTranscriptionCancelledError as e:
        raise HTTPException(status_code = 499, detail = str(e))
    except SttUnavailableError as e:
        raise HTTPException(status_code = 501, detail = str(e))
    except SttLoadCancelledError as e:
        raise HTTPException(status_code = 409, detail = str(e))
    except SttModelNotDownloadedError as e:
        raise HTTPException(status_code = 409, detail = str(e))
    except SttModelBusyError as e:
        # Another client switching the dictation model is normal concurrency; say retry, not a failure.
        raise HTTPException(status_code = 409, detail = str(e))
    except (SttContextSizeError, SttIncompleteTranscriptionError) as e:
        raise HTTPException(status_code = 422, detail = str(e))
    except SttModelIdError as e:
        raise HTTPException(status_code = 422, detail = str(e))
    except SttModelCompatibilityError as e:
        raise HTTPException(status_code = 422, detail = str(e))
    except SttLanguageError as e:
        raise HTTPException(status_code = 422, detail = str(e))
    except SttAudioTooLongError as e:
        raise HTTPException(status_code = 413, detail = str(e))
    except SttAudioDecodeError as e:
        raise HTTPException(status_code = 400, detail = str(e))
    except Exception as e:
        logger.error(f"Transcription error: {e}", exc_info = True)
        raise HTTPException(status_code = 500, detail = safe_error_detail(e))
    finally:
        if disconnect_watcher is not None:
            await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
    speakers = result.get("speakers") if isinstance(result, dict) else None
    if isinstance(speakers, list) and all(isinstance(s, str) for s in speakers):
        from core.inference.stt_capabilities import label_speakers
        result = {**result, "speakers": label_speakers(speakers)}
    return result


@studio_router.post("/audio/transcribe")
async def transcribe_audio(
    payload: TranscribeRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """Transcribe dictation audio to text via the STT sidecar.

    Runs alongside the chat model without evicting it, so any model (including
    text-only ones) can be driven by voice.
    """
    b64 = payload.audio or ""
    if not b64:
        raise HTTPException(status_code = 400, detail = "No audio provided.")
    if len(b64) > _MAX_AUDIO_B64_CHARS:
        raise HTTPException(status_code = 413, detail = "Audio is too large.")
    try:
        raw = base64.b64decode(b64, validate = True)
    except Exception:
        raise HTTPException(status_code = 400, detail = "Audio is not valid base64.")
    # Cancel on disconnect like the raw/OpenAI routes, or the sidecar keeps transcribing under its lock.
    return await _transcribe_audio_bytes(
        raw,
        payload.model,
        payload.language,
        payload.fast,
        payload.engine,
        request,
        payload.device,
        context_length = payload.context_length,
    )


def _parse_stt_context_length_query(value: Any) -> int:
    # Query parameters arrive as strings. Do not let Pydantic coerce "4096.0" or a boolean.
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        value = int(value)
    return validate_stt_context_length(value)


@studio_router.post("/audio/transcribe/raw")
async def transcribe_audio_raw(
    request: Request,
    model: Optional[str] = None,
    language: Optional[str] = None,
    fast: bool = False,
    engine: Optional[str] = None,
    # Literal so a misspelled "cpu" is a 422, not a silent fallback to GPU.
    device: Optional[Literal["auto", "cpu", "gpu"]] = None,
    current_subject: str = Depends(get_current_subject),
    stream: bool = False,
    title: str = Query("Recording", max_length = 255),
    context_length: Annotated[int, BeforeValidator(_parse_stt_context_length_query)] = 0,
    timestamps: bool = False,
):
    """Transcribe a raw audio body without base64 or JSON conversion overhead; ``timestamps``
    adds whisper.cpp's segments (audio.cpp models that always time their text return them anyway)."""
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > _MAX_AUDIO_RAW_BYTES:
            raise HTTPException(status_code = 413, detail = "Audio is too large.")
        chunks.append(chunk)
    if stream:
        from core.inference.transcript_stream import stream_transcript
        raw = b"".join(chunks)
        return StreamingResponse(
            stream_transcript(
                lambda on_progress: _transcribe_audio_result(
                    raw,
                    model,
                    language,
                    fast,
                    engine,
                    None,
                    device,
                    on_progress,
                    context_length = context_length,
                ),
                title,
            ),
            media_type = "application/x-ndjson",
            headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )
    return JSONResponse(
        content = await _transcribe_audio_result(
            b"".join(chunks),
            model,
            language,
            fast,
            engine,
            request,
            device,
            context_length = context_length,
            timestamps = timestamps,
        )
    )


def _refuse_stt_caps(caps: dict, *, timestamps: bool, speakers: bool) -> None:
    """422 when the model cannot add what the transcript asks for."""
    if timestamps and caps["timestamps"] == "unsupported":
        raise HTTPException(
            status_code = 422,
            detail = "This model cannot add timestamps. Pick Qwen3-ASR (audio.cpp), Parakeet-TDT, "
            "MOSS-Transcribe-Diarize or VibeVoice-ASR.",
        )
    if speakers and not caps["speakers"]:
        raise HTTPException(
            status_code = 422,
            detail = "This model cannot tell speakers apart. Pick MOSS-Transcribe-Diarize or "
            "VibeVoice-ASR.",
        )


def _prepared_upload(raw: bytes, rate: int) -> Path:
    """An upload decoded to a mono WAV at ``rate`` in this account's inputs, for audio.cpp to read
    in place. The caller removes it."""
    from core.inference import audio_inputs

    directory = audio_inputs.inputs_dir()
    stem = uuid.uuid4().hex
    src = directory / f".{stem}.upload.tmp"
    dst = directory / f".{stem}.{rate}.wav"
    try:
        src.write_bytes(raw)
        # Refused past 30 minutes like every other transcription, never cut short.
        audio_inputs.transcode(src, dst, rate = rate, mono = True)
    finally:
        src.unlink(missing_ok = True)
    return dst


def _source_transcript(result: dict, source, speakers: bool) -> dict:
    out = dict(result)
    if not (speakers and out.get("speakers")):
        out.pop("speakers", None)
        if out.get("segments"):
            out["segments"] = [
                {k: v for k, v in s.items() if k != "speaker"} for s in out["segments"]
            ]
    out["source"] = {"kind": source.kind, "id": source.id, "name": source.name}
    out["timestamps"] = bool(out.get("segments"))
    return out


def _accent_refused() -> HTTPException:
    return HTTPException(
        status_code = 422,
        detail = "This model cannot take a speaker accent hint. Clear it, or pick Qwen3-ASR "
        "(llama.cpp) or a connection to a non-Whisper transcription model.",
    )


async def _external_source_transcript(
    body: TranscribeSourceRequest, source, request: Request
) -> dict:
    from core.inference import audio_inputs, audio_metrics, stt_capabilities

    def _encode():
        path = audio_inputs.prepared_path(source, 16000)
        flac, _ = audio_inputs.encode_wav(path.read_bytes(), "flac")
        return audio_metrics.wav_seconds(path), flac

    try:
        duration, audio = await asyncio.to_thread(_encode)
    except audio_inputs.AudioInputError as exc:
        raise _audio_source_error(exc) from None
    if len(audio) > _MAX_AUDIO_RAW_BYTES:
        raise HTTPException(
            status_code = 413,
            detail = (
                f"This audio comes to {len(audio) / 2**20:.0f} MB, past the "
                f"{_MAX_AUDIO_RAW_BYTES // 2**20} MB a connection takes. Trim it, or pick an "
                "on-device model."
            ),
        )
    response = await _external_stt_transcription(
        provider_id = body.provider_id,
        raw = audio,
        filename = "audio.flac",
        content_type = "audio/flac",
        model = body.model,
        language = body.language,
        response_format = "verbose_json" if body.timestamps else "json",
        timestamp_granularities = ["segment", "word"] if body.timestamps else None,
        encrypted_api_key = None,
        request = request,
        prompt = stt_capabilities.accent_prompt(body.speaker_accent),
    )
    data = json.loads(response.body) if "json" in response.media_type else {}
    if not isinstance(data, dict) or not isinstance(data.get("text"), str):
        raise HTTPException(status_code = 502, detail = "The connection returned no transcript.")

    def spans(key: str, text_key: str) -> list[dict]:
        return [
            {
                "start": s.get("start"),
                "end": s.get("end"),
                text_key: str(s.get(text_key, "")).strip(),
            }
            for s in data.get(key) or ()
            if isinstance(s, dict)
        ]

    result = {
        "text": data["text"].strip(),
        "model": body.model,
        "language": data.get("language") or body.language,
        "duration": duration,
    }
    if body.timestamps:
        result.update(segments = spans("segments", "text"), words = spans("words", "word"))
    return _source_transcript(result, source, False)


def _refuse_long_source(
    source,
    cap: float,
    *,
    connection: bool = False,
) -> None:
    """413 before any model load or upload when the source runs past ``cap`` seconds."""
    from core.inference import audio_edit, audio_inputs

    seconds = audio_edit.wav_seconds(source.path)
    if seconds is None or seconds <= cap:
        return
    who = "A connection takes" if connection else "This model transcribes"
    longest = audio_inputs.length_words(audio_inputs.transcribe_max_seconds())
    raise audio_inputs.AudioInputError(
        413,
        f"{who} up to {audio_inputs.length_words(cap)} of audio. Trim it, or pick an audio.cpp "
        f"model, which takes up to {longest}.",
    )


@studio_router.post("/audio/transcribe/source")
async def transcribe_audio_source(
    body: TranscribeSourceRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """Transcribe Audio page audio named by id, streamed as NDJSON and saved to history."""
    from core.inference import audio_inputs, stt_capabilities, stt_details
    from core.inference.transcript_stream import stream_transcript

    accent_prompt = stt_capabilities.accent_prompt(body.speaker_accent)
    if body.provider_id is not None:
        if accent_prompt and not stt_capabilities.connection_takes_accent_hint(body.model):
            raise _accent_refused()

        def _resolve():
            source = audio_inputs.resolve_source(body.source.model_dump(exclude_none = True))
            _refuse_long_source(source, stt_capabilities.max_seconds_for(None), connection = True)
            return source

        try:
            source = await asyncio.to_thread(_resolve)
        except audio_inputs.AudioInputError as exc:
            raise _audio_source_error(exc) from None
        return StreamingResponse(
            stream_transcript(
                lambda _on_progress: _external_source_transcript(body, source, request),
                body.title or source.name,
            ),
            media_type = "application/x-ndjson",
            headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    engine = body.engine or await asyncio.to_thread(_stt_engine_for_model, body.model)
    serving_engine = _resolve_serving_stt_engine(engine)
    caps = await asyncio.to_thread(stt_capabilities.capabilities_for, body.model, serving_engine)
    _refuse_stt_caps(caps, timestamps = body.timestamps, speakers = body.speakers)
    if accent_prompt and not caps.get("accent_hint"):
        raise _accent_refused()
    rate = stt_details.FIXED_SPAN_RATES.get(caps["family"], 16000)
    cap = stt_capabilities.max_seconds_for(serving_engine)

    def _prepare():
        source = audio_inputs.resolve_source(body.source.model_dump(exclude_none = True))
        _refuse_long_source(source, cap)
        return source, audio_inputs.prepared_path(source, rate, cap)

    try:
        source, path = await asyncio.to_thread(_prepare)
    except audio_inputs.AudioInputError as exc:
        raise _audio_source_error(exc) from None

    async def _run(on_progress):
        result = await _transcribe_audio_result(
            b"",
            body.model,
            body.language,
            False,
            engine,
            None,
            body.device,
            on_progress,
            source_path = path,
            timestamps = body.timestamps,
            context_length = body.context_length,
            prompt = accent_prompt,
        )
        return _source_transcript(result, source, body.speakers)

    return StreamingResponse(
        stream_transcript(_run, body.title or source.name),
        media_type = "application/x-ndjson",
        headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@studio_router.get("/audio/stt/capabilities")
async def stt_model_capabilities(
    model: Optional[str] = Query(None, max_length = 512),
    engine: Optional[str] = Query(None, max_length = 64),
    current_subject: str = Depends(get_current_subject),
):
    """What ``model`` can add to a transcript (timestamps, speakers) and where it runs. Offline."""
    from core.inference import stt_capabilities
    return await asyncio.to_thread(stt_capabilities.capabilities_for, model, engine)


@router.post("/audio/cancel")
async def cancel_audio_run(
    body: AudioCancelRequest, current_subject: str = Depends(get_current_subject)
):
    """Stop the /audio/run sent with this cancel_id, as a disconnect would: it answers 499 and saves
    nothing. A cancel that arrives first is kept for 30 s. Returns {"cancelled": N}."""
    return {"cancelled": _cancel_by_cancel_id_or_stash(("audio", body.cancel_id))}


_ANALYZE_MAX_SECONDS = 600.0


def _analyze_metrics(path: Path) -> dict[str, Any]:
    """Metrics for a PCM or float WAV as is; anything else is decoded to a temporary 16-bit WAV first."""
    import wave

    from core.inference import audio_inputs, audio_metrics

    try:
        if audio_metrics.wav_seconds(path) > _ANALYZE_MAX_SECONDS:
            raise audio_inputs.AudioInputError(413, "Audio is longer than 10 minutes.")
        return audio_metrics.measure_file(path)
    except audio_inputs.AudioInputError:
        raise
    except (wave.Error, EOFError, ValueError):
        pass
    decoded = audio_inputs.inputs_dir() / f".analyze-{uuid.uuid4().hex}.wav"
    try:
        audio_inputs.transcode(path, decoded, max_seconds = _ANALYZE_MAX_SECONDS)
        return audio_metrics.measure_file(decoded)
    finally:
        decoded.unlink(missing_ok = True)


async def _analyze_transcript(source, expected_text: str, request: Request) -> dict[str, Any]:
    """Transcribe with the resident speech-to-text model, else the default, and score the match."""
    from core.inference import audio_inputs, stt_capabilities, stt_details, stt_registry
    from core.inference.audio_metrics import match_score
    from core.inference.stt_sidecar import DEFAULT_STT_MODEL

    def usable(resident: Optional[str], name: str) -> bool:
        # A managed caller cannot use a resident model another account loaded outside its access.
        if not resident or not account_access.managed_account():
            return bool(resident)
        try:
            account_access.require_model_access(_stt_repo_reference(resident, name))
        except HTTPException:
            return False
        return True

    model, engine = DEFAULT_STT_MODEL, None
    for name in stt_registry.STT_ENGINES:
        resident = await asyncio.to_thread(_stt_resident_model, name)
        if await asyncio.to_thread(usable, resident, name):
            model, engine = resident, name
            break
    serving_engine = _resolve_serving_stt_engine(engine)
    caps = await asyncio.to_thread(stt_capabilities.capabilities_for, model, serving_engine)
    rate = stt_details.FIXED_SPAN_RATES.get(caps["family"], 16000)
    try:
        path = await asyncio.to_thread(audio_inputs.prepared_path, source, rate)
    except audio_inputs.AudioInputError as exc:
        raise _audio_source_error(exc) from None
    result = await _transcribe_audio_result(
        b"", model, None, False, engine, request, None, source_path = path
    )
    transcript = str(result.get("text") or "").strip()
    # Word edit distance grows with both lengths, so it stays off the event loop.
    score = await asyncio.to_thread(match_score, expected_text, transcript)
    return {"transcript": transcript, "stt_model": model, "match_score": score}


@router.post("/audio/analyze", response_model = AudioAnalyzeResponse)
async def analyze_audio(
    body: AudioAnalyzeRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """Measure an upload, history clip or saved voice: duration, loudness (LUFS), true peak,
    clipping and the span that holds sound. With expected_text, also the transcript and how well
    it matches. Nothing is saved."""
    from core.inference import audio_inputs

    ref = body.model_dump(include = {"input_id", "clip_id", "voice_id"}, exclude_none = True)
    try:
        source = await asyncio.to_thread(audio_inputs.resolve_source, ref)
        metrics = await asyncio.to_thread(_analyze_metrics, source.path)
    except audio_inputs.AudioInputError as exc:
        raise _audio_source_error(exc) from None
    if body.expected_text is not None:
        metrics.update(await _analyze_transcript(source, body.expected_text, request))
    return AudioAnalyzeResponse(**metrics)
