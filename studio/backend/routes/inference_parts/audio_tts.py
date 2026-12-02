# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Audio (TTS) generation: /audio/generate, /audio/run, /audio/speech, and the OpenAI /audio/transcriptions and /audio/translations.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.

# =====================================================================

# Audio (TTS) Generation  (/audio/generate)
# =====================================================================

_TRANSFORMERS_TTS_AUDIO_TYPES = frozenset(
    (
        "snac",
        "csm",
        "bicodec",
        "dac",
        "higgs_tts2",
        "moss_tts_local",
        "moss_tts_nano",
        "higgs_tts3",
        "minimax_music3",
        "audiocpp_tts",
        "audiocpp_music",
    )
)
# NativeAudioBackend._context_length ignores the requested window for these.
_CONTEXT_OVERRIDE_IGNORED_AUDIO_TYPES = frozenset(("moss_tts_local", "moss_tts_nano"))
# inference.py: load_model raises max_seq_length <= 0 to this before loading.
_STANDARD_LOAD_DEFAULT_CONTEXT = 2048
_MINIMAX_NEEDS_DESCRIPTION = "MiniMax Music 3 requires a music description in addition to lyrics."


def _audio_cpp_music_request_problem(
    family: Optional[str], lyrics: Optional[str], description: Optional[str]
) -> Optional[str]:
    """Checked on the route so a family's missing required field is a 400 naming it, not a worker 500."""
    if family == "minimax_music3" and not str(lyrics or "").strip():
        return "MiniMax Music 3 needs lyrics."
    if family == "yue2" and not str(description or "").strip():
        return "YuE2 needs a style description."
    if family == "heartmula":
        if not str(lyrics or "").strip() or not str(description or "").strip():
            return "HeartMuLa needs lyrics and a description of the style."
    return None


def _audio_model_label(model_name: Optional[str]) -> str:
    """``audio-cpp/audio.cpp-gguf/Maya1-GGUF`` -> ``Maya1``, for a sentence naming the model."""
    label = str(model_name or "").rstrip("/").rsplit("/", 1)[-1]
    label = re.sub(r"[-_.]gguf$", "", label, flags = re.IGNORECASE)
    return label or "This model"


def _audio_request_problem(
    model_info: dict,
    model_name: Optional[str],
    audio_type: Optional[str],
    payload: ChatCompletionRequest,
    run_inputs: Optional[dict],
) -> Optional[str]:
    """Why the loaded model cannot serve this request, in words for the user; else None."""
    workflows = model_info.get("audio_workflows")
    label = _audio_model_label(model_name)
    inputs = (run_inputs or {}).get("audio_inputs") or {}
    if (run_inputs or {}).get("workflow") == "edit":
        from core.inference import audio_edit

        # The llama.cpp direct path reports no workflows.
        if not workflows or "edit" not in workflows or not model_info.get("audio_edit"):
            return "Load a model that can edit speech."
        if not inputs.get("source"):
            return "Add a recording to edit."
        return audio_edit.request_problem(
            model_info.get("audio_edit"),
            run_inputs.get("edit"),
            str(run_inputs.get("text") or ""),
            run_inputs.get("reference_text"),
            label,
        )
    if run_inputs and run_inputs.get("workflow") == "music":
        # The model may have changed since the route checked the mode.
        if not model_info.get("audio_music"):
            return _audio_music_unavailable(label)
        return None
    converting = bool(run_inputs) and run_inputs.get("workflow") == "convert"
    cloning = (
        bool(run_inputs)
        and not converting
        and (run_inputs.get("workflow") == "clone" or bool(inputs))
    )
    if converting:
        problem = _audio_convert_problem(model_info, label, run_inputs)
        if problem:
            return problem
    elif cloning:
        if not workflows or "clone" not in workflows:
            return "Load a model that can clone a voice."
        if not inputs.get("reference"):
            return "Add a reference clip to clone."
        rules = model_info.get("audio_clone") or {}
        if inputs.get("emotion") and not rules.get("emotion_audio"):
            return f"{label} does not take an emotion clip."
        if (
            rules.get("reference_text") == "required"
            and not str((run_inputs or {}).get("reference_text") or "").strip()
        ):
            from core.inference.audio_cpp_models import option_matches
            if not option_matches(rules.get("reference_text_waived") or [], payload.audio_options):
                return "Type what's said in the reference clip."
    elif (
        workflows is not None
        and audio_type == "audiocpp_tts"
        and "speak" not in workflows
        and "clone" in workflows
    ):
        return f"{label} speaks in a voice cloned from a recording. Open Clone and add one."
    elif (
        workflows is not None
        and audio_type == "audiocpp_tts"
        and "speak" not in workflows
        and "convert" in workflows
    ):
        return f"{label} converts recordings. Open Convert and add one."
    if (
        "instruct" in (model_info.get("audio_required_inputs") or [])
        and not str(payload.audio_instructions or "").strip()
    ):
        return f"{label} needs a voice description."
    return None


def _audio_convert_problem(model_info: dict, label: str, run_inputs: dict) -> Optional[str]:
    caps = model_info.get("audio_convert")
    if "convert" not in (model_info.get("audio_workflows") or []) or not caps:
        return "Load a model that can convert a voice."
    given = run_inputs.get("convert_inputs") or ()
    if "source" not in given:
        return "Add the recording to convert."
    builtin = caps.get("target") == "builtin"
    if builtin and "target" in given:
        return f"{label} converts to its built-in voices; pick one under Built-in."
    if not builtin and "target" not in given:
        return "Add the target voice."
    params = run_inputs.get("convert") or {}
    mode = params.get("mode") or "speech"
    if mode not in (caps.get("modes") or []):
        return f"{label} does not convert {mode}."
    if (
        caps.get("style")
        and params.get("style") == "target"
        and mode == "speech"
        and not str(params.get("source_text") or "").strip()
    ):
        return "Type what's said in the recording, or press Transcribe."
    return None


def _apply_builtin_voice(payload, voice: Optional[str], options) -> None:
    """Send a requested built-in speaker as the ``voice`` option when the loaded model lists it
    and the request set none."""
    speakers = next((o.get("values") for o in options or () if o.get("name") == "voice"), None)
    if voice in (speakers or ()) and "voice" not in (payload.audio_options or {}):
        payload.audio_options = {**(payload.audio_options or {}), "voice": voice}


async def _generate_tts_wav(
    text: str,
    payload: ChatCompletionRequest,
    request: Request,
    current_subject: str,
    *,
    speech_api_default_max_tokens: bool = False,
    requested_model: str = _RELOAD_ONLY_MODEL,
    run_inputs: Optional[dict] = None,
    stats_holder: Optional[dict] = None,
    voice: Optional[str] = None,
) -> tuple[bytes, int, str, Optional[str]]:
    """Shared core of the three audio generation routes; a named target is budgeted after preflight."""
    workflow = (run_inputs or {}).get("workflow")
    if workflow == "speak" and (run_inputs or {}).get("audio_inputs"):
        # Speaking in a saved voice is cloning, as _audio_request_problem reads it.
        workflow = "clone"
    # A named target, or a speech model kept beside a chat primary, is budgeted against its own
    # context below; only a primary that will answer is checked before the switch.
    if requested_model == _RELOAD_ONLY_MODEL and await asyncio.to_thread(
        _serves_audio_workflow, workflow or "speak"
    ):
        _raise_if_prompt_leaves_no_speech_budget(text)
    await _maybe_auto_switch_model(
        requested_model,
        request,
        current_subject,
        claim_resident = False,
        require_speech = True,
        require_audio_workflow = workflow,
        speech_budget = (
            None
            if requested_model == _RELOAD_ONLY_MODEL
            else {
                "text": text,
                "instructions": payload.audio_instructions,
                "language": payload.audio_language,
            }
        ),
    )
    if requested_model == _RELOAD_ONLY_MODEL:
        # No model named: a speech model kept beside the chat model answers, as the primary would.
        await _route_to_kept_audio_model(workflow or "speak")
    # Recheck once a context exists: before the restore, nothing loaded passes everything.
    _raise_if_prompt_leaves_no_speech_budget(text)

    # Created before the backend pick so the GGUF lambda can close over it; the registration
    # that arms it is below, once the model name is known.
    _audio_cancel = _audio_run_event()
    prompt_for_budget = text

    # Pick backend - both return (wav_bytes, sample_rate)
    audio_family = None
    model_info: dict = {}
    llama_backend = get_llama_cpp_backend()
    # GGUF TTS holds a llama-server slot with no admission lease; only the direct counter shows it.
    _direct_llama_tts = bool(llama_backend.is_loaded and getattr(llama_backend, "_is_audio", False))
    if _direct_llama_tts:
        # Advertised repo id after an auto-switch load, else a clean public id,
        # never the absolute .gguf path.
        model_name = _llama_public_model_id(llama_backend)
        audio_type = getattr(llama_backend, "_audio_type", None)
        supported_audio_types = _GGUF_TTS_AUDIO_TYPES
        _audio_model_id = getattr(llama_backend, "model_identifier", None) or model_name
        from core.inference.chat_template_helpers import tts_voice_options

        _apply_builtin_voice(payload, voice, tts_voice_options(audio_type))
        gen = lambda: llama_backend.generate_audio_response(
            text = text,
            audio_type = llama_backend._audio_type,
            temperature = payload.temperature,
            top_p = payload.top_p,
            top_k = payload.top_k,
            min_p = payload.min_p,
            max_new_tokens = _tts_max_new_tokens(
                payload,
                prompt_for_budget,
                audio_type = audio_type,
                speech_api_default_max_tokens = speech_api_default_max_tokens,
            ),
            repetition_penalty = payload.repetition_penalty,
            cancel_event = _audio_cancel,
            stats_holder = stats_holder,
            audio_options = payload.audio_options,
        )
    else:
        backend = await asyncio.to_thread(get_inference_backend)
        if not backend.active_model_name:
            raise HTTPException(
                status_code = 400,
                detail = "No model loaded.",
                headers = problem_headers("not_loaded", kind = "audio"),
            )
        model_info = backend.models.get(backend.active_model_name, {})
        # A chat model that speaks (LFM3) reads aloud too; the MLX backend has no TTS mode for it.
        chat_speaks = (
            model_info.get("audio_type") == "audio_vlm"
            and bool(model_info.get("speaks"))
            and not model_info.get("is_mlx")
        )
        if not model_info.get("is_audio") and not chat_speaks:
            raise HTTPException(status_code = 400, detail = "Active model is not an audio model.")
        model_name = _orchestrator_public_model_id(backend)
        audio_type = model_info.get("audio_type")
        audio_family = model_info.get("audio_family")
        supported_audio_types = _TRANSFORMERS_TTS_AUDIO_TYPES | (
            {"audio_vlm"} if chat_speaks else set()
        )
        _apply_builtin_voice(
            payload,
            voice,
            [{"name": "voice", "values": ["female", "male"]}]
            if chat_speaks
            else model_info.get("audio_options"),
        )
        _audio_model_id = getattr(backend, "active_model_name", None) or model_name
        gen = lambda: backend.generate_audio_response(
            text = text,
            temperature = payload.temperature,
            top_p = payload.top_p,
            top_k = payload.top_k,
            min_p = payload.min_p,
            max_new_tokens = _tts_max_new_tokens(
                payload,
                prompt_for_budget,
                audio_type = audio_type,
                speech_api_default_max_tokens = speech_api_default_max_tokens,
            ),
            repetition_penalty = payload.repetition_penalty,
            use_adapter = payload.use_adapter,
            cancel_event = _audio_cancel,
            instructions = payload.audio_instructions,
            language = payload.audio_language,
            seed = payload.seed,
            **({"audio_options": payload.audio_options} if payload.audio_options else {}),
            **{
                key: value
                for key, value in (run_inputs or {}).items()
                if key
                in (
                    "workflow",
                    "audio_inputs",
                    "reference_text",
                    "speed",
                    "convert",
                    "edit",
                    "music",
                    "output_dir",
                )
                and value is not None
            },
            stats_holder = stats_holder,
        )

    if audio_type == "audiocpp_sep":
        raise HTTPException(
            status_code = 400,
            detail = f"{_audio_model_label(model_name)} separates audio into stems. Open Audio, then Separate.",
        )
    if audio_type not in supported_audio_types:
        raise HTTPException(
            status_code = 400,
            detail = f"Active model does not support text-to-speech (audio_type={audio_type or 'unknown'}).",
        )
    _request_problem = _audio_request_problem(
        model_info, model_name, audio_type, payload, run_inputs
    )
    if _request_problem:
        raise HTTPException(status_code = 400, detail = _request_problem)
    _prepare_audio_inputs = (run_inputs or {}).get("prepare_audio_inputs")
    if _prepare_audio_inputs is not None:
        # The gen lambda reads run_inputs when it runs, so the prepared paths reach the worker.
        run_inputs["audio_inputs"] = await asyncio.to_thread(_prepare_audio_inputs, model_info)
    if audio_type == "minimax_music3" and not str(payload.audio_instructions or "").strip():
        raise HTTPException(status_code = 400, detail = _MINIMAX_NEEDS_DESCRIPTION)
    if audio_type == "audiocpp_music" and (run_inputs or {}).get("workflow") != "music":
        _music_request_problem = _audio_cpp_music_request_problem(
            audio_family, text, payload.audio_instructions
        )
        if _music_request_problem:
            raise HTTPException(status_code = 400, detail = _music_request_problem)
    if audio_type in _EXTRA_PROMPT_FIELD_AUDIO_TYPES:
        prompt_for_budget = _native_tts_prompt_for_budget(
            text,
            audio_type,
            payload.audio_instructions,
            payload.audio_language,
        )
        _raise_if_prompt_leaves_no_speech_budget(prompt_for_budget)

    # No claim here: middleware claims on 2xx. Fill recommended sampling and UNSLOTH_SAMPLING_* pins here so TTS gets them; gen lambdas read payload lazily.
    _fill_recommended_sampling_openai(payload, _audio_model_id)

    # TTS holds the model for the whole request, so unregistered a non-forced swap counted zero
    # generations and tore the model down mid-generation. Both GGUF and subprocess paths observe
    # the request event. An /audio/run cancel_id (POST /audio/cancel) is registered for the whole
    # run by _dispatch_audio_run; otherwise the disconnect watcher below is the cancellation source.
    with _TrackedCancel(
        _audio_cancel,
        thread_id = getattr(payload, "thread_id", None),
        model = model_name,
        kind = "audio",
    ):
        # Cancelled while the model was loading: nothing has been generated yet.
        if _audio_cancel.is_set():
            raise HTTPException(status_code = 499, detail = "Audio generation cancelled")
        # Stop in the UI aborts the fetch and nothing more, and this route has no cancel id to
        # address, so without watching the disconnect llama-server kept generating for the rest
        # of the request timeout after the chat had already reported it stopped.
        _audio_watcher = asyncio.create_task(_await_disconnect_then_cancel(request, _audio_cancel))
        try:
            with _direct_llama_request(_direct_llama_tts):
                wav_bytes, sample_rate = await asyncio.to_thread(gen)
        except Exception as e:
            # An idle auto-unload cancels through the backend without setting this route's event.
            if _audio_cancel.is_set() or isinstance(e, AudioGenerationCancelledError):
                raise HTTPException(status_code = 499, detail = "Audio generation cancelled")
            from core.inference.audio_cpp_failures import failure_of

            if (failure := failure_of(e)) is not None:
                logger.warning("Audio generation failed (%s): %s", failure.code, e)
                raise HTTPException(status_code = failure.status, detail = failure.detail())
            # Missing capability, not a failure: no retry helps, and the message
            # carries no path or user input, so send it as written.
            if isinstance(e, AudioBackendUnsupportedError):
                logger.info("Audio generation unsupported on this backend: %s", e.detail)
                raise HTTPException(status_code = 501, detail = e.message)
            if isinstance(e, AudioRuntimeError):
                status_code, detail = audio_runtime_http_error(e)
                logger.warning("Audio generation refused by the runtime: %s", e)
                raise HTTPException(status_code = status_code, detail = detail)
            if audio_type == "minimax_music3" and _MINIMAX_PROMPT_OVERFLOW.fullmatch(str(e)):
                raise HTTPException(status_code = 400, detail = str(e))
            logger.error(f"Audio generation error: {e}", exc_info = True)
            raise HTTPException(status_code = 500, detail = safe_error_detail(e))
        finally:
            await _stop_local_disconnect_cancel_watcher(_audio_watcher)

    return wav_bytes, sample_rate, model_name, audio_type


def _wav_duration_seconds(wav_bytes: bytes, sample_rate: int) -> float:
    """Duration of an in-memory WAV, from its own header when readable."""
    import io
    import wave

    try:
        with wave.open(io.BytesIO(wav_bytes)) as wav:
            rate = wav.getframerate() or sample_rate
            return round(wav.getnframes() / rate, 3) if rate else 0.0
    except Exception:  # noqa: BLE001 - fall back to the 16-bit mono pcm the codecs emit
        payload_bytes = max(0, len(wav_bytes) - 44)
        return round(payload_bytes / (2 * sample_rate), 3) if sample_rate else 0.0


def _persist_tts_clip(
    wav_bytes: bytes,
    sample_rate: int,
    text: str,
    model_name: str,
    audio_type: Optional[str],
    extra_meta: Optional[dict] = None,
    workflow: Optional[str] = None,
    source_wav: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Best-effort gallery save: persistence never fails the request that produced
    the audio. Blocking, so callers run it off the event loop."""
    from core.inference import audio_gallery
    from core.inference.audio_workflows import workflow_for_audio_type

    meta = {
        "prompt": text,
        "model": model_name,
        "audio_type": audio_type or "unknown",
        "workflow": workflow or workflow_for_audio_type(audio_type),
        "sample_rate": sample_rate,
        "duration_s": _wav_duration_seconds(wav_bytes, sample_rate),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta.update({k: v for k, v in (extra_meta or {}).items() if v is not None})
    try:
        if source_wav is not None:
            return audio_gallery.save(wav_bytes, meta, Path(source_wav))
        return audio_gallery.save(wav_bytes, meta)
    except Exception as exc:  # noqa: BLE001 - log and serve the audio anyway
        logger.warning("audio_gallery.persist_failed: %s", exc)
        return None


@studio_router.post("/audio/download-plan", response_model = DiffusionDownloadPlanResponse)
async def audio_download_plan(
    request: LoadRequest, current_subject: str = Depends(get_current_subject)
):
    """Stage native-audio checkpoints and companion codecs through Download Manager."""
    if account_access.managed_account():
        request = request.model_copy(
            update = {"hf_token": account_access.account_hf_token(request.hf_token)}
        )
    if account_access.managed_account():
        await asyncio.to_thread(
            account_access.require_model_access, request.model_path, hf_token = request.hf_token
        )
    from core.inference.native_audio import native_audio_download_plan
    from utils.native_path_leases import redact_native_paths

    try:
        plan = await asyncio.to_thread(
            native_audio_download_plan,
            request.model_path,
            request.hf_token,
        )
        return DiffusionDownloadPlanResponse(**plan)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code = 400, detail = redact_native_paths(str(exc))) from exc
    except Exception as exc:  # noqa: BLE001 - Hub/API failures become a useful picker error
        logger.warning("audio.download_plan_failed: %s", exc)
        raise HTTPException(
            status_code = 502,
            detail = redact_native_paths(
                f"Could not prepare the audio model download: {safe_error_detail(exc)}"
            ),
        ) from exc


@router.post("/audio/generate")
async def generate_audio(
    payload: AudioGenerateRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """Generate audio (TTS) from the latest user message, as base64 WAV.
    Works with both GGUF (llama-server) and Unsloth/transformers backends."""
    import base64

    # Refuse unvoiceable parts as the completion does: _extract_content_parts keeps only text.
    _reject_unsupported_content_parts(payload)
    # Also the field: /chat/completions may already have lifted the part into audio_base64.
    if _messages_have_input_audio(payload.messages) or getattr(payload, "audio_base64", None):
        _raise_unsupported_openai_parameter(
            "messages",
            "Audio input is not supported here; this route speaks the message text.",
        )
    # Now a known tag, so the guard above misses it: the clip would be dropped and only text spoken.
    if _request_has_video(payload):
        _raise_unsupported_openai_parameter(
            "messages",
            "Video input is not supported here; this route speaks the message text.",
        )

    # Extract text from the last user message
    _, chat_messages, _ = await _extract_content_parts_async(payload.messages)
    if not chat_messages:
        raise HTTPException(status_code = 400, detail = "No messages provided.")
    last_user_msg = next((m for m in reversed(chat_messages) if m["role"] == "user"), None)
    if not last_user_msg:
        raise HTTPException(status_code = 400, detail = "No user message found.")
    text = last_user_msg["content"]
    # /chat/completions hands its own request here: no saved voice, and the clip is kept.
    voice_id = payload.voice_id if isinstance(payload, AudioGenerateRequest) else None
    persist = payload.persist if isinstance(payload, AudioGenerateRequest) else True

    run = None
    if voice_id:
        from fastapi.exceptions import RequestValidationError
        from pydantic import ValidationError

        # Built before the monitor opens a row, so a bad request records no failure.
        try:
            run = AudioRunRequest(
                workflow = "speak",
                text = text,
                language = payload.audio_language,
                instructions = payload.audio_instructions,
                inputs = AudioRunInputs(reference = AudioSourceRef(voice_id = voice_id)),
                options = payload.audio_options,
                seed = payload.seed,
                max_tokens = _effective_max_tokens(payload),
            )
        except ValidationError as exc:
            raise RequestValidationError(exc.errors()) from None

    tts_stats: dict = {}
    tts_kwargs = {
        # ``or`` like /v1/audio/speech: an explicitly empty model is accepted by the
        # request model, and without this it stops the hook at its falsey check before
        # the idle-stash restore, failing a request the sibling route serves.
        "requested_model": _switch_model_for_payload(payload) or _RELOAD_ONLY_MODEL,
        "stats_holder": tts_stats,
    }

    async def generate():
        if run is not None:
            return await _speak(run, request, current_subject, persist = persist, **tts_kwargs)
        wav_bytes, sample_rate, model_name, audio_type = await _generate_tts_wav(
            text, payload, request, current_subject, **tts_kwargs
        )
        record = None
        if persist:
            seed = _audio_stats(tts_stats).get("seed")
            meta = {"settings": {"seed": seed}} if seed is not None else None
            record = await asyncio.to_thread(
                _persist_tts_clip, wav_bytes, sample_rate, text, model_name, audio_type, meta
            )
        return record, wav_bytes, sample_rate, model_name

    # Chat completions monitors the turns it hands here, and the chat's read-aloud is no API traffic.
    if getattr(getattr(request, "url", None), "path", "").rstrip("/") != "/v1/audio/generate":
        persisted_clip, wav_bytes, sample_rate, model_name = await generate()
    else:
        async with _monitored_media_request(
            request,
            model = public_model_id(payload.model) or payload.model,
            prompt = text,
            subject = current_subject,
        ) as monitor_id:
            persisted_clip, wav_bytes, sample_rate, model_name = await generate()
            api_monitor.relabel(monitor_id, model_name)
    truncated = bool((tts_stats.get("stats") or {}).get("truncated"))
    stats = _audio_stats(tts_stats)

    audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
    return JSONResponse(
        content = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion.audio",
            "model": model_name,
            "clip_id": persisted_clip.get("id") if persisted_clip else None,
            "seed": stats.get("seed"),
            "ignored_options": list(stats.get("ignored_options") or []),
            "audio": {"data": audio_b64, "format": "wav", "sample_rate": sample_rate},
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": text,
                    },
                    "finish_reason": "length" if truncated else "stop",
                }
            ],
        }
    )


def _audio_source_error(exc) -> HTTPException:
    return HTTPException(status_code = exc.status, detail = exc.detail)


def _v1_url(request: Request, url: str) -> str:
    """A Studio file URL on the mount the client called, so a /v1 client needs only that base URL."""
    prefix = "/api/inference/"
    if request.url.path.startswith("/v1/") and url.startswith(prefix):
        return "/v1/" + url[len(prefix) :]
    return url


CONVERT_EXPIRED_DETAIL = {
    "source": "This recording expired. Add it again.",
    "target": "This target voice expired. Add it again.",
}


def _convert_role_error(exc, role: str):
    from core.inference.audio_inputs import AudioInputError
    if exc.status == 404 and exc.detail == "This reference expired. Add it again.":
        return AudioInputError(404, CONVERT_EXPIRED_DETAIL[role])
    return exc


def _audio_stats(holder: dict) -> dict[str, Any]:
    stats = holder.get("stats")
    return stats if isinstance(stats, dict) else {}


def _audio_run_settings(
    body: AudioRunRequest,
    reference_text_used: bool,
    seed: Optional[int] = None,
) -> dict[str, Any]:
    """The run's recipe for history: scalar options only, and the seed the run used."""
    options = {
        str(name): value
        for name, value in (body.options or {}).items()
        if isinstance(value, (bool, int, float)) or (isinstance(value, str) and len(value) <= 4000)
    }
    return {
        "language": body.language,
        "instructions": body.instructions,
        "options": options,
        "reference_text_used": reference_text_used,
        "speed": body.speed,
        "seed": seed,
    }


def _audio_edit_settings(body: AudioRunRequest) -> dict[str, Any]:
    """An edit's recipe for history; never a file or server path."""
    from core.inference import audio_edit

    edit = body.edit.model_dump(exclude_none = True) if body.edit is not None else {}
    settings: dict[str, Any] = {
        "mode": edit.get("mode", "words"),
        "changes": audio_edit.change_count(edit),
        "original_text": (body.inputs.reference_text or "").strip() or None,
        "options": _audio_run_settings(body, False)["options"],
    }
    if edit.get("mode") == "delivery":
        for name in ("speed", "pitch_steps"):
            if edit.get(name) is not None:
                settings[name] = edit[name]
    return settings


def _audio_run_clip(record: dict[str, Any], role: str = "output") -> dict[str, Any]:
    return {
        "role": role,
        **{k: record[k] for k in ("id", "url", "sample_rate", "duration_s", "workflow")},
        "seed": (record.get("settings") or {}).get("seed"),
        "voice_id": record.get("voice_id"),
        "source_clip_id": record.get("source_clip_id"),
    }


def _audio_run_response(
    record: Optional[dict[str, Any]],
    wav_bytes: bytes,
    sample_rate: int,
    model_name: str,
    sources: list[dict[str, Any]] = (),
    stats: Optional[dict] = None,
) -> AudioRunResponse:
    """The clips a run made; the WAV inline when history could not keep it."""
    import base64

    ignored = list((stats or {}).get("ignored_options") or [])
    if record is None:
        audio = {"data": base64.b64encode(wav_bytes).decode("ascii"), "sample_rate": sample_rate}
        audio["seed"] = (stats or {}).get("seed")
        return AudioRunResponse(
            clips = list(sources), model = model_name, audio = audio, ignored_options = ignored
        )
    return AudioRunResponse(
        clips = [_audio_run_clip(record), *sources], model = model_name, ignored_options = ignored
    )


async def _run_audio_edit(
    body: AudioRunRequest, request: Request, current_subject: str
) -> AudioRunResponse:
    """Edit speech on a recording from the caller's account, prepared as 24 kHz mono. Over 30 s is
    refused, never cut; an uploaded recording is kept in history as the run's source."""
    from core.inference import audio_edit, audio_inputs

    if any(
        name in body.model_fields_set and getattr(body, name) not in (None, False, 1)
        for name in _MUSIC_ONLY_FIELDS
        if name != "edit"
    ):
        raise HTTPException(
            status_code = 400,
            detail = "A music mode, lyrics and variations apply to Music only.",
        )
    source_ref = body.inputs.source
    if source_ref is None:
        raise HTTPException(status_code = 400, detail = "Add a recording to edit.")
    if source_ref.voice_id:
        raise HTTPException(status_code = 400, detail = "Pick a recording or a history clip to edit.")
    ref = source_ref.model_dump(exclude_none = True)
    limit = audio_edit.EDIT_SOURCE_MAX_SECONDS + 0.05

    def prepare():
        source = audio_inputs.resolve_source(ref)
        seconds = audio_edit.wav_seconds(source.path)
        if seconds is not None and seconds > limit:
            raise audio_inputs.AudioInputError(400, audio_edit.TOO_LONG)
        path = audio_inputs.prepared_path(source, audio_inputs.REFERENCE_RATE)
        if seconds is None and (audio_edit.wav_seconds(path) or 0.0) > limit:
            raise audio_inputs.AudioInputError(400, audio_edit.TOO_LONG)
        return source, path

    try:
        source, source_path = await asyncio.to_thread(prepare)
    except audio_inputs.AudioInputError as exc:
        raise _audio_source_error(exc) from None
    reference_text = (body.inputs.reference_text or "").strip() or None
    edit = body.edit.model_dump(exclude_none = True) if body.edit is not None else {}
    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": body.text}],
        max_tokens = body.max_tokens,
        audio_options = body.options,
        seed = body.seed,
    )
    stats: dict = {}
    wav_bytes, sample_rate, model_name, audio_type = await _generate_tts_wav(
        body.text,
        payload,
        request,
        current_subject,
        run_inputs = {
            "workflow": "edit",
            "audio_inputs": {"source": str(source_path)},
            "reference_text": reference_text,
            "edit": edit,
            # For the request check; the worker gets the text as the prompt.
            "text": body.text,
        },
        requested_model = body.model or _RELOAD_ONLY_MODEL,
        stats_holder = stats,
    )

    def keep() -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
        # Under the cancel cleanup's lock, so a cancelled Edit of the same recording cannot remove
        # the source between this run picking it and saving the output that plays it.
        with _EDIT_SOURCE_LOCK:
            kept = None
            try:
                created = _AUDIO_RUN_CREATED.get()
                kept = audio_edit.save_source_clip(source, source_path, reference_text, created)
            except Exception as exc:  # noqa: BLE001 - the edit is served even when its source is not kept
                logger.warning("audio_edit.source_save_failed: %s", exc)
            if kept is not None:
                source_clip_id = kept["id"]
            else:
                source_clip_id = source.id if source.kind == "clip" else None
            extra_meta: dict[str, Any] = {
                "role": "output",
                "source_clip_id": source_clip_id,
                "reference_name": source.name,
                "settings": _audio_edit_settings(body),
            }
            output = _persist_tts_clip(
                wav_bytes, sample_rate, body.text, model_name, audio_type, extra_meta, "edit"
            )
            return kept, output

    source_record, record = await asyncio.to_thread(keep)
    sources = [_audio_run_clip(source_record, "source")] if source_record is not None else []
    return _audio_run_response(
        record, wav_bytes, sample_rate, model_name, sources, _audio_stats(stats)
    )


_REPAINT_BEYOND_END_S = 30.0
_MUSIC_ONLY_FIELDS = ("mode", "lyrics", "instrumental", "duration_s", "variations", "edit")
_MUSIC_MODE_NAMES = {"song": "songs", "sfx": "sound effects", "edit": "edits"}


def _audio_music_unavailable(label: str) -> str:
    return f"{label} does not work in the Music studio. Load an audio.cpp music model."


def _music_mode_rules(rules: Optional[dict], mode: Optional[str]) -> Optional[dict]:
    for entry in (rules or {}).get("modes") or []:
        if isinstance(entry, dict) and entry.get("id") == mode:
            return entry
    return None


def _audio_music_body_problem(
    body: AudioRunRequest, rules: Optional[dict], label: str
) -> Optional[str]:
    """User-facing reason the loaded model cannot run this request, else None."""
    if body.inputs.reference or body.inputs.emotion or body.inputs.reference_text:
        return "Music takes a clip to edit, not a voice reference. Remove the reference."
    if not rules:
        return _audio_music_unavailable(label)
    mode = _music_mode_rules(rules, body.mode)
    if mode is None:
        return f"{label} does not make {_MUSIC_MODE_NAMES.get(body.mode, body.mode)}."
    text = body.text.strip()
    if body.mode != "edit":
        if body.edit is not None or body.inputs.source is not None:
            return "A source clip and edit settings apply to Edit only."
        variations = mode.get("variations")
        if body.variations > 1 and not variations:
            return f"{label} makes one take at a time. Set variations to 1."
        if variations and body.variations > int(variations.get("max") or 1):
            return f"{label} makes at most {variations.get('max')} variations at a time."
        if body.mode == "sfx":
            return None if text else "Describe the sound to make."
        lyrics = (body.lyrics or "").strip()
        if body.instrumental and mode.get("instrumental") == "never":
            return f"{label} always sings. Turn off Instrumental and add lyrics."
        if mode.get("lyrics") == "required" and not lyrics:
            return f"{label} needs lyrics."
        if mode.get("description") == "required" and not text:
            return f"{label} needs a description of the music."
        if not text and not lyrics:
            return "Describe the music or add lyrics."
        return None
    if body.variations > 1:
        return "An edit makes one take at a time. Set variations to 1."
    source = body.inputs.source
    if source is None:
        return "Add a clip to edit."
    if source.voice_id:
        return "Edit an upload or a clip from history. Saved voices cannot be edited."
    edit = body.edit
    if edit is None:
        return "Choose what to do to the clip."
    if edit.action not in (mode.get("actions") or []):
        return f"{label} cannot {edit.action} a clip."
    if edit.action in ("repaint", "inpaint") and not edit.ranges:
        return "Select the part of the clip to change."
    if edit.action in ("extend", "cover", "continue", "restyle") and edit.ranges:
        return f"{edit.action.capitalize()} changes the whole clip; clear the selected parts."
    if len(edit.ranges) > int(mode.get("max_ranges") or 0):
        return f"{label} changes at most {mode.get('max_ranges')} part(s) of a clip at a time."
    if edit.action == "extend" and not edit.extend_s:
        return "Choose how many seconds to add."
    if not text:
        return "Describe the change."
    return None


def _audio_music_source_problem(
    body: AudioRunRequest, rules: dict, source_s: float, song_max: float
) -> Optional[str]:
    mode = _music_mode_rules(rules, "edit") or {}
    max_source = float(mode.get("max_source_s") or 240.0)
    if source_s > max_source + 0.05:
        return f"Edit clips up to {_music_length_words(max_source)}. Trim it first."
    edit = body.edit
    for r in edit.ranges:
        if r.start_s >= source_s:
            return "A selected part starts after the clip ends. Select inside the clip."
        if edit.action == "repaint" and r.end_s > song_max:
            return f"A repaint can reach at most {_music_length_words(song_max)} into the song."
        # The page draws at most this much tail past the clip; extend covers longer additions.
        if edit.action == "repaint" and r.end_s > source_s + _REPAINT_BEYOND_END_S + 0.05:
            return f"A repaint can reach at most {_REPAINT_BEYOND_END_S:g} s past the end."
    if edit.action == "extend" and source_s + float(edit.extend_s or 0) > song_max + 0.05:
        return f"The extended clip would pass {_music_length_words(song_max)}. Add fewer seconds."
    return None


def _music_length_words(seconds: float) -> str:
    if seconds >= 60 and float(seconds) % 60 == 0:
        minutes = int(seconds // 60)
        return f"{minutes} minute{'s' if minutes != 1 else ''}"
    return f"{seconds:g} s"


def _audio_music_settings(
    body: AudioRunRequest,
    duration_s: Optional[float],
    seed: Optional[int],
    variation: Optional[int],
    song: Optional[dict] = None,
) -> dict[str, Any]:
    """Scalars only: never a file or server path. Records what ran: an always-instrumental model
    is instrumental and takes no lyrics, whatever the request said."""
    instrumental = lyrics = None
    if body.mode == "song":
        how = (song or {}).get("instrumental")
        instrumental = how == "always" or (body.instrumental and how != "never")
        if (song or {}).get("lyrics") != "unused":
            lyrics = body.lyrics
    settings = _audio_run_settings(body, False)
    settings.update(
        {
            "mode": body.mode,
            "variation": variation,
            "seed": seed,
            "duration_s": duration_s,
            "instrumental": instrumental,
            "lyrics": lyrics,
        }
    )
    if body.edit is not None:
        settings["edit"] = {
            "action": body.edit.action,
            "ranges": [{"start_s": r.start_s, "end_s": r.end_s} for r in body.edit.ranges],
            "strength": body.edit.strength,
            "extend_s": body.edit.extend_s,
        }
    return settings


def _read_music_outputs(run_dir: Path) -> list[tuple[bytes, int, Optional[int]]]:
    """A listed file outside ``run_dir`` is never read."""
    from core.inference.audio_task_outputs import wav_header

    try:
        manifest = json.loads((run_dir / "outputs.json").read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return []
    root = run_dir.resolve()
    outputs: list[tuple[bytes, int, Optional[int]]] = []
    for entry in manifest if isinstance(manifest, list) else []:
        if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
            continue
        path = (run_dir / entry["file"]).resolve()
        if path.parent != root or not path.is_file():
            logger.warning("audio.music: ignoring an output outside the run folder")
            continue
        data = path.read_bytes()
        try:
            rate = wav_header(data)[0]
        except Exception:  # noqa: BLE001 - not a WAV
            continue
        seed = entry.get("seed")
        outputs.append((data, rate, seed if isinstance(seed, int) else None))
    return outputs


def _clamp_note(
    applied: dict[str, Any], warnings: list[str], asked: Optional[float], used: float
) -> None:
    """Report the music length used, with a warning when it differs from the one asked for."""
    applied["duration_s"] = used
    if asked is not None and used != asked:
        warnings.append(f"duration_s {asked:g} clamped to {used:g}")


def _resident_audio_workflows() -> list[str]:
    """The Audio page workflows the model in this context serves (the primary, or a routed kept slot)."""
    from core.inference.audio_workflows import status_audio_workflows

    llama = get_llama_cpp_backend()
    if (
        getattr(llama, "is_loaded", False)
        and getattr(llama, "_is_audio", False)
        and getattr(llama, "_audio_type", None) in _GGUF_TTS_AUDIO_TYPES
    ):
        return status_audio_workflows(True, llama._audio_type)
    backend = _peek_inference_backend()
    active = getattr(backend, "active_model_name", None)
    info = (backend.models.get(active) or {}) if active else {}
    workflows = (
        list(info.get("audio_workflows") or status_audio_workflows(True, info.get("audio_type")))
        if info.get("is_audio")
        else []
    )
    # The music route reads audio_music, so it decides music, as it does there.
    return (
        [*workflows, "music"] if info.get("audio_music") and "music" not in workflows else workflows
    )


# Workflows a model must name to serve; any other speech model can try the rest (the route checks).
_DEDICATED_AUDIO_WORKFLOWS = frozenset({"music", "separate", "transcribe"})


def _serves_audio_workflow(workflow: str) -> bool:
    workflows = _resident_audio_workflows()
    if workflow in _DEDICATED_AUDIO_WORKFLOWS:
        return workflow in workflows
    return any(w not in _DEDICATED_AUDIO_WORKFLOWS for w in workflows)


async def _route_to_kept_audio_model(workflow: str) -> None:
    """An omitted model means the loaded one for ``workflow``, which may be kept beside the chat model."""
    if routed_slot.get() is not None or await asyncio.to_thread(_serves_audio_workflow, workflow):
        return
    kept = await asyncio.to_thread(
        lambda: [
            s
            for s in model_slots.visible()
            if model_slots.in_slot(s, lambda: _serves_audio_workflow(workflow))
        ]
    )
    # Several: which one is not ours to guess; the caller names it.
    if len(kept) == 1 and model_slots.reserve(kept[0]):
        routed_slot.set(kept[0])
        kept[0].last_used = time.monotonic()


async def _run_music_workflow(
    body: AudioRunRequest, request: Request, current_subject: str
) -> AudioRunResponse:
    import base64
    import shutil

    from core.inference import audio_inputs
    from core.inference.audio_cpp_models import MUSIC_SPECS
    from core.inference.audio_cpp_music import frames_for, timeout_seconds

    await _maybe_auto_switch_model(
        body.model or _RELOAD_ONLY_MODEL,
        request,
        current_subject,
        claim_resident = False,
        require_speech = True,
        require_audio_workflow = "music",
    )
    if not body.model:
        await _route_to_kept_audio_model("music")
    backend = await asyncio.to_thread(get_inference_backend)
    if not backend.active_model_name:
        raise HTTPException(
            status_code = 400,
            detail = "Load a music model first.",
            headers = problem_headers("not_loaded", kind = "audio"),
        )
    model_info = backend.models.get(backend.active_model_name, {}) or {}
    label = _audio_model_label(_orchestrator_public_model_id(backend))
    rules = model_info.get("audio_music")
    problem = _audio_music_body_problem(body, rules, label)
    if problem:
        raise HTTPException(status_code = 400, detail = problem)
    family = model_info.get("audio_family")
    song = _music_mode_rules(rules, "song") or {}
    song_max = float((song.get("duration") or {}).get("max") or 240.0)

    run_dir = audio_inputs.inputs_dir() / "runs" / uuid.uuid4().hex
    try:
        source_path = None
        source = None
        seconds: Optional[float] = None
        applied: dict[str, Any] = {}
        warnings: list[str] = []
        if body.mode == "edit":
            spec = MUSIC_SPECS.get(str(family or ""))
            rate = spec.edit_rate if spec is not None else None
            if not rate:
                raise HTTPException(status_code = 400, detail = f"{label} cannot edit a clip.")
            try:
                source = await asyncio.to_thread(
                    audio_inputs.resolve_source, body.inputs.source.model_dump(exclude_none = True)
                )
                source_s = float(
                    (await asyncio.to_thread(audio_inputs.wav_info, source.path))["duration_s"]
                )
                problem = _audio_music_source_problem(body, rules, source_s, song_max)
                if problem:
                    raise HTTPException(status_code = 400, detail = problem)
                source_path = await asyncio.to_thread(
                    audio_inputs.prepared_path, source, rate, None, True
                )
            except audio_inputs.AudioInputError as exc:
                raise _audio_source_error(exc) from None
            work_s = source_s + float(body.edit.extend_s or 0.0)
            # A repaint range past the end pads the source out to it.
            work_s = max([work_s, *(r.end_s for r in body.edit.ranges)])
            if body.edit.action == "continue" and body.duration_s:
                seconds = min(song_max, float(body.duration_s))
                _clamp_note(applied, warnings, body.duration_s, seconds)
                work_s = max(work_s, seconds)
        else:
            mode = _music_mode_rules(rules, body.mode) or {}
            bounds = mode.get("duration") or {}
            low = float(bounds.get("min") or 1.0)
            high = float(bounds.get("max") or 240.0)
            wanted = body.duration_s if body.duration_s is not None else bounds.get("default")
            seconds = max(low, min(high, float(wanted if wanted is not None else low)))
            spec = MUSIC_SPECS.get(str(family or ""))
            if spec is not None and spec.self_ending_s:
                # The model ends the song itself and is sent no length.
                if body.duration_s is not None:
                    warnings.append(f"duration_s ignored: {label} sets its own length")
            else:
                _clamp_note(applied, warnings, body.duration_s, seconds)
            work_s = seconds
        variations = body.variations if body.mode != "edit" else 1
        music = {
            "mode": body.mode,
            "text": body.text,
            "lyrics": body.lyrics,
            "instrumental": body.instrumental,
            "duration_s": seconds,
            "variations": variations,
            # 0-based: the backend seeds take n with seed + n.
            "take": body.take - 1 if body.take else None,
            "edit": body.edit.model_dump() if body.edit is not None else None,
            "timeout_s": timeout_seconds(
                family, work_s, variations, model_info.get("audio_cpp_backend")
            ),
        }
        run_dir.mkdir(parents = True, exist_ok = True)
        payload = ChatCompletionRequest(
            messages = [{"role": "user", "content": body.text or body.lyrics or ""}],
            # Only scales the orchestrator's deadline.
            max_tokens = max(1, min(8192, frames_for(work_s, variations))),
            audio_options = body.options,
            seed = body.seed,
        )
        stats: dict = {}
        wav_bytes, sample_rate, model_name, audio_type = await _generate_tts_wav(
            body.text,
            payload,
            request,
            current_subject,
            run_inputs = {
                "workflow": "music",
                "audio_inputs": {"source": str(source_path)} if source_path else None,
                "music": music,
                "output_dir": str(run_dir),
            },
            stats_holder = stats,
        )
        outputs = await asyncio.to_thread(_read_music_outputs, run_dir)
    finally:
        await asyncio.to_thread(shutil.rmtree, run_dir, ignore_errors = True)
    if not outputs:
        outputs = [(wav_bytes, sample_rate, _audio_stats(stats).get("seed", body.seed))]
    ignored = list(_audio_stats(stats).get("ignored_options") or [])
    many = len(outputs) > 1 or body.take is not None
    group_id = body.group_id or (uuid.uuid4().hex if len(outputs) > 1 else None)
    role = "edit" if body.mode == "edit" else ("variation" if many else "output")
    prompt = body.text.strip() or " ".join((body.lyrics or "").split())[:200]
    clips = []
    for index, (wav, rate, seed) in enumerate(outputs):
        extra_meta: dict[str, Any] = {
            "role": role,
            "group_id": group_id,
            "settings": _audio_music_settings(
                body, seconds, seed, (body.take or index + 1) if many else None, song
            ),
        }
        if source is not None:
            extra_meta["reference_name"] = source.name
            if source.kind == "clip":
                extra_meta["source_clip_id"] = source.id
        record = await asyncio.to_thread(
            _persist_tts_clip, wav, rate, prompt, model_name, audio_type, extra_meta, "music"
        )
        if record is None:
            if not clips:
                return AudioRunResponse(
                    clips = [],
                    model = model_name,
                    audio = {
                        "data": base64.b64encode(wav).decode("ascii"),
                        "format": "wav",
                        "sample_rate": rate,
                        "seed": seed,
                    },
                    ignored_options = ignored,
                    applied = applied,
                    warnings = warnings,
                )
            continue
        clips.append(
            {
                "id": record["id"],
                "role": role,
                "url": record["url"],
                "sample_rate": record["sample_rate"],
                "duration_s": record["duration_s"],
                "workflow": record["workflow"],
                "seed": seed,
                "source_clip_id": record.get("source_clip_id"),
            }
        )
    return AudioRunResponse(
        clips = clips,
        group_id = group_id,
        model = model_name,
        ignored_options = ignored,
        applied = applied,
        warnings = warnings,
    )


async def _run_audio_convert(
    body: AudioRunRequest, request: Request, current_subject: str
) -> AudioRunResponse:
    from core.inference import audio_inputs
    from core.inference.audio_cpp_convert import (
        CONVERT_SOURCE_MAX_SECONDS,
        CONVERT_TARGET_MAX_SECONDS,
    )

    if any(
        name in body.model_fields_set and getattr(body, name) not in (None, False, 1)
        for name in _MUSIC_ONLY_FIELDS
    ):
        raise HTTPException(
            status_code = 400,
            detail = "A music mode, lyrics, variations and edits apply to Music only.",
        )
    params = body.convert.model_dump()
    refs = {"source": body.inputs.source, "target": body.inputs.target}
    if refs["source"] is None:
        raise HTTPException(status_code = 400, detail = "Add the recording to convert.")
    resolved: dict[str, Any] = {}
    for role, ref in refs.items():
        if ref is None:
            continue
        try:
            resolved[role] = await asyncio.to_thread(
                audio_inputs.resolve_source, ref.model_dump(exclude_none = True)
            )
        except audio_inputs.AudioInputError as exc:
            # Names the side so the page marks only the card that expired.
            raise _audio_source_error(_convert_role_error(exc, role)) from None
    source, target = resolved["source"], resolved.get("target")
    max_seconds = {"source": CONVERT_SOURCE_MAX_SECONDS, "target": CONVERT_TARGET_MAX_SECONDS}
    seen: dict[str, Any] = {}

    def _prepare(model_info: dict) -> dict[str, str]:
        seen["model_info"] = model_info
        rules = model_info.get("audio_convert_rules") or {}
        try:
            seen["paths"] = {
                role: str(
                    audio_inputs.prepared_path(
                        item,
                        int(rules.get(f"{role}_rate") or 16000),
                        max_seconds = max_seconds[role],
                    )
                )
                for role, item in resolved.items()
            }
        except audio_inputs.AudioInputError as exc:
            raise _audio_source_error(exc) from None
        return seen["paths"]

    source_text = (body.inputs.source_text or "").strip() or None
    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": source.name}],
        audio_options = body.options,
        seed = body.seed,
    )
    stats: dict = {}
    wav_bytes, sample_rate, model_name, audio_type = await _generate_tts_wav(
        source.name,
        payload,
        request,
        current_subject,
        run_inputs = {
            "workflow": "convert",
            "audio_inputs": None,
            "convert": {**params, "source_text": source_text},
            "convert_inputs": tuple(resolved),
            "prepare_audio_inputs": _prepare,
        },
        requested_model = body.model or _RELOAD_ONLY_MODEL,
        stats_holder = stats,
    )
    builtin = None
    if target is not None:
        target_name = target.name
    else:
        voices = ((seen.get("model_info") or {}).get("audio_convert") or {}).get("builtin_voices")
        voices = voices or [{"id": params.get("voice"), "label": "Built-in"}]
        voice = next((v for v in voices if v.get("id") == params.get("voice")), voices[0])
        builtin, target_name = voice.get("id"), voice.get("label") or voice.get("id")
    extra_meta: dict[str, Any] = {
        "role": "output",
        "source_name": source.name,
        "reference_name": target_name,
        "target_builtin": builtin,
        "settings": {
            **{key: params.get(key) for key in ("mode", "pitch", "pitch_auto", "style")},
            "options": _audio_run_settings(body, False)["options"],
        },
    }
    if source.kind == "clip":
        extra_meta["source_clip_id"] = source.id
    elif source.kind == "input":
        extra_meta["source_input_id"] = source.id
    if target is not None:
        key = {"voice": "voice_id", "clip": "target_clip_id", "input": "target_input_id"}
        if target.kind in key:
            extra_meta[key[target.kind]] = target.id
    record = await asyncio.to_thread(
        _persist_tts_clip,
        wav_bytes,
        sample_rate,
        f"{source.name} → {target_name}",
        model_name,
        audio_type,
        extra_meta,
        "convert",
        # An upload expires within a day; a history clip does not.
        (seen.get("paths") or {}).get("source") if source.kind == "input" else None,
    )
    return _audio_run_response(
        record, wav_bytes, sample_rate, model_name, stats = _audio_stats(stats)
    )


@router.post("/audio/run", response_model = AudioRunResponse)
async def run_audio_workflow(
    body: AudioRunRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """Run one Audio page workflow (Clone, Speak in a saved voice, Edit, Convert, Music or
    Separate); clips go to history. Audio is named by id and resolved here in the caller's account;
    the worker gets a prepared copy's path, never bytes."""
    if not request.url.path.startswith("/v1/"):
        return await _dispatch_audio_run(body, request, current_subject)
    # Only API runs are monitored, like /v1/audio/speech; the Audio page's are not.
    async with _monitored_media_request(
        request,
        model = public_model_id(body.model) or body.model,
        prompt = body.text or body.workflow,
        subject = current_subject,
    ) as monitor_id:
        response = await _dispatch_audio_run(body, request, current_subject)
        api_monitor.relabel(monitor_id, response.model)
    for clip in response.clips:
        clip.url = _v1_url(request, clip.url)
    return response


# The /audio/run cancel_id, read where the run registers its cancel event.
_AUDIO_RUN_CANCEL_ID: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "audio_run_cancel_id", default = None
)


# The event that run's cancel_id sets. It is registered before any model switch, so a cancel sent
# while a cold model loads (often longer than the 30 s a stashed cancel is kept) still stops it.
_AUDIO_RUN_CANCEL: "contextvars.ContextVar[Optional[threading.Event]]" = contextvars.ContextVar(
    "audio_run_cancel", default = None
)


# Clips a run saved that its response lists as reused sources, so a cancel can remove them too.
_AUDIO_RUN_CREATED: "contextvars.ContextVar[Optional[list[str]]]" = contextvars.ContextVar(
    "audio_run_created", default = None
)


def _audio_run_cancel_key() -> Optional[tuple[str, str]]:
    # Namespaced, so a chat cancel_id can never stop an audio run.
    cancel_id = _AUDIO_RUN_CANCEL_ID.get()
    return ("audio", cancel_id) if cancel_id else None


def _audio_run_event() -> threading.Event:
    """The current /audio/run's cancel event, or a fresh one outside a run."""
    return _AUDIO_RUN_CANCEL.get() or threading.Event()


async def _dispatch_audio_run(
    body: AudioRunRequest, request: Request, current_subject: str
) -> AudioRunResponse:
    if body.cancel_id:
        # One cancel_id names one run: a second run under a live id would be stopped by the same
        # cancel. Nothing awaits between this check and the registration below.
        with _CANCEL_LOCK:
            busy = bool(_CANCEL_REGISTRY.get(_account_cancel_key(("audio", body.cancel_id))))
        if busy:
            raise HTTPException(
                status_code = 409, detail = "Another audio run is using this cancel_id."
            )
    from core.inference.generation_ticket import bind_generation_cancel

    token = _AUDIO_RUN_CANCEL_ID.set(body.cancel_id)
    cancel = threading.Event()
    # A chat tools call that is stopped stops this run too.
    bind_generation_cancel(cancel)
    event_token = _AUDIO_RUN_CANCEL.set(cancel)
    created: list[str] = []
    created_token = _AUDIO_RUN_CREATED.set(created)
    try:
        # Registry only: each stage records itself as a generation once a model is loaded.
        with _TrackedCancel(cancel, _audio_run_cancel_key(), track_run = False):
            response = await _dispatch_audio_workflow(body, request, current_subject)
        # Unregistered now, so a later cancel finds nothing to stop. One that arrived while the
        # clips were being saved still wins: the clips this run made are removed (a source clip
        # it reused stays) and the run answers 499, as a cancel during generation would.
        if cancel.is_set():
            made = [clip.id for clip in response.clips if clip.role != "source"]
            await asyncio.to_thread(_discard_audio_clips, made, created)
            raise HTTPException(status_code = 499, detail = "Audio generation cancelled")
        return response
    finally:
        _AUDIO_RUN_CREATED.reset(created_token)
        _AUDIO_RUN_CANCEL.reset(event_token)
        _AUDIO_RUN_CANCEL_ID.reset(token)


# Held while an Edit picks or saves its source and saves its output, and while a cancel removes clips.
_EDIT_SOURCE_LOCK = threading.Lock()


def _discard_audio_clips(outputs: list[str], sources: list[str]) -> None:
    """Remove a cancelled run's outputs, then the sources it saved unless another clip, such as a
    concurrent Edit of the same recording, now plays them."""
    from core.inference import audio_gallery

    def remove(clip_id: str, cascade: bool = True) -> None:
        try:
            audio_gallery.delete(clip_id, cascade = cascade)
        except Exception as exc:  # noqa: BLE001 - remove the rest even if one delete fails
            logger.warning("audio_run.cancel_cleanup_failed: %s", exc)

    with _EDIT_SOURCE_LOCK:
        # No cascade: a reused source an earlier run kept is not this run's to remove.
        for clip_id in outputs:
            remove(clip_id, cascade = False)
        in_use = (
            audio_gallery._sources_in_use(audio_gallery.gallery_dir(), set()) if sources else ()
        )
        for clip_id in sources:
            if clip_id not in in_use:
                remove(clip_id)


async def _dispatch_audio_workflow(
    body: AudioRunRequest, request: Request, current_subject: str
) -> AudioRunResponse:
    if body.provider_id:
        return await _speak_on_connection(body, request)
    if body.workflow == "separate":
        return await _run_separation(body, request, current_subject)
    if body.workflow == "convert":
        return await _run_audio_convert(body, request, current_subject)
    if body.workflow == "edit":
        return await _run_audio_edit(body, request, current_subject)
    if body.workflow == "music":
        return await _run_music_workflow(body, request, current_subject)
    music_fields = sorted(
        name
        for name in _MUSIC_ONLY_FIELDS
        if name in body.model_fields_set and getattr(body, name) not in (None, False, 1)
    )
    if music_fields or body.inputs.source is not None:
        raise HTTPException(
            status_code = 400,
            detail = "A music mode, lyrics, variations, a source clip and edits apply to Music only.",
        )
    stats: dict = {}
    record, wav_bytes, sample_rate, model_name = await _speak(
        body,
        request,
        current_subject,
        requested_model = body.model or _RELOAD_ONLY_MODEL,
        stats_holder = stats,
    )
    return _audio_run_response(record, wav_bytes, sample_rate, model_name, [], _audio_stats(stats))


async def _speak(
    body: AudioRunRequest,
    request: Request,
    current_subject: str,
    *,
    persist: bool = True,
    **tts_kwargs,
) -> tuple[Optional[dict[str, Any]], bytes, int, str]:
    """Clone, or Speak in a saved voice, and keep the clip in history unless ``persist`` is off;
    shared by /audio/run, /audio/speech and /audio/generate. ``(record, wav_bytes, sample_rate,
    model_name)``."""
    from core.inference import audio_inputs

    if body.workflow == "clone" and body.inputs.reference is None:
        raise HTTPException(status_code = 400, detail = "Add a reference clip to clone.")
    prepared = {}
    try:
        for role in ("reference", "emotion"):
            ref = getattr(body.inputs, role)
            if ref is not None:
                prepared[role] = await asyncio.to_thread(
                    audio_inputs.prepare_reference, ref.model_dump(exclude_none = True)
                )
    except audio_inputs.AudioInputError as exc:
        raise _audio_source_error(exc) from None
    paths = {role: str(path) for role, (_source, path) in prepared.items()}
    reference_source = prepared["reference"][0] if "reference" in prepared else None
    reference_text = (body.inputs.reference_text or "").strip() or None
    # An omitted transcript falls back to the saved voice's; a sent blank one was cleared on purpose.
    if (
        body.inputs.reference_text is None
        and reference_source is not None
        and reference_source.kind == "voice"
    ):
        from core.inference import audio_voices
        voice = await asyncio.to_thread(audio_voices.get, reference_source.id)
        reference_text = ((voice or {}).get("transcript") or "").strip() or None

    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": body.text}],
        max_tokens = body.max_tokens,
        audio_instructions = body.instructions,
        audio_language = body.language,
        audio_options = body.options,
        seed = body.seed,
    )
    stats = tts_kwargs.setdefault("stats_holder", {})
    wav_bytes, sample_rate, model_name, audio_type = await _generate_tts_wav(
        body.text,
        payload,
        request,
        current_subject,
        run_inputs = {
            "workflow": body.workflow,
            "audio_inputs": paths or None,
            "reference_text": reference_text,
            "speed": body.speed,
        },
        **tts_kwargs,
    )
    if not persist:
        return None, wav_bytes, sample_rate, model_name
    extra_meta: dict[str, Any] = {
        "role": "output",
        "settings": _audio_run_settings(
            body, reference_text is not None, _audio_stats(stats).get("seed")
        ),
    }
    if reference_source is not None:
        extra_meta["reference_name"] = reference_source.name
        if reference_source.kind == "clip":
            extra_meta["source_clip_id"] = reference_source.id
        elif reference_source.kind == "voice":
            extra_meta["voice_id"] = reference_source.id
    record = await asyncio.to_thread(
        _persist_tts_clip,
        wav_bytes,
        sample_rate,
        body.text,
        model_name,
        audio_type,
        extra_meta,
        body.workflow,
    )
    return record, wav_bytes, sample_rate, model_name


# Stems in the order the Separate page lists them; ids a runtime adds follow in its own order.
_STEM_ORDER = ("vocals", "drums", "bass", "guitar", "piano", "other", "instrumental")
_SEPARATE_MAX_SECONDS = 600.0
_SEPARATE_RATE = 44100


def _separation_options(body: AudioRunRequest, family: Optional[str], label: str) -> Optional[dict]:
    """The run's separation options, checked against what the loaded family takes."""
    from core.inference.audio_cpp_models import FAMILIES

    options = body.options or {}
    if not options:
        return None
    policy = FAMILIES.get(family or "")
    if policy is None or policy.separation is None or not policy.separation.overlap_option:
        raise HTTPException(status_code = 400, detail = f"{label} has no separation options.")
    for name in options:
        if name != "num_overlap":
            raise HTTPException(status_code = 400, detail = f"Unknown option '{name}'.")
    value = options["num_overlap"]
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 8:
        raise HTTPException(
            status_code = 400, detail = "num_overlap must be a whole number from 1 to 8."
        )
    return {"num_overlap": value}


def _clock(seconds: float) -> str:
    whole = int(math.ceil(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


def _probe_audio_with_av(path) -> Optional[tuple[int, float]]:
    """``(channels, seconds)`` of the first audio stream, through FFmpeg; None if unreadable."""
    try:
        import av

        from core.inference.audio_inputs import _av_open
        with _av_open(av, str(path)) as container:
            stream = container.streams.audio[0]
            if stream.duration is not None and stream.time_base is not None:
                seconds = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                seconds = container.duration / 1_000_000
            else:
                return None
            return int(stream.channels), seconds
    except Exception:  # noqa: BLE001 - any failure reads as an unreadable track
        return None


def _prepare_separation_source(ref: dict[str, Any]):
    """``(source, prepared 44.1 kHz path)``, after the 10-minute cap; stereo stays stereo."""
    import wave

    from core.inference import audio_inputs

    source = audio_inputs.resolve_source(ref)
    try:
        with wave.open(str(source.path), "rb") as wav:
            channels = wav.getnchannels()
            seconds = wav.getnframes() / wav.getframerate()
    except Exception:  # noqa: BLE001 - e.g. a float stem from history, which wave cannot open
        probed = _probe_audio_with_av(source.path)
        if probed is None:
            raise audio_inputs.AudioInputError(400, "This track could not be read. Add it again.")
        channels, seconds = probed
    if seconds > _SEPARATE_MAX_SECONDS:
        raise HTTPException(
            status_code = 400,
            detail = "Separate tracks up to 10 minutes long. This one is "
            f"{_clock(seconds)}. Pick a shorter track.",
        )
    return source, audio_inputs.prepared_path(source, _SEPARATE_RATE, stereo = channels == 2)


def _stem_rank(ids: list[str]):
    runtime = {stem_id: index for index, stem_id in enumerate(ids)}
    return lambda stem_id: (
        _STEM_ORDER.index(stem_id) if stem_id in _STEM_ORDER else len(_STEM_ORDER),
        runtime[stem_id],
    )


def _checked_stems(outputs: Any, staging: Path) -> list[dict]:
    """The worker's stems, each a WAV inside ``staging``, in display order; 502 otherwise."""
    if not isinstance(outputs, list) or not outputs:
        raise HTTPException(status_code = 502, detail = NO_STEMS)
    root = staging.resolve()
    stems = []
    for output in outputs:
        try:
            path = Path(str(output["path"])).resolve()
            path.relative_to(root)
            with open(path, "rb") as f:
                riff = f.read(4) == b"RIFF"
            stem = {
                "id": str(output["id"]),
                "path": path,
                "sample_rate": int(output["sample_rate"]),
                "duration_s": float(output["duration_s"]),
            }
        except (KeyError, TypeError, ValueError, OSError):
            riff = False
        if not riff:
            logger.warning("audio.separate: the worker returned an unusable stem")
            raise HTTPException(status_code = 502, detail = NO_STEMS)
        stems.append(stem)
    rank = _stem_rank([stem["id"] for stem in stems])
    return sorted(stems, key = lambda stem: rank(stem["id"]))


def _save_stems(stems: list[dict], base_meta: dict[str, Any]) -> list[dict]:
    """Save every stem to history under one group, all or none, then prune once."""
    from core.inference import audio_gallery

    records: list[dict] = []
    try:
        for stem in stems:
            meta = {
                **base_meta,
                "sample_rate": stem["sample_rate"],
                "duration_s": stem["duration_s"],
                "role": stem["id"],
            }
            records.append(audio_gallery.save_file(stem["path"], meta, prune = False))
    except Exception:
        for record in records:
            audio_gallery.delete(record["id"])
        raise
    audio_gallery._prune_to_cap()
    return records


async def _run_separation(
    body: AudioRunRequest, request: Request, current_subject: str
) -> AudioRunResponse:
    """Split a track into stems saved as one history group; worker paths are checked to stay in
    the account's gallery and never reach the client."""
    from core.inference import audio_gallery, audio_inputs

    if body.text is not None:
        raise HTTPException(status_code = 400, detail = "Separate takes no text.")
    if any(
        name in body.model_fields_set and getattr(body, name) not in (None, False, 1)
        for name in _MUSIC_ONLY_FIELDS
    ):
        raise HTTPException(
            status_code = 400,
            detail = "A music mode, lyrics, variations and edits apply to Music only.",
        )
    inputs = body.inputs
    if inputs.reference is not None or inputs.emotion is not None or inputs.reference_text:
        raise HTTPException(status_code = 400, detail = "Separate takes only a track.")
    source_ref = inputs.source
    if source_ref is None:
        raise HTTPException(status_code = 400, detail = "Add a track to separate.")
    if source_ref.voice_id:
        raise HTTPException(status_code = 400, detail = "Pick a track to separate, not a saved voice.")
    await _maybe_auto_switch_model(
        body.model or _RELOAD_ONLY_MODEL,
        request,
        current_subject,
        claim_resident = False,
        require_audio_workflow = "separate",
    )
    if not body.model:
        await _route_to_kept_audio_model("separate")
    backend = await asyncio.to_thread(get_inference_backend)
    model_info = (
        backend.models.get(backend.active_model_name, {}) if backend.active_model_name else {}
    )
    if "separate" not in (model_info.get("audio_workflows") or []):
        raise HTTPException(status_code = 400, detail = "Load a model that can separate audio.")
    model_name = _orchestrator_public_model_id(backend)
    options = _separation_options(
        body, model_info.get("audio_family"), _audio_model_label(model_name)
    )
    ref = source_ref.model_dump(exclude_none = True)
    try:
        source, prepared = await asyncio.to_thread(_prepare_separation_source, ref)
    except audio_inputs.AudioInputError as exc:
        if exc.status == 404 and source_ref.input_id:
            raise HTTPException(status_code = 404, detail = "This track expired. Add it again.")
        raise _audio_source_error(exc) from None

    staging = await asyncio.to_thread(
        lambda: audio_gallery.gallery_dir() / f".separate-{uuid.uuid4().hex}"
    )
    try:
        await asyncio.to_thread(staging.mkdir, parents = True)
        cancel = _audio_run_event()
        with _TrackedCancel(cancel, model = model_name, kind = "audio"):
            if cancel.is_set():
                raise HTTPException(status_code = 499, detail = "Audio generation cancelled")
            watcher = asyncio.create_task(_await_disconnect_then_cancel(request, cancel))
            try:
                outputs = await asyncio.to_thread(
                    backend.separate_audio_response, str(prepared), str(staging), options, cancel
                )
            except Exception as e:
                if cancel.is_set() or isinstance(e, AudioGenerationCancelledError):
                    raise HTTPException(status_code = 499, detail = "Audio generation cancelled")
                if isinstance(e, AudioBackendUnsupportedError):
                    raise HTTPException(status_code = 501, detail = e.message)
                from core.inference.audio_cpp_failures import failure_of

                if (failure := failure_of(e)) is not None:
                    logger.warning("Audio separation failed: %s", failure.code)
                    raise HTTPException(status_code = failure.status, detail = failure.detail())
                if isinstance(e, AudioRuntimeError):
                    status_code, detail = audio_runtime_http_error(e)
                    logger.warning("Audio separation refused by the runtime: %s", e)
                    raise HTTPException(status_code = status_code, detail = detail)
                logger.error(f"Audio separation error: {e}", exc_info = True)
                raise HTTPException(status_code = 500, detail = safe_error_detail(e))
            finally:
                await _stop_local_disconnect_cancel_watcher(watcher)
        stems = _checked_stems(outputs, staging)
        group_id = uuid.uuid4().hex
        base_meta: dict[str, Any] = {
            "prompt": source.name,
            "model": model_name,
            "audio_type": "audiocpp_sep",
            "workflow": "separate",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "group_id": group_id,
            "settings": {
                "stems": [stem["id"] for stem in stems],
                "num_overlap": (options or {}).get("num_overlap"),
            },
        }
        if source.kind == "clip":
            base_meta["source_clip_id"] = source.id
        try:
            records = await asyncio.to_thread(_save_stems, stems, base_meta)
        except Exception as exc:  # noqa: BLE001 - every stem of the group was rolled back
            logger.warning("audio_gallery.separate_save_failed: %s", exc)
            reason = sanitize_runtime_detail(str(exc)) or "unknown error"
            raise HTTPException(
                status_code = 500, detail = f"Could not save the stems to history: {reason}"
            )
    finally:
        await asyncio.to_thread(shutil.rmtree, staging, True)
    return AudioRunResponse(
        clips = [
            {
                "id": record["id"],
                "role": record["role"],
                "url": record["url"],
                "sample_rate": record["sample_rate"],
                "duration_s": record["duration_s"],
                "workflow": record["workflow"],
                "source_clip_id": record.get("source_clip_id"),
            }
            for record in records
        ],
        group_id = group_id,
        model = model_name,
    )


def _refuse_decision_connection(provider_type: Optional[str], api_type: Optional[str]) -> None:
    if answers_decisions_only(provider_type, api_type):
        raise HTTPException(
            status_code = 400,
            detail = "This connection answers decisions only. Use it from Settings > API > Decision API.",
        )


async def _external_tts_speech(body: AudioSpeechRequest, request: Request) -> Response:
    """Proxy CreateSpeech to a saved connection, so read-aloud skips the local model slot."""
    provider_id = (body.provider_id or "").strip()
    external_model = (body.model or "").strip()
    external_voice = body.voice.strip() if isinstance(body.voice, str) else ""
    if not provider_id:
        raise HTTPException(status_code = 400, detail = "provider_id cannot be empty.")
    if not external_model:
        raise HTTPException(
            status_code = 400, detail = "model is required when using an external TTS connection."
        )
    if not external_voice:
        raise HTTPException(
            status_code = 400, detail = "voice is required when using an external TTS connection."
        )

    config = await asyncio.to_thread(providers_db.get_provider, provider_id)
    if config is None:
        raise HTTPException(status_code = 404, detail = f"Provider config not found: {provider_id}")
    account_access.require_connection_model_allowed(config, external_model)
    _refuse_decision_connection(config["provider_type"], config.get("api_type"))
    if not config["is_enabled"]:
        raise HTTPException(
            status_code = 400, detail = f"Provider '{config['display_name']}' is disabled."
        )
    base_url = config["base_url"] or get_base_url(config["provider_type"])
    if not base_url:
        raise HTTPException(status_code = 400, detail = "The connection has no base URL.")
    # Validate the destination before decrypting the key: a refused target sees no credential.
    try:
        base_url = validate_provider_base_url(base_url)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    async with provider_config_guard(
        provider_id, shared_by_owner = bool(config.get("shared_by_owner"))
    ):
        current = await asyncio.to_thread(providers_db.get_provider, provider_id)
        routing_fields = ("provider_type", "base_url", "is_enabled")
        if current is None or any(
            current.get(field) != config.get(field) for field in routing_fields
        ):
            raise HTTPException(
                status_code = 409,
                detail = "Provider changed while the request was starting; retry.",
            )
        account_access.require_connection_model_allowed(current, external_model)
        if body.encrypted_api_key and body.provider_base_url != current.get("base_url"):
            # A concurrent same-id edit may have replaced the endpoint; never attach the captured key.
            raise HTTPException(
                status_code = 409,
                detail = "Provider changed while the request was starting; retry.",
            )
        api_key = await asyncio.to_thread(
            resolve_provider_api_key_or_400,
            provider_id,
            body.encrypted_api_key,
            allow_saved_key = not _request_has_api_key(request),
            prefer_saved_key = True,
        )
        # Another process may edit the provider; final row check prevents old URL + new key.
        latest = await asyncio.to_thread(providers_db.get_provider, provider_id)
        if latest is None or any(
            latest.get(field) != current.get(field) for field in routing_fields
        ):
            raise HTTPException(
                status_code = 409,
                detail = "Provider changed while the request was starting; retry.",
            )
    client = ExternalProviderClient(
        provider_type = config["provider_type"],
        base_url = base_url,
        api_key = api_key,
        **_saved_extra_headers_kwarg(current, request),
    )
    # FastAPI does not cancel non-streaming handlers on disconnect; paid synthesis would continue.
    speech_task = asyncio.create_task(
        client.create_speech(
            text = body.input,
            model = external_model,
            voice = external_voice,
            response_format = (body.response_format or "wav").strip().lower(),
            speed = body.speed,
            instructions = body.instructions,
        )
    )
    disconnect_watcher = asyncio.create_task(
        _await_disconnect_then_cancel_task(request, speech_task)
    )
    try:
        audio_bytes, media_type = await speech_task
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code = 502,
            detail = (
                f"TTS endpoint returned HTTP {exc.response.status_code}: {exc.response.text[:300]}"
            ),
        )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code = 502, detail = f"Could not reach the TTS endpoint: {exc}")
    finally:
        await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
    return Response(content = audio_bytes, media_type = media_type)


async def _speak_on_connection(body: AudioRunRequest, request: Request) -> AudioRunResponse:
    import wave

    if (
        body.workflow != "speak"
        or body.inputs != AudioRunInputs()
        or body.language
        or body.options
        or body.seed is not None
        or body.max_tokens is not None
        or any(
            name in body.model_fields_set and getattr(body, name) not in (None, False, 1)
            for name in _MUSIC_ONLY_FIELDS
        )
    ):
        raise HTTPException(
            status_code = 400,
            detail = "A saved connection only speaks text, in a voice, with instructions and speed.",
        )
    speech = await _external_tts_speech(
        AudioSpeechRequest(
            input = body.text,
            model = body.model,
            voice = body.voice,
            speed = body.speed,
            instructions = body.instructions,
            provider_id = body.provider_id,
        ),
        request,
    )
    try:
        with wave.open(io.BytesIO(speech.body)) as wav:
            params = wav.getparams()
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError):
        raise HTTPException(
            status_code = 502, detail = "The TTS endpoint did not return WAV audio."
        ) from None
    # OpenAI streams WAV with 0xFFFFFFFF sizes; rewrite the header from the frames received.
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams(params._replace(nframes = 0))
        wav.writeframes(frames)
    wav_bytes, sample_rate = out.getvalue(), params.framerate
    settings = {"voice": body.voice, "instructions": body.instructions, "speed": body.speed}
    record = await asyncio.to_thread(
        _persist_tts_clip,
        wav_bytes,
        sample_rate,
        body.text,
        body.model,
        "connection",
        {"settings": settings},
        "speak",
    )
    return _audio_run_response(record, wav_bytes, sample_rate, body.model)


# openai-compatible speech api: the router's dual mount also answers /v1/audio/speech
@router.post("/audio/speech")
async def openai_audio_speech(
    body: AudioSpeechRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
) -> Response:
    """OpenAI-compatible text-to-speech (POST /v1/audio/speech).

    With ``provider_id`` the request is proxied. Otherwise an omitted ``model`` serves the
    resident model. A named downloaded local model is loaded when auto-switch is on; when
    it is off, the shared switch guard rejects a different recognized local model.
    A saved voice (``voice``) or ``reference`` clones; history keeps the clip as WAV."""
    fmt = (body.response_format or "wav").strip().lower()
    # Neither path streams, a saved connection included.
    if body.stream_format == "sse":
        _raise_unsupported_openai_parameter(
            "stream_format", "stream_format 'sse' is not supported. Use 'audio'."
        )
    if body.provider_id:
        if fmt != "wav":
            raise HTTPException(
                status_code = 400,
                detail = (
                    f"Unsupported response_format '{body.response_format}' for an external "
                    "TTS connection. Only 'wav' is supported."
                ),
            )
        # Untrack before any await so slow external speech can't block local swaps or idle timers.
        from core.inference.llama_keepwarm import untrack_current_request

        untrack_current_request(request.scope)
        # Saved TTS connections are media traffic: keep them monitored, closing rows on failure or cancel.
        async with _monitored_media_request(
            request,
            model = public_model_id(body.model) or body.model,
            prompt = body.input,
            subject = current_subject,
        ):
            return await _external_tts_speech(body, request)
    from core.inference import audio_inputs, audio_voices

    formats = await asyncio.to_thread(audio_inputs.speech_formats)
    if fmt not in formats:
        _raise_unsupported_openai_parameter(
            "response_format",
            f"Unsupported response_format '{body.response_format}'. Use {', '.join(formats)}.",
        )
    voice = body.voice
    voice_id = voice.id if isinstance(voice, AudioSpeechVoice) else None
    if isinstance(voice, str) and await asyncio.to_thread(audio_voices.get, voice):
        voice_id = voice
    if voice_id and body.reference is not None:
        _raise_unsupported_openai_parameter(
            "reference", "Send a saved voice or a reference, not both."
        )
    run = None
    if voice_id or body.reference is not None:
        from fastapi.exceptions import RequestValidationError
        from pydantic import ValidationError
        try:
            run = AudioRunRequest(
                workflow = "speak" if voice_id else "clone",
                text = body.input,
                language = body.language,
                instructions = body.instructions,
                inputs = AudioRunInputs(
                    reference = body.reference or AudioSourceRef(voice_id = voice_id),
                    reference_text = body.reference_text,
                ),
                options = body.audio_options,
                speed = body.speed,
                seed = body.seed,
                max_tokens = body.max_new_tokens or AUDIO_GENERATION_MAX_TOKENS,
            )
        except ValidationError as exc:
            raise RequestValidationError(exc.errors()) from None
    # Caps the speech ceiling to context left after the prompt, since max_seq_length=0 loads at
    # 2048.
    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": body.input}],
        max_tokens = body.max_new_tokens or AUDIO_GENERATION_MAX_TOKENS,
        audio_instructions = body.instructions,
        audio_language = body.language,
        audio_options = (
            {"speed": body.speed, **(body.audio_options or {})}
            if body.speed is not None
            else body.audio_options
        ),
        seed = body.seed,
    )
    # Redact up front: a failure before relabel would leave a host path on a tunneled row.
    async with _monitored_media_request(
        request,
        model = public_model_id(body.model) or body.model,
        prompt = body.input,
        subject = current_subject,
    ) as monitor_id:
        tts_kwargs = {
            "speech_api_default_max_tokens": body.max_new_tokens is None,
            "requested_model": body.model or _RELOAD_ONLY_MODEL,
        }
        if run is not None:
            _, wav_bytes, sample_rate, model_name = await _speak(
                run, request, current_subject, **tts_kwargs
            )
        else:
            wav_bytes, sample_rate, model_name, audio_type = await _generate_tts_wav(
                body.input,
                payload,
                request,
                current_subject,
                voice = voice if isinstance(voice, str) else None,
                **tts_kwargs,
            )
            await asyncio.to_thread(
                _persist_tts_clip, wav_bytes, sample_rate, body.input, model_name, audio_type
            )
        api_monitor.relabel(monitor_id, model_name)
    if fmt == "wav":
        return Response(content = wav_bytes, media_type = "audio/wav")
    content, media_type = await asyncio.to_thread(audio_inputs.encode_wav, wav_bytes, fmt)
    return Response(content = content, media_type = media_type)


async def _external_stt_transcription(
    *,
    provider_id: str,
    raw: bytes,
    filename: str,
    content_type: str,
    model: Optional[str],
    language: Optional[str],
    response_format: str,
    encrypted_api_key: Optional[str],
    request: Request,
    timestamp_granularities: Optional[list[str]] = None,
    prompt: Optional[str] = None,
) -> Response:
    provider_id = provider_id.strip()
    if not provider_id:
        raise HTTPException(status_code = 400, detail = "provider_id cannot be empty.")
    if not raw:
        raise HTTPException(status_code = 400, detail = "Audio is empty.")
    if len(raw) > _MAX_AUDIO_RAW_BYTES:
        raise HTTPException(status_code = 413, detail = "Audio is too large.")
    external_model = (model or "").strip()
    if not external_model:
        raise HTTPException(
            status_code = 400,
            detail = "model is required when using an external STT connection.",
        )

    config = await asyncio.to_thread(providers_db.get_provider, provider_id)
    if config is None:
        raise HTTPException(status_code = 404, detail = f"Provider config not found: {provider_id}")
    account_access.require_connection_model_allowed(config, external_model)
    _refuse_decision_connection(config["provider_type"], config.get("api_type"))
    if not config["is_enabled"]:
        raise HTTPException(
            status_code = 400,
            detail = f"Provider '{config['display_name']}' is disabled.",
        )
    base_url = config["base_url"] or get_base_url(config["provider_type"])
    if not base_url:
        raise HTTPException(status_code = 400, detail = "The connection has no base URL.")
    try:
        base_url = validate_provider_base_url(base_url)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None

    async with provider_config_guard(
        provider_id, shared_by_owner = bool(config.get("shared_by_owner"))
    ):
        current = await asyncio.to_thread(providers_db.get_provider, provider_id)
        routing_fields = ("provider_type", "base_url", "is_enabled")
        if current is None or any(
            current.get(field) != config.get(field) for field in routing_fields
        ):
            raise HTTPException(
                status_code = 409,
                detail = "Provider changed while the request was starting; retry.",
            )
        account_access.require_connection_model_allowed(current, external_model)
        api_key = await asyncio.to_thread(
            resolve_provider_api_key_or_400,
            provider_id,
            encrypted_api_key,
            allow_saved_key = not _request_has_api_key(request),
        )

    client = ExternalProviderClient(
        provider_type = config["provider_type"],
        base_url = base_url,
        api_key = api_key,
        **_saved_extra_headers_kwarg(current, request),
    )
    transcription_task = asyncio.create_task(
        client.create_transcription(
            audio = raw,
            filename = filename,
            content_type = content_type,
            model = external_model,
            language = language,
            response_format = response_format,
            timestamp_granularities = timestamp_granularities,
            **({"prompt": prompt} if prompt else {}),
        )
    )
    disconnect_watcher = asyncio.create_task(
        _await_disconnect_then_cancel_task(request, transcription_task)
    )
    try:
        body, media_type = await transcription_task
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:300] if exc.response is not None else str(exc)
        raise HTTPException(
            status_code = 502,
            detail = (
                f"STT endpoint returned HTTP {exc.response.status_code}: {detail}"
                if exc.response is not None
                else f"STT endpoint rejected the request: {detail}"
            ),
        ) from exc
    except httpx.HTTPError as exc:
        raise log_and_http_error(
            exc,
            502,
            "Could not reach the STT endpoint.",
            event = "external_stt.transport_error",
            log = logger,
        ) from exc
    finally:
        await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
    return Response(content = body, media_type = media_type)


# openai-compatible transcription api, dual-mounted like /audio/speech; runs on the stt sidecar, not the main gpu slot
@router.post("/audio/transcriptions")
async def openai_audio_transcriptions(
    request: Request,
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    response_format: str = Form("json"),
    provider_id: Optional[str] = Form(None),
    encrypted_api_key: Optional[str] = Form(None),
    timestamp_granularities: Optional[list[str]] = Form(None, alias = "timestamp_granularities[]"),
    device: Optional[Literal["auto", "cpu", "gpu"]] = Form(None),
    current_subject: str = Depends(get_current_subject),
):
    """OpenAI-compatible speech-to-text (POST /v1/audio/transcriptions).

    With ``provider_id`` set, the request is proxied to that saved connection.
    Otherwise ``model`` maps to a sidecar model id, with ``whisper-1`` or nothing
    selecting the default. ``response_format`` supports ``json``, ``text`` and
    ``verbose_json``; an audio.cpp model also gives segments, words (``timestamp_granularities``)
    and ``diarized_json``. Optional ``device`` (``auto``/``cpu``/``gpu``) places a cold
    load; when omitted, Voice Settings "Load into" / ``UNSLOTH_AUDIO_DEVICE`` apply (#15280)."""
    fmt = (response_format or "json").strip().lower()
    if fmt not in ("json", "text", "verbose_json", "diarized_json"):
        raise HTTPException(
            status_code = 400,
            detail = (
                f"Unsupported response_format '{response_format}'. "
                "Use 'json', 'text', 'verbose_json' or 'diarized_json'."
            ),
        )
    # Bounded read: an unbounded read materializes the whole upload in memory before the size check; one byte past the limit rejects it.
    raw = await file.read(_MAX_AUDIO_RAW_BYTES + 1)
    if isinstance(provider_id, str):
        # Proxied path opens the same monitor row, or a saved STT connection is invisible; label is kept for life, so it stays path-free.
        _requested = (model or "").strip()
        async with _monitored_media_request(
            request,
            model = public_model_id(_requested) or _requested,
            prompt = file.filename or "audio",
            subject = current_subject,
        ) as monitor_id:
            response = await _external_stt_transcription(
                provider_id = provider_id,
                raw = raw,
                filename = file.filename or "audio",
                content_type = file.content_type or "application/octet-stream",
                model = model,
                language = language,
                response_format = fmt,
                timestamp_granularities = timestamp_granularities,
                encrypted_api_key = encrypted_api_key,
                request = request,
            )
            api_monitor.set_reply(monitor_id, _external_transcript_preview(response))
        return response
    from core.inference import audio_inputs, stt_capabilities, stt_details

    # openai's whisper-1 placeholder means the default transcription model, not a sidecar id
    sidecar_model = None if model in (None, "", "whisper-1") else model
    engine = _stt_engine_for_model(sidecar_model)
    # isinstance because a direct call passes the raw Form default.
    granularities = timestamp_granularities if isinstance(timestamp_granularities, list) else []
    if granularities and fmt != "verbose_json":
        # OpenAI's contract; also spares an aligner download whose timings would be dropped.
        _raise_unsupported_openai_parameter(
            "timestamp_granularities",
            "timestamp_granularities needs response_format 'verbose_json'.",
        )
    has_language = isinstance(language, str) and language.strip()
    serving_engine = _resolve_serving_stt_engine(engine)
    timed = serving_engine == "audiocpp" and (
        fmt in ("verbose_json", "diarized_json") or bool(granularities)
    )
    if timed or fmt == "diarized_json":
        caps = await asyncio.to_thread(
            stt_capabilities.capabilities_for, sidecar_model, serving_engine
        )
        _refuse_stt_caps(
            caps, timestamps = timed and bool(granularities), speakers = fmt == "diarized_json"
        )
    if timed:
        # The prepared copy is read in place, past the sidecar's own size check.
        if len(raw) > _MAX_AUDIO_RAW_BYTES:
            raise HTTPException(status_code = 413, detail = "Audio is too large.")
    elif fmt == "verbose_json" and not has_language:
        # The sidecar detects no language, so verbose_json with auto-detect is refused rather than
        # guessed.
        raise HTTPException(
            status_code = 501,
            detail = (
                "verbose_json reports the language of the audio and the local STT engine "
                "does not detect one. Send the 'language' parameter, or use response_format "
                "'json' or 'text'."
            ),
        )
    elif granularities:
        # Accepting the parameter and returning neither words nor segments would look like
        # the audio simply had none. Only audio.cpp models report timings.
        raise HTTPException(
            status_code = 400,
            detail = (
                "timestamp_granularities is not supported by the local STT engine. "
                "Use a saved STT connection with provider_id for word or segment timings."
            ),
        )
    # The relabel below only lands on success; a sidecar failure would otherwise strand the
    # raw client string, which may be a host path, on the terminal row.
    _opening_label = sidecar_model or "whisper-1"
    async with _monitored_media_request(
        request,
        model = public_model_id(_opening_label) or _opening_label,
        prompt = file.filename or "audio",
        subject = current_subject,
    ) as monitor_id:
        path = None
        try:
            if timed:
                rate = stt_details.FIXED_SPAN_RATES.get(caps["family"], 16000)
                try:
                    path = await asyncio.to_thread(_prepared_upload, raw, rate)
                except audio_inputs.AudioInputError as exc:
                    raise _audio_source_error(exc) from None
            result = await _transcribe_audio_result(
                raw,
                sidecar_model,
                language,
                fast = False,
                engine = engine,
                request = request,
                device = device,
                source_path = path,
                timestamps = bool(granularities),
            )
        finally:
            if path is not None:
                await asyncio.to_thread(path.unlink, True)
        text = str(result.get("text", ""))
        # Required by OpenAI's schema: a null fails validation inside the official clients.
        detected = str(result.get("language") or (language if has_language else "")).strip()
        if fmt == "verbose_json" and not detected:
            raise HTTPException(
                status_code = 501,
                detail = "This model did not report the language of the audio. Send the "
                "'language' parameter, or use response_format 'json' or 'text'.",
            )
        # Same path-free treatment the image route gives its label: sidecar ids are
        # curated or owner/model today, but the row goes out over the tunnel.
        _served_model = str(result.get("model") or "")
        api_monitor.relabel(monitor_id, public_model_id(_served_model) or _served_model)
        api_monitor.set_reply(monitor_id, text)

    if fmt == "text":
        return PlainTextResponse(content = text)
    _duration = result.get("duration")
    # Unlike the language, this is not a guess: duration is None only for a clip that decoded
    # to no samples, and that clip really is zero seconds.
    duration = float(_duration) if isinstance(_duration, (int, float)) else 0.0
    segments = result.get("segments") or []
    if fmt == "diarized_json":
        labels = {s["id"]: s["label"] for s in result.get("speakers") or ()}
        return JSONResponse(
            content = {
                "task": "transcribe",
                "duration": duration,
                "text": text,
                "segments": [
                    {
                        "type": "transcript.text.segment",
                        "id": f"seg_{index}",
                        "start": s["start"],
                        "end": s["end"],
                        "text": s["text"],
                        "speaker": labels.get(s.get("speaker"), s.get("speaker") or ""),
                    }
                    for index, s in enumerate(segments)
                ],
            }
        )
    if fmt == "verbose_json":
        content = {"task": "transcribe", "language": detected, "duration": duration, "text": text}
        if segments:
            content["segments"] = [
                {
                    "id": index,
                    "seek": 0,
                    "start": s["start"],
                    "end": s["end"],
                    "text": s["text"],
                    "tokens": [],
                    "temperature": 0.0,
                    "avg_logprob": 0.0,
                    "compression_ratio": 0.0,
                    "no_speech_prob": 0.0,
                }
                for index, s in enumerate(segments)
            ]
        if "word" in granularities and result.get("words"):
            content["words"] = [
                {"word": w["word"], "start": w["start"], "end": w["end"]} for w in result["words"]
            ]
        return JSONResponse(content = content)
    return JSONResponse(content = {"text": text})


@router.post("/audio/translations")
async def openai_audio_translations(
    request: Request,
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    response_format: str = Form("json"),
    provider_id: Optional[str] = Form(None),
    device: Optional[Literal["auto", "cpu", "gpu"]] = Form(None),
    current_subject: str = Depends(get_current_subject),
):
    """OpenAI-compatible speech translation to English (POST /v1/audio/translations).

    Runs on the local Whisper sidecar; ``whisper-1`` or nothing selects the default model.
    ``response_format`` supports ``json``, ``text`` and ``verbose_json``. ``prompt`` and
    ``temperature`` are accepted and ignored. Optional ``device`` (``auto``/``cpu``/``gpu``)
    matches Voice Settings "Load into" on a cold load (#15280)."""
    fmt = (response_format or "json").strip().lower()
    if fmt not in ("json", "text", "verbose_json"):
        _raise_unsupported_openai_parameter(
            "response_format",
            f"Unsupported response_format '{response_format}'. Use 'json', 'text' or 'verbose_json'.",
        )
    if isinstance(provider_id, str):
        _raise_unsupported_openai_parameter(
            "provider_id",
            "Translations run on a local Whisper model; provider_id is not supported.",
        )
    from core.inference.stt_sidecar import can_translate

    sidecar_model = None if model in (None, "", "whisper-1") else model
    # mtmd / audio.cpp engines and turbo checkpoints would just transcribe.
    if _stt_engine_for_model(sidecar_model) is not None or not await asyncio.to_thread(
        can_translate, sidecar_model
    ):
        raise HTTPException(
            status_code = 400,
            detail = openai_error_body(
                f"'{model}' cannot translate. Use a multilingual Whisper model such as 'small'.",
                status = 400,
                code = "invalid_value",
                param = "model",
            ),
        )
    raw = await file.read(_MAX_AUDIO_RAW_BYTES + 1)
    _opening_label = sidecar_model or "whisper-1"
    async with _monitored_media_request(
        request,
        model = public_model_id(_opening_label) or _opening_label,
        prompt = file.filename or "audio",
        subject = current_subject,
    ) as monitor_id:
        result = await _transcribe_audio_result(
            raw,
            sidecar_model,
            None,
            fast = False,
            request = request,
            device = device,
            translate = True,
        )
        text = str(result.get("text", ""))
        _served_model = str(result.get("model") or "")
        api_monitor.relabel(monitor_id, public_model_id(_served_model) or _served_model)
        api_monitor.set_reply(monitor_id, text)
    if fmt == "text":
        return PlainTextResponse(content = text)
    if fmt == "verbose_json":
        duration = result.get("duration")
        return JSONResponse(
            content = {
                "task": "translate",
                "language": "english",
                "duration": float(duration) if isinstance(duration, (int, float)) else 0.0,
                "text": text,
            }
        )
    return JSONResponse(content = {"text": text})
