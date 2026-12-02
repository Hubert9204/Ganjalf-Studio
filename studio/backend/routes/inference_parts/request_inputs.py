# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# What a request carries, checked before a switch: the target model's vision, audio, image and context limits, attached and replayed images, and the per-request switch scope keys.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.

_DISABLE_OPENAI_AUTO_SWITCH_SCOPE_KEY = "_unsloth_disable_openai_auto_switch"
# Routes a named model to the slot already serving it but never loads one (scheduled runs).
LOADED_MODELS_ONLY_SCOPE_KEY = "_unsloth_loaded_models_only"
# Sentinel a raw-body endpoint passes when the request omits ``model``: it must
# only restore an idle-freed model, never run the resolver (so a downloaded GGUF
# literally named "default" can't be swapped to). The NUL keeps it off any index.
_RELOAD_ONLY_MODEL = "\x00reload-only"
# One cold scan is worth paying to avoid answering a named model with another,
# bounded so a pathological install cannot hang the request behind it.
_COLD_INDEX_WAIT_S = 10.0


def _switch_model_for_payload(payload) -> str:
    # Pydantic fills omitted model with 'default'; only an explicitly set model may switch.
    return payload.model if "model" in payload.model_fields_set else _RELOAD_ONLY_MODEL


def _target_is_vision(
    load_path: str,
    gguf_variant: Optional[str] = None,
    need_image: bool = True,
    gguf_companion_roots: tuple[str, ...] = (),
) -> bool:
    # GGUF vision = companion mmproj (filesystem check); audio asks with need_image False.
    # hf_token is passed even though unused here: capability probes must always thread it.
    from utils.models.model_config import is_vision_model
    try:
        if is_ollama_manifest_ref(load_path):
            from hub.services.models.ollama import ollama_model_ref_files
            from utils.models.gguf_metadata import mmproj_accepts_image

            _, projector = ollama_model_ref_files(load_path)
            return projector is not None and (not need_image or mmproj_accepts_image(projector))
        # Deliberately unguarded: resolver yields local paths, so no hub call happens.
        return bool(
            is_vision_model(
                load_path,
                hf_token = account_access.ambient_hf_token(),
                gguf_variant = gguf_variant,
                require_image = need_image,
                gguf_companion_roots = gguf_companion_roots or None,
            )
        )
    except Exception as exc:
        # Detection failure: don't block the swap, let the load decide.
        logger.debug("auto-switch: vision probe failed for %s: %s", load_path, exc)
        return True


def _target_accepts_audio_input(load_path: str) -> bool:
    """Read offline from tokenizer special tokens; a detection failure must not block the swap."""
    from utils.models.model_config import detect_audio_type, is_audio_input_type
    try:
        return is_audio_input_type(
            detect_audio_type(
                load_path,
                hf_token = account_access.ambient_hf_token(),
                local_files_only = True,
            )
        )
    except Exception as exc:
        logger.debug("auto-switch: audio probe failed for %s: %s", load_path, exc)
        return True


def _names_video_token(config) -> bool:
    if not isinstance(config, dict):
        return False
    return any(
        (key in ("video_token_id", "video_token_index") and value is not None)
        or _names_video_token(value)
        for key, value in config.items()
    )


def _target_accepts_video_input(load_path: str) -> bool:
    """Whether an MLX target's config names a video placeholder token; a config that cannot
    be read is left to the load."""
    from utils.hardware import DeviceType, get_device

    if get_device() != DeviceType.MLX:
        return False
    from core.inference.mlx_inference import _mlx_vlm_decodes_video

    if not _mlx_vlm_decodes_video():
        return False
    try:
        config = json.loads(
            (Path(load_path).expanduser() / "config.json").read_text(encoding = "utf-8")
        )
    except Exception as exc:
        logger.debug("auto-switch: video probe failed for %s: %s", load_path, exc)
        return True
    return _names_video_token(config)


def _target_accepts_request_input(
    load_path: str,
    is_gguf: bool,
    needs_vision: bool,
    needs_audio: bool,
    gguf_variant: Optional[str] = None,
    need_image: bool = True,
    needs_video: bool = False,
    gguf_companion_roots: tuple[str, ...] = (),
) -> bool:
    """A GGUF's mmproj covers image and audio alike; other checkpoints declare each modality apart."""
    if is_gguf:
        if not gguf_companion_roots:
            return _target_is_vision(load_path, gguf_variant, need_image)
        return _target_is_vision(
            load_path,
            gguf_variant,
            need_image,
            gguf_companion_roots,
        )
    # An MLX tag's lease builds it for its current manifest, so the probes read what a load would.
    lease = None
    if _names_ollama_tag(load_path):
        try:
            lease = _acquire_ollama_lease(load_path, None)
        except (OSError, ValueError) as exc:
            logger.warning("inference.ollama_mlx_materialize_failed: %s", exc)
    try:
        if needs_video and not _target_accepts_video_input(load_path):
            return False
        if needs_audio and not _target_accepts_audio_input(load_path):
            return False
        # need_image, not needs_vision: audio sets needs_vision but needs no vision tower.
        return _target_is_vision(load_path) if (needs_vision and need_image) else True
    finally:
        if lease is not None:
            lease.release()


def _resolve_target_gguf_file(load_path: str, gguf_variant: Optional[str]) -> Optional[str]:
    from utils.models.model_config import _find_local_gguf_by_variant, detect_gguf_model

    if is_ollama_manifest_ref(load_path):
        from hub.services.models.ollama import ollama_model_ref_files
        return ollama_model_ref_files(load_path)[0]
    local_path = os.path.expanduser(load_path)
    if gguf_variant and Path(local_path).is_dir():
        return _find_local_gguf_by_variant(local_path, gguf_variant)
    return detect_gguf_model(local_path)


# Keep this order aligned with NativeAudioBackend._context_length.
_NATIVE_CONTEXT_SUBCONFIGS = ("language_config", "qwen3_config", "text_config")
_NATIVE_CONTEXT_FIELDS = (
    "max_position_embeddings",
    "max_sequence_length",
    "max_seq_length",
    "n_positions",
    "seq_length",
)


def _local_config_context_length(load_path: str) -> Optional[int]:
    import json

    config_path = Path(os.path.expanduser(load_path))
    if config_path.is_dir():
        config_path = config_path / "config.json"
    if not config_path.is_file():
        return None
    with open(config_path, encoding = "utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        return None
    for candidate in (*(config.get(name) for name in _NATIVE_CONTEXT_SUBCONFIGS), config):
        if not isinstance(candidate, dict):
            continue
        for field in _NATIVE_CONTEXT_FIELDS:
            value = _positive_int_or_none(candidate.get(field))
            if value is not None:
                return value
    return None


def _target_native_context_length(
    load_path: str,
    is_gguf: bool,
    gguf_variant: Optional[str] = None,
) -> Optional[int]:
    try:
        if not is_gguf:
            return _local_config_context_length(load_path)
        from utils.models.gguf_metadata import read_gguf_context_length

        gguf_file = _resolve_target_gguf_file(load_path, gguf_variant)
        return read_gguf_context_length(gguf_file) if gguf_file else None
    except Exception as exc:
        logger.debug("auto-switch: context probe failed for %s: %s", load_path, exc)
        return None


def _target_effective_context_length(
    load_path: str,
    is_gguf: bool,
    gguf_variant: Optional[str] = None,
    override_id: Optional[str] = None,
    audio_type: Optional[str] = None,
    resolved_override: Optional[dict] = None,
    override_is_resolved: bool = False,
) -> Optional[int]:
    # MiniMax has no measurable window; MOSS ignores saved context overrides.
    if audio_type == "minimax_music3":
        return None
    if audio_type in _CONTEXT_OVERRIDE_IGNORED_AUDIO_TYPES:
        return _target_native_context_length(load_path, is_gguf, gguf_variant)
    try:
        from utils.openai_auto_switch_settings import (
            resolve_fit_max_seq_length,
            resolve_override_for_load,
        )

        if override_is_resolved:
            override = resolved_override
        else:
            _key, override = resolve_override_for_load(load_path, override_id, gguf_variant)
        configured = _positive_int_or_none(
            resolve_fit_max_seq_length(override, is_gguf = is_gguf) if override else None
        )
        if configured is None and override and is_gguf:
            from core.inference.llama_server_args import parse_ctx_override
            configured = _positive_int_or_none(parse_ctx_override(override.get("llama_extra_args")))
        if configured is not None:
            from core.inference.native_audio import NATIVE_AUDIO_TYPES
            if not is_gguf and audio_type in NATIVE_AUDIO_TYPES:
                detected = _target_native_context_length(load_path, is_gguf, gguf_variant)
                return min(configured, detected) if detected else configured
            return configured
    except Exception as exc:
        logger.debug("auto-switch: context override lookup failed for %s: %s", load_path, exc)
    from core.inference.native_audio import NATIVE_AUDIO_TYPES

    if not is_gguf and audio_type not in NATIVE_AUDIO_TYPES:
        # The generic loader converts its zero default to 2048, not the declared window.
        return _STANDARD_LOAD_DEFAULT_CONTEXT
    return _target_native_context_length(load_path, is_gguf, gguf_variant)


def _target_speech_audio_type(
    load_path: str,
    is_gguf: bool,
    gguf_variant: Optional[str] = None,
) -> Optional[str]:
    from core.inference.local_model_resolver import _host_serves_mlx
    from utils.models.model_config import (
        _find_local_gguf_by_variant,
        detect_audio_type,
        detect_gguf_model,
    )
    try:
        if not is_gguf:
            from core.inference.native_audio import (
                REMOTE_CODE_AUDIO_TYPES,
                is_native_audio_model,
            )

            # Native audio precedes MLX and has an MPS path; ordinary codecs cannot serve there.
            if _host_serves_mlx() and not is_native_audio_model(load_path):
                return None
            audio_type = detect_audio_type(
                load_path, hf_token = os.environ.get("HF_TOKEN"), local_files_only = True
            )
            # Auto-switch never grants trust_remote_code; reject before evicting the resident.
            if audio_type in REMOTE_CODE_AUDIO_TYPES:
                return None
            return audio_type if audio_type in _TRANSFORMERS_TTS_AUDIO_TYPES else None
        from utils.models.gguf_metadata import read_gguf_tts_audio_type

        gguf_file = _resolve_target_gguf_file(load_path, gguf_variant)
        audio_type = read_gguf_tts_audio_type(gguf_file) if gguf_file else None
        return audio_type if audio_type in _GGUF_TTS_AUDIO_TYPES else None
    except Exception as exc:
        logger.debug("auto-switch: speech probe failed for %s: %s", load_path, exc)
        return None


def _target_audio_workflows(target_id: str, speech_type: Optional[str]) -> list[str]:
    """The Audio page workflows a switch target runs, answered from the HF cache alone."""
    from core.inference.audio_cpp_models import looks_like_audio_cpp, resolve
    from core.inference.audio_workflows import status_audio_workflows

    if not looks_like_audio_cpp(target_id):
        return status_audio_workflows(speech_type is not None, speech_type)
    try:
        model = resolve(target_id, network = False)
    except Exception:  # noqa: BLE001 - unreadable from the cache: it runs nothing
        return []
    return list(model.workflows) if model is not None else []


@dataclass(frozen = True)
class _SpeechCodecPreflightResult:
    cache_environment: Optional[dict[str, str]] = None
    codec_path: Optional[str] = None


def _preflight_speech_codec_for_switch(
    audio_type: str,
    load_path: str,
    is_gguf: bool,
    hf_token: Optional[str] = None,
) -> _SpeechCodecPreflightResult:
    from utils.utils import hf_env_offline

    offline = hf_env_offline()
    hub_token = hf_token or False
    if audio_type == "snac":
        from huggingface_hub import snapshot_download
        from utils.hf_cache_settings import get_hf_cache_paths

        cache_paths = get_hf_cache_paths()
        staged = snapshot_download(
            "hubertsiuzdak/snac_24khz",
            token = hub_token,
            cache_dir = str(cache_paths.hub_cache),
            local_files_only = offline,
        )
        return _SpeechCodecPreflightResult(cache_paths.child_env({}), str(staged))
    elif audio_type == "bicodec":
        from core.inference.audio_codecs import resolve_bicodec_repo_path
        from utils.hf_cache_settings import get_hf_cache_paths

        cache_paths = get_hf_cache_paths()
        staged = resolve_bicodec_repo_path(
            None if is_gguf else load_path,
            hf_token = hub_token,
            local_files_only = offline,
            cache_dir = str(cache_paths.hub_cache),
        )
        return _SpeechCodecPreflightResult(cache_paths.child_env({}), str(staged))
    elif audio_type == "dac":
        from utils.third_party_source import ensure_dac_speech_weights, ensure_outetts_source
        from utils.hf_cache_settings import get_hf_cache_paths

        cache_paths = get_hf_cache_paths()
        ensure_outetts_source()
        staged = ensure_dac_speech_weights(
            hub_cache = cache_paths.hub_cache,
            hf_token = hub_token,
        )
        return _SpeechCodecPreflightResult(cache_paths.child_env({}), str(staged))
    elif audio_type == "higgs_tts2":
        from core.inference.native_audio import (
            higgs_tts2_codec_local_complete,
            native_audio_security_targets,
        )
        from huggingface_hub import snapshot_download
        from utils.hf_cache_settings import get_hf_cache_paths

        cache_paths = get_hf_cache_paths()
        companions = native_audio_security_targets(load_path, audio_type, hub_token)[1:]
        if not companions:
            raise RuntimeError("Higgs TTS 2 exposes no companion audio tokenizer.")
        for companion in companions:
            local_companion = Path(companion).expanduser()
            staged = (
                str(local_companion)
                if local_companion.exists()
                else snapshot_download(
                    companion,
                    token = hub_token,
                    cache_dir = str(cache_paths.hub_cache),
                    local_files_only = offline,
                )
            )
            from utils.security import evaluate_file_security

            security = evaluate_file_security(
                staged,
                hf_token = hub_token,
                local_only_load = offline,
            )
            if security.blocked:
                raise RuntimeError(security.reason)
            if not higgs_tts2_codec_local_complete(staged):
                raise RuntimeError(f"Higgs TTS 2 companion '{companion}' is incomplete.")
        # Pin the verified cache across the lifecycle wait; settings may change meanwhile.
        return _SpeechCodecPreflightResult(cache_paths.child_env({}))
    return _SpeechCodecPreflightResult()


_AUDIO_IMAGE_INPUT_DETAIL = (
    "This model takes audio or an image in one message, not both. Send the image on its own turn."
)
_AUDIO_VIDEO_INPUT_DETAIL = "This model takes audio or a video in one message, not both."
_MLX_MULTI_AUDIO_DETAIL = (
    "This MLX model takes one audio file per message. Send the recordings on separate turns, "
    "or load the GGUF build of the model to send several at once."
)


async def _preflight_audio_for_switch(audio_preflight: dict, target_is_gguf: bool) -> None:
    """Runs before a swap so unservable audio fails before the load evicts the resident model."""
    clips = audio_preflight["clips"]
    if target_is_gguf:
        try:
            audio_preflight["prepared"] = await asyncio.to_thread(
                _prepare_audio_clips_for_llama, clips
            )
        except _DecodedAudioTooLongError:
            # Too-long audio is a 413 limit, not a decode error; the answer must not depend on a running swap.
            raise HTTPException(
                status_code = 413,
                detail = _audio_too_long_detail(),
            ) from None
        except _AudioTooShortError:
            raise HTTPException(
                status_code = 400,
                detail = openai_error_body(
                    _AUDIO_TOO_SHORT_DETAIL,
                    status = 400,
                    code = "invalid_value",
                    param = "audio_base64",
                ),
            ) from None
        except Exception:
            raise HTTPException(
                status_code = 400,
                detail = openai_error_body(
                    "The 'audio_base64' value could not be decoded as audio.",
                    status = 400,
                    code = "invalid_value",
                    param = "audio_base64",
                ),
            ) from None
        return
    if audio_preflight.get("has_video"):
        raise HTTPException(status_code = 400, detail = _AUDIO_VIDEO_INPUT_DETAIL)
    if audio_preflight.get("continue_final"):
        raise HTTPException(
            status_code = 400,
            detail = "continue_final_message is not supported with audio input.",
        )
    if audio_preflight.get("has_image"):
        raise HTTPException(status_code = 400, detail = _AUDIO_IMAGE_INPUT_DETAIL)
    from core.inference.local_model_resolver import _host_serves_mlx

    # A non-GGUF target on an MLX host loads on MLX, which takes one clip.
    if len(clips) > 1 and _host_serves_mlx():
        raise HTTPException(status_code = 400, detail = _MLX_MULTI_AUDIO_DETAIL)
    if not _audio_decoder_is_available():
        raise HTTPException(
            status_code = 400,
            detail = openai_error_body(
                "This server cannot decode audio input for a non-GGUF model: "
                "torchaudio is not installed.",
                status = 400,
                code = "invalid_value",
                param = "model",
            ),
        )
    try:
        audio_preflight["decoded"] = await asyncio.to_thread(_decode_audio_clips, clips)
    except _DecodedAudioTooLongError:
        raise HTTPException(
            status_code = 413,
            detail = _audio_too_long_detail(),
        ) from None
    except Exception:
        raise HTTPException(
            status_code = 400,
            detail = openai_error_body(
                "The 'audio_base64' value could not be decoded as audio.",
                status = 400,
                code = "invalid_value",
                param = "audio_base64",
            ),
        ) from None


def _validate_image_base64(encoded: str) -> None:
    """Decode one image far enough to reject malformed bytes before a switch."""
    from io import BytesIO
    from PIL import Image

    image_data = base64.b64decode(encoded)
    with Image.open(BytesIO(image_data)) as image:
        image.load()


def _local_target_may_take_several_images(load_path: Optional[str]) -> bool:
    import json

    from utils.hardware import DeviceType, get_device
    try:
        if get_device() != DeviceType.MLX:
            return False
        from mlx_vlm.prompt_utils import SINGLE_IMAGE_ONLY_MODELS

        config_path = Path(os.path.expanduser(load_path or ""))
        if config_path.is_dir():
            config_path = config_path / "config.json"
        if not config_path.is_file():
            return False
        with open(config_path, encoding = "utf-8") as f:
            config = json.load(f)
        model_type = config.get("model_type") if isinstance(config, dict) else None
        return bool(model_type) and model_type not in SINGLE_IMAGE_ONLY_MODELS
    except BaseException:
        return False


def _override_selects_managed_engine(target_id, override_id, variant) -> bool:
    """A saved vLLM/SGLang choice: the managed branch inlines remote URLs and takes several images."""
    from utils.openai_auto_switch_settings import resolve_override_for_load
    return resolve_override_for_load(target_id, override_id, variant)[1].get("engine") in (
        "vllm",
        "sglang",
    )


async def _preflight_image_for_switch(
    image_preflight: dict,
    target_is_gguf: bool,
    target_takes_several: bool = False,
) -> None:
    """Apply target-specific image checks before loading the resolved target."""
    serves_several = (
        target_takes_several
        and len(image_preflight.get("admitted", ())) > 1
        and not image_preflight.get("unservable_alongside")
    )
    # Structural: one real image beside a payloadless URL is still a multi-image request.
    if not target_is_gguf and image_preflight.get("multiple") and not serves_several:
        raise HTTPException(
            status_code = 400,
            detail = (
                "This model takes one image per message. Attach one, or load a"
                " GGUF build of it, which accepts several."
            ),
        )
    # The images the model reads are fetched after the load, so a scheme it refuses is refused now.
    for scheme in image_preflight.get("fetch_schemes", {}).get(target_takes_several, ()):
        rejection = _remote_image_scheme_rejection(scheme) if scheme else None
        if not target_is_gguf and rejection is not None:
            raise HTTPException(status_code = rejection[0], detail = rejection[1])
    # Only what the single-image path selects: an architecture guess must not refuse the rest.
    encoded_images = (
        image_preflight.get("b64s", ()) if target_is_gguf else (image_preflight.get("b64"),)
    )
    for encoded in encoded_images:
        if encoded is None:
            continue
        try:
            await asyncio.to_thread(_validate_image_base64, encoded)
        except Exception:
            detail = "Failed to process image." if target_is_gguf else "Failed to decode image"
            raise HTTPException(status_code = 400, detail = detail) from None


def _messages_have_image(messages) -> bool:
    return any(
        isinstance(m.content, list) and any(isinstance(p, ImageContentPart) for p in m.content)
        for m in messages
    )


def _omit_tool_images(messages) -> None:
    for message in messages:
        if message.role != "tool" or not _messages_have_image((message,)):
            continue
        parts = [
            TextContentPart(type = "text", text = TOOL_RESULT_IMAGE_OMITTED)
            if isinstance(part, ImageContentPart)
            else part
            for part in message.content
        ]
        # Flatten text-only, as _responses_tool_output_content does: some templates render a
        # part list as an empty tool result.
        message.content = (
            "\n".join(part.text for part in parts)
            if all(isinstance(part, TextContentPart) for part in parts)
            else parts
        )


def _messages_have_remote_image(messages) -> bool:
    return any(
        isinstance(m.content, list)
        and any(
            isinstance(p, ImageContentPart) and not p.image_url.url.startswith("data:")
            for p in m.content
        )
        for m in messages
    )


def _request_has_attached_image(payload) -> bool:
    """An image the request itself carries, which the target model has to be able
    to read. History is not counted: a replayed MCP envelope is stripped for a
    text-only model, so it must not veto a switch to one."""
    if getattr(payload, "image_base64", None):
        return True
    return _messages_have_image(payload.messages)


def _names_a_non_mcp_tool(message) -> bool:
    """An absent name is not evidence of a non-MCP tool: older stored turns carry none."""
    name = message.get("name") if isinstance(message, dict) else getattr(message, "name", None)
    return isinstance(name, str) and bool(name) and not is_image_tool(name)


# Mirrors NON_VISION_PROVIDER_TYPES in frontend external-providers.ts: the registry marks these vision-capable, but their chat endpoint is text-only.
_TEXT_ONLY_PROVIDER_TYPES = frozenset({"cohere", "deepseek", "mistral"})


# Mixed catalogs require model-level vision capability; family flags do not
# identify which models accept images. Qwen has unrestricted text defaults;
# its vision models use separate qwen-vl-* or Qwen2.5-VL IDs. Z.ai lists text
# GLMs beside the -v / flash vision ones. Kimi is excluded
# because its allowlist permits only multimodal kimi-k3/k2.5/k2.6.
# Single-endpoint types (custom, vllm, ollama, llamacpp, lmstudio) retain the
# registry default: no model catalog exists to check the configured endpoint.
_MIXED_CATALOG_PROVIDER_TYPES = frozenset(
    {
        "huggingface",
        "openrouter",
        "qwen",
        "qwencloud",
        "zai",
        "opencode",
        "opencode_go",
        "xai",
        "nvidia",
        "vercel",
        "azure",
        "bedrock",
    }
)

# Mixed catalogs whose models.dev namespace answers vision per model.
# Mirrors CATALOG_VISION_PROVIDER_TYPES in external-providers.ts.
_CATALOG_VISION_NAMESPACES = {
    "qwencloud": "qwen",
    "zai": "zai",
    "opencode": "opencode",
    "opencode_go": "opencode_go",
    "xai": "xai",
    "nvidia": "nvidia",
    "vercel": "vercel",
    "azure": "azure",
    "bedrock": "bedrock",
}


def _external_takes_mcp_images(
    provider_type,
    supports_vision: bool,
    model: "str | None" = None,
    info: "dict | None" = None,
) -> bool:
    """Stricter than the provider flag: an unsupported image fails the run, so unknown models answer no."""
    if provider_type in _TEXT_ONLY_PROVIDER_TYPES:
        return False
    if not supports_vision:
        return False
    capabilities = ((info or {}).get("model_capabilities") or {}) if info else {}
    if model and model in capabilities:
        return bool(capabilities[model].get("vision"))
    if provider_type in _MIXED_CATALOG_PROVIDER_TYPES:
        namespace = _CATALOG_VISION_NAMESPACES.get(provider_type)
        if namespace and model:
            from routes.providers import cached_catalog_model_inputs
            inputs = cached_catalog_model_inputs(namespace, model)
            if inputs is not None:
                return "image" in inputs
        # Vision for the family, unknown for this model: an image would be sent to
        # something that may not take one, and the failure lands mid-run.
        return False
    return True


def _messages_mention_mcp_images(messages) -> bool:
    """Dispatch only -- whether the work belongs off the loop. Substring, never a
    parse: the exact check json-loads the whole array, and doing that on the loop
    to decide whether to leave it parsed a 12 MB envelope right there."""
    for message in messages or ():
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
        if role != "tool":
            continue
        content = (
            message.get("content")
            if isinstance(message, dict)
            else getattr(message, "content", None)
        )
        if isinstance(content, str) and mcp_images_mentioned_in(content):
            return True
    return False


def _messages_have_promotable_mcp_images(messages) -> bool:
    """Mirrors generation's promotion, so a named non-MCP result is not refused as an image."""
    for message in messages or ():
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, str) or not mcp_images_sentinel_in(content):
            continue
        if _names_a_non_mcp_tool(message):
            continue
        return True
    return False


def _request_has_replayed_mcp_images(payload) -> bool:
    return _messages_mention_mcp_images(payload.messages)


def _request_has_promotable_mcp_images(payload, *, exact: bool = True) -> bool:
    """exact=False is a substring test for the event loop; false positives only cost a catalog fetch."""
    present = mcp_images_sentinel_in if exact else mcp_images_mentioned_in
    # Same positional correlation as generation: non-MCP results are never promoted.
    names = _mcp_resolve_tool_names(payload.messages)
    for index, message in enumerate(payload.messages):
        if getattr(message, "role", None) != "tool":
            continue
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not present(content):
            continue
        name = getattr(message, "name", None) or names.get(index)
        if isinstance(name, str) and name and not is_image_tool(name):
            continue
        return True
    return False


def _request_has_image(payload) -> bool:
    # A replayed envelope is decoded and re-encoded like an image, so the work runs off the event loop.
    return _request_has_attached_image(payload) or _request_has_replayed_mcp_images(payload)


def _anthropic_image_blocks(payload, *, tool_results: bool = True):
    for msg in getattr(payload, "messages", None) or ():
        content = msg.get("content") if isinstance(msg, dict) else msg.content
        if not isinstance(content, list):
            continue
        for block in content:
            block = block if isinstance(block, dict) else block.model_dump()
            if block.get("type") == "image":
                yield block
            elif (
                tool_results
                and block.get("type") == "tool_result"
                and isinstance(block.get("content"), list)
            ):
                for part in block["content"]:
                    if isinstance(part, dict) and part.get("type") == "image":
                        yield part


def _anthropic_request_has_image(payload, *, tool_results: bool = True) -> bool:
    return next(_anthropic_image_blocks(payload, tool_results = tool_results), None) is not None


def _anthropic_top_level_image_location(payload) -> Optional[str]:
    ordinals = getattr(payload, "_message_ordinals", None) or []
    for i, msg in enumerate(payload.messages):
        if isinstance(msg.content, list):
            for j, block in enumerate(msg.content):
                if block.type == "image":
                    return f"messages.{ordinals[i] if i < len(ordinals) else i}.content.{j}.image"
    return None


def _anthropic_local_image_payloads(payload) -> list[str]:
    encoded_images = []
    for block in _anthropic_image_blocks(payload):
        source = block.get("source")
        if not isinstance(source, dict):
            continue
        source_type = source.get("type")
        data = source.get("data")
        if source_type == "base64" and isinstance(data, str):
            encoded_images.append(data)
        url = source.get("url")
        if source_type == "url" and isinstance(url, str) and url.startswith("data:"):
            encoded_images.append(url.partition(",")[2])
    return encoded_images


def _auto_switch_opted_out(fastapi_request) -> bool:
    scope = getattr(fastapi_request, "scope", None)
    return isinstance(scope, dict) and bool(scope.get(_DISABLE_OPENAI_AUTO_SWITCH_SCOPE_KEY))
