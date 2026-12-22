# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Model auto-switch for requests that name a model: per-request switch flags, alias load settings, auto-download, residency checks, refusals of models this host cannot serve, NPU and audio.cpp switches and _maybe_auto_switch_model.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.


def disable_openai_auto_switch_for_request(scope) -> None:
    """Opt a request out of OpenAI auto-switch. The public preview route uses this:
    it always serves its pinned checkpoint, so a caller-supplied model must never
    swap the loaded model."""
    if isinstance(scope, dict):
        scope[_DISABLE_OPENAI_AUTO_SWITCH_SCOPE_KEY] = True


_ALLOW_MODEL_SWITCH_SCOPE_KEY = "unsloth.allow_model_switch"


def allow_model_switch_for_request(scope) -> None:
    """Let one in-process request load its named model with auto-switch off; a scope key, so no HTTP client can set it."""
    if isinstance(scope, dict):
        scope[_ALLOW_MODEL_SWITCH_SCOPE_KEY] = True


def _model_switch_allowed_for_request(fastapi_request) -> bool:
    scope = getattr(fastapi_request, "scope", None)
    return isinstance(scope, dict) and bool(scope.get(_ALLOW_MODEL_SWITCH_SCOPE_KEY))


_SWITCH_PRECONDITION_SCOPE_KEY = "unsloth.switch_precondition"


def require_for_model_switch(scope, check) -> None:
    """Have this in-process request's switch call ``check()`` under the swap gate, just before it replaces the
    loaded model; ``check`` raises to refuse. A scope key, so no HTTP client can set it."""
    if isinstance(scope, dict):
        scope[_SWITCH_PRECONDITION_SCOPE_KEY] = check


def _check_switch_precondition(fastapi_request) -> None:
    scope = getattr(fastapi_request, "scope", None)
    check = scope.get(_SWITCH_PRECONDITION_SCOPE_KEY) if isinstance(scope, dict) else None
    if callable(check):
        check()


_LOAD_ALONGSIDE_SCOPE_KEY = "unsloth.load_alongside"


def load_alongside_for_request(scope) -> None:
    """Under Keep multiple models loaded, let this in-process request's switch load beside the loaded model, as Chat's picker does."""
    if isinstance(scope, dict):
        scope[_LOAD_ALONGSIDE_SCOPE_KEY] = True


def _request_alias(fastapi_request) -> Optional[dict[str, Any]]:
    from utils.model_aliases import ALIAS_SCOPE_KEY

    scope = getattr(fastapi_request, "scope", None)
    alias = scope.get(ALIAS_SCOPE_KEY) if isinstance(scope, dict) else None
    return alias if alias and alias.get("load_settings") else None


_ALIAS_DEFAULTED_FIELDS = (
    "max_seq_length",
    "max_seq_length_auto_derived",
    "cache_type_kv",
    "speculative_type",
)


def _launched_with(backend, settings: dict[str, Any]) -> bool:
    from core.inference.llama_cpp import (
        _canonicalize_spec_mode,
        _extra_args_set_spec_type,
        _planned_main_cache_types,
    )

    intent = backend.last_load_intent
    # The requested mode survives a crash recovery that relaunches with "off".
    requested_mode = getattr(backend, "requested_spec_mode", intent.speculative_type or "auto")
    launched = {
        "max_seq_length": intent.n_ctx,
        "kv_cache_dtype": intent.cache_type_kv or "f16",
        # None when extra arguments own --spec-type, which no alias mode matches.
        "speculative_type": requested_mode and _canonicalize_spec_mode(requested_mode),
    }
    from utils.openai_auto_switch_settings import (
        model_override_load_kwargs,
        resolve_override_for_load,
        strip_args_shadowed_by,
    )

    _key, saved = resolve_override_for_load(
        str(getattr(backend, "model_identifier", None) or intent.model_identifier),
        getattr(backend, "_openai_advertised_id", None),
        getattr(backend, "hf_variant", None),
    )
    saved = model_override_load_kwargs(saved, is_gguf = True)
    extras = getattr(backend, "requested_extra_args", None) or list(intent.extra_args or ())
    # A reload keeps the saved row's extras, else inherits the resident's: --spec-type there wins.
    load_extras = saved.get("llama_extra_args")
    # Blank alias fields mean the saved setting, else the loader default, as a cold load would.
    wanted = {
        "max_seq_length": 0,
        "kv_cache_dtype": "f16",
        "speculative_type": None
        if _extra_args_set_spec_type(extras if load_extras is None else load_extras)
        else "auto",
    }
    named = {
        name: saved.get(key)
        for name, key in (
            ("max_seq_length", "max_seq_length"),
            ("kv_cache_dtype", "cache_type_kv"),
            ("speculative_type", "speculative_type"),
        )
        if saved.get(key) is not None
    }
    named.update(settings)
    wanted |= named
    wanted["speculative_type"] = _canonicalize_spec_mode(wanted["speculative_type"])
    # Launch flags may run another cache or context; a named setting strips them, so must match.
    if "kv_cache_dtype" in named:
        k_type, v_type = getattr(
            backend, "_requested_cache_types", None
        ) or _planned_main_cache_types(intent.cache_type_kv, extras)
        launched["kv_cache_dtype"] = k_type if k_type == v_type else None
    if (
        "max_seq_length" in named
        and extras
        and strip_args_shadowed_by(extras, {"max_seq_length": wanted["max_seq_length"]})
        != list(extras)
    ):
        return False
    return all(launched[name] == value for name, value in wanted.items())


def _alias_load_settings_met(fastapi_request) -> bool:
    alias = _request_alias(fastapi_request)
    backend = get_llama_cpp_backend()
    if (
        alias is None
        or not getattr(backend, "is_loaded", False)
        or getattr(backend, "last_load_intent", None) is None
    ):
        return True
    return _launched_with(backend, alias["load_settings"])


def _alias_reload_due(fastapi_request) -> bool:
    return _loads_anything() and not _alias_load_settings_met(fastapi_request)


def _alias_refusal(
    fastapi_request,
    code: str,
    message: str,
    status: int = 409,
) -> HTTPException:
    return HTTPException(
        status_code = status,
        detail = error_body_for_path(
            fastapi_request.url.path, message, status = status, code = code, param = "model"
        ),
    )


def _ignored_alias_load_settings(
    fastapi_request,
    alias: dict[str, Any],
    limit: str = "only apply when a local GGUF model generates text",
) -> HTTPException:
    return _alias_refusal(
        fastapi_request,
        "alias_load_settings_unsupported",
        f"The alias '{alias['name']}' has its own load settings, and those {limit}. Remove the "
        "load settings from the alias, or send the model's own name.",
        status = 400,
    )


async def _refuse_ignored_alias_load_settings(
    request: Request, _subject: str = Depends(get_current_subject)
) -> None:
    """Refuse an alias whose load settings this request would ignore (non-GGUF, embeddings)."""
    alias = _request_alias(request)
    if alias is None:
        return
    ignored = (
        request.url.path.rstrip("/").endswith("/embeddings")
        or _connection_model_ref(alias["model"]) is not None
    )
    if not ignored:
        from core.inference.local_model_resolver import local_target_is_gguf
        ignored = not await asyncio.to_thread(local_target_is_gguf, alias["model"], alias["model"])
    if not ignored:
        body = await request.json()
        ignored = isinstance(body, dict) and bool(
            body.get("provider_id") or body.get("provider_type")
        )
    if ignored:
        raise _ignored_alias_load_settings(request, alias)


def _refuse_alias_on_other_resident(fastapi_request) -> None:
    alias = _request_alias(fastapi_request)
    if alias is None:
        return
    backend = get_llama_cpp_backend()
    if getattr(backend, "is_loaded", False):
        # The diffusion runner records no launch, so any settings would pass for the alias's.
        if getattr(backend, "is_diffusion", False):
            raise _ignored_alias_load_settings(
                fastapi_request, alias, "do not apply to DiffusionGemma models"
            )
    elif _loaded_slot_ident() is not None:
        # A Transformers, MLX or NPU model the name check read as a GGUF (an unindexed id).
        raise _ignored_alias_load_settings(fastapi_request, alias)


def _refuse_changed_alias(fastapi_request) -> None:
    from utils.model_aliases import get_model_aliases
    alias = _request_alias(fastapi_request)
    if alias is not None and alias not in get_model_aliases():
        raise _alias_refusal(
            fastapi_request,
            "alias_changed",
            f"The alias '{alias['name']}' was changed while this request waited. Send it again.",
        )


def _serves_alias_load_settings(switch):
    @functools.wraps(switch)
    async def wrapper(requested_model, fastapi_request, *args, **kwargs):
        await switch(requested_model, fastapi_request, *args, **kwargs)
        _refuse_changed_alias(fastapi_request)
        _refuse_alias_on_other_resident(fastapi_request)
        if _alias_load_settings_met(fastapi_request):
            return
        alias = _request_alias(fastapi_request)
        raise _alias_refusal(
            fastapi_request,
            "model_settings_mismatch",
            f"The alias '{alias['name']}' has its own load settings, and '{alias['model']}' is "
            "loaded with different ones. This request could not reload it: that needs 'Switch "
            "model by request' on under Settings > API and an API key that may load models. Or "
            "load the model with these settings in Unsloth Studio.",
        )

    return wrapper


def _alias_row_for_its_launch(row: dict) -> dict:
    """An alias row copied from a loaded model that runs with other load settings, as unloaded."""
    settings = row.get("load_settings")
    if not settings or not row.get("loaded"):
        return row
    target = row["alias_for"].lower()

    def _probe() -> Optional[bool]:
        backend = get_llama_cpp_backend()
        if not backend.is_loaded or getattr(backend, "last_load_intent", None) is None:
            return None
        public = (_llama_public_model_id(backend) or "").lower()
        if not public or public not in (target, target.rpartition(":")[0]):
            return None
        return _launched_with(backend, settings)

    launches = [model_slots.in_slot(slot, _probe) for slot in (None, *model_slots.visible())]
    if any(launches) or all(launch is None for launch in launches):
        return row
    shared = ("id", "object", "created", "owned_by", "task", "alias_for", "load_settings")
    return _with_openai_residency({**{k: row[k] for k in shared if k in row}, "loaded": False})


def _load_alongside_for_request(fastapi_request) -> bool:
    scope = getattr(fastapi_request, "scope", None)
    return isinstance(scope, dict) and bool(scope.get(_LOAD_ALONGSIDE_SCOPE_KEY))


# (kind, model) an auto-switch is loading, for the refusal a beside-only load may need.
_SWITCH_TARGET_SCOPE_KEY = "unsloth.switch_target"


def _loads_anything() -> bool:
    """The request's credential allows any load "Switch model by request" does."""
    from core.inference.load_policy import LoadPolicy, current_load_policy
    return current_load_policy() is LoadPolicy.ANY


def _require_load_keeps_chat(fastapi_request, request) -> None:
    """Refuse, for a credential that may only load beside, a load about to unload a chat model."""
    from core.inference.ensure_model import needs_user_load

    if _loads_anything():
        return
    scope = getattr(fastapi_request, "scope", None)
    target = scope.get(_SWITCH_TARGET_SCOPE_KEY) if isinstance(scope, dict) else None
    kind, model = target if target else ("llm", public_model_id(request.model_path))
    path = getattr(getattr(fastapi_request, "url", None), "path", None)
    raise needs_user_load(kind, model).http_exception(path)


_NO_AUTO_DOWNLOAD_SCOPE_KEY = "unsloth.no_auto_download"


def disable_auto_download_for_request(scope) -> None:
    """Stop an in-process scheduled run from auto-downloading; a model gone from disk fails the run."""
    if isinstance(scope, dict):
        scope[_NO_AUTO_DOWNLOAD_SCOPE_KEY] = True


async def _keyless_caller_held_back(fastapi_request) -> bool:
    """Keyless caller that may not POST /api/inference/load itself, so it may not switch models."""
    from auth.authentication import request_admitted_without_credential
    from utils.keyless_api_access import keyless_request_may_load_models

    if not request_admitted_without_credential(fastapi_request):
        return False
    return not await keyless_request_may_load_models(fastapi_request)


def _automatic_model_load_may_run() -> bool:
    """Reads the configured setting, not the effective TTL: residency stops unloads but not reloads."""
    from utils.openai_auto_switch_settings import (
        get_openai_auto_switch_enabled,
        idle_unload_is_configured,
    )
    return get_openai_auto_switch_enabled() or idle_unload_is_configured()


def _no_model_loaded_detail(base: str) -> str:
    """Appends the auto-switch hint only when the toggle is off; with it on the hint would mislead."""
    from utils.openai_auto_switch_settings import get_openai_auto_switch_enabled

    # Ganjalf: "no model loaded" would hide that it was left down after crashing.
    if blocked := _recovery_blocked_reason():
        return blocked
    if getattr(get_llama_cpp_backend(), "recovering", False) is True:
        return "The model server crashed and is restarting. Try again in a few seconds."
    if get_openai_auto_switch_enabled():
        return base
    return base + (
        " Or enable Model auto-switch (Settings > API) to load a requested model automatically."
    )


# Cap on ids listed by a "not downloaded" error, so it stays readable in a terminal.
_MAX_LISTED_AVAILABLE_MODELS = 8


def _raw_body_model(body) -> Optional[str]:
    """The ``model`` a raw-body endpoint was given, else None (same value
    :func:`_auto_switch_from_request_body` fed the switch hook)."""
    return body.get("model") if isinstance(body, dict) else None


def _catalog_object_ids(objects: list[dict]) -> list[str]:
    """Ids to offer a chat caller. Task-carrying rows are dropped for the reason
    _chat_servable_ids drops them, or the error names the model it just refused."""
    return sorted(
        mid
        for mid in (m.get("id") for m in objects if m.get("task") is None)
        if isinstance(mid, str) and mid
    )


def _chat_servable_ids(objects: list[dict]) -> set[str]:
    """Casefolded ids the chat endpoints can serve: a media, speech or TTS row carries a ``task``."""
    return {
        obj["id"].casefold()
        for obj in objects
        if isinstance(obj.get("id"), str) and obj["id"] and obj.get("task") is None
    }


async def _downloaded_model_ids() -> set[str]:
    """Casefolded ids of every complete model in the local catalog, read before the servability
    filter so an id here and absent from the chat listing is downloaded but withheld. Filtered for
    visibility, or it would report another account's inventory."""
    catalog = await _cached_local_catalog()
    if account_access.managed_account():
        catalog = await asyncio.to_thread(account_access.filter_model_rows, catalog)
    ids = set()
    for info in catalog:
        if getattr(info, "partial", False):
            continue
        cid = getattr(info, "model_id", None) or public_model_id(getattr(info, "id", None))
        if isinstance(cid, str) and cid:
            ids.add(cid.casefold())
    return ids


def _format_available_models(ids: list[str]) -> str:
    if not ids:
        return ""
    shown = ", ".join(ids[:_MAX_LISTED_AVAILABLE_MODELS])
    extra = len(ids) - _MAX_LISTED_AVAILABLE_MODELS
    return f"{shown} and {extra} more" if extra > 0 else shown


async def _unavailable_model_message(requested_model: str) -> str:
    """A named model usually fails because it is not downloaded here, which /inference/load cannot fix."""
    from core.inference.local_model_resolver import (
        MISS_VARIANT_NOT_FOUND,
        describe_local_miss,
    )

    reason, variants = await asyncio.to_thread(describe_local_miss, requested_model)
    if reason == MISS_VARIANT_NOT_FOUND:
        # Repo downloaded, only the quant missing: sibling quants beat the catalog.
        base_id, _, wanted = requested_model.strip().rpartition(":")
        return (
            f"The model '{base_id}' is downloaded, but the quant '{wanted}' is not. "
            f"Available quants: {', '.join(variants)}."
        )
    # One build, two views: each _openai_catalog_objects() call re-probes quants through the resolver.
    catalog_objects = await _openai_catalog_objects()
    available = _format_available_models(_catalog_object_ids(catalog_objects))
    requested = requested_model.strip()
    base, sep, _tag = requested.rpartition(":")
    # The branch above only fires for an indexed repo with variants, so test the base too.
    candidates = [requested.casefold()] + (
        [base.strip().casefold()] if sep and base.strip() else []
    )
    # Include advertised aliases (e.g. 'tiny' for whisper-tiny), not just raw model_id.
    downloaded = await _downloaded_model_ids() | {
        obj["id"].casefold()
        for obj in catalog_objects
        if isinstance(obj.get("id"), str) and obj["id"]
    }
    servable = _chat_servable_ids(catalog_objects)
    withheld = next((c for c in candidates if c in downloaded and c not in servable), None)
    if withheld is not None:
        named = requested if withheld == requested.casefold() else base.strip()
        # No 'load it in Studio' hint: model_file checkpoints bypass the consent gate.
        message = (
            f"The model '{named}' is downloaded, but this server cannot serve it here: it is not a "
            "chat model this backend loads, or it needs custom code an API request cannot approve."
        )
        return f"{message} Available models: {available}." if available else message
    if not available:
        if downloaded:
            # `downloaded`, not catalog: resolver-withheld checkpoints never enter the catalog.
            return (
                f"The model '{requested_model}' is not downloaded on this server, and none of "
                "the downloaded models is a chat model. Download one in Unsloth Studio, "
                "or list what is here with GET /v1/models."
            )
        return (
            f"The model '{requested_model}' is not downloaded on this server, and no "
            "models are downloaded yet. Download one in Unsloth Studio."
        )
    return (
        f"The model '{requested_model}' is not downloaded on this server. "
        f"Available models: {available}. Download more in Unsloth Studio, "
        "or list them with GET /v1/models."
    )


async def _no_model_loaded_error(
    base: str, requested_model: Optional[str], fastapi_request: Optional[Request], *, status: int
):
    """Changes only the cases the generic text gets wrong; everything else keeps status and detail."""
    from utils.openai_auto_switch_settings import get_openai_auto_switch_enabled
    from core.inference.local_model_resolver import resolve_local_gguf

    _npu_model = _resident_npu_model()
    if _npu_model is not None:
        return 400, (
            f"The loaded NPU model ({_npu_model.model_path}) serves "
            "/v1/chat/completions only. Load a GGUF model to use this endpoint."
        )
    named = (
        requested_model
        if isinstance(requested_model, str)
        and requested_model.strip()
        and requested_model != _RELOAD_ONLY_MODEL
        else None
    )
    if named is None or not get_openai_auto_switch_enabled():
        return status, _no_model_loaded_detail(base)
    try:
        if await asyncio.to_thread(_loaded_satisfies, named):
            # Resident but on a backend this endpoint can't use, so "not downloaded" is false.
            return status, _no_model_loaded_detail(base)
        if await asyncio.to_thread(resolve_local_gguf, named) is not None:
            if fastapi_request is not None and await _keyless_caller_held_back(fastapi_request):
                return status, (
                    f"No model is loaded, and keyless API access cannot load '{named}' by "
                    "request. Load it in Unsloth Studio, or send an Unsloth API key."
                )
            # Resolvable but unloaded: the switch failed, which the generic text covers.
            return status, _no_model_loaded_detail(base)
        message = await _unavailable_model_message(named)
    except Exception as exc:
        # The diagnosis is a nicety; never let it turn a 4xx into a 500.
        logger.debug("no-model-loaded diagnosis failed for %r: %s", named, exc)
        return status, _no_model_loaded_detail(base)
    path = getattr(getattr(fastapi_request, "url", None), "path", None)
    if not isinstance(path, str):
        # No request in hand: let the global /v1/* handler pick the envelope.
        return 404, message
    return 404, error_body_for_path(
        path,
        message,
        status = 404,
        code = "model_not_found",
        param = "model",
    )


async def _raise_no_model_loaded(
    base: str, requested_model: Optional[str], fastapi_request: Optional[Request], *, status: int
) -> None:
    """Raise :func:`_no_model_loaded_error`'s answer, coded ``not_loaded`` when it is plain."""
    _status, _detail = await _no_model_loaded_error(
        base, requested_model, fastapi_request, status = status
    )
    # The NPU, keyless and not-downloaded answers are about something else.
    coded = _detail == _no_model_loaded_detail(base)
    raise HTTPException(
        status_code = _status,
        detail = _detail,
        headers = problem_headers("not_loaded", kind = "llm") if coded else None,
    )


def _auto_download_hf_token(fastapi_request: Optional[Request]) -> Optional[str]:
    """Only the caller's own token, so an API key cannot borrow the owner's private repo access."""
    from hub.dependencies import HUB_HF_TOKEN_HEADER, HUB_HF_TOKEN_MAX_LENGTH

    headers = getattr(fastapi_request, "headers", None)
    if headers is None:
        return None
    supplied = (headers.get(HUB_HF_TOKEN_HEADER) or "").strip()
    if supplied and len(supplied) <= HUB_HF_TOKEN_MAX_LENGTH:
        return supplied
    return None


async def _maybe_auto_download_model(
    requested_model: str,
    fastapi_request: Optional[Request],
    *,
    require_vision: bool = False,
    require_speech: bool = False,
    current_subject: Optional[str] = None,
    rejection_prefix: str = "",
) -> None:
    """Opt-in fetch of a missing named GGUF; raises to stop the request while it downloads. Off by default, and gpt-4 style ids still fall through."""
    from utils.openai_auto_switch_settings import get_openai_auto_download_enabled
    from core.inference.openai_auto_download import (
        is_downloadable_ref,
        maybe_auto_download,
        split_model_ref,
    )

    if not requested_model or not get_openai_auto_download_enabled():
        return
    scope = getattr(fastapi_request, "scope", None)
    if isinstance(scope, dict) and scope.get(_NO_AUTO_DOWNLOAD_SCOPE_KEY):
        return
    if not is_downloadable_ref(requested_model):
        return
    # The resolver never serves a Decision API repo, so fetching one would only fill the disk.
    if is_decision_api_model(split_model_ref(requested_model)[0]):
        return
    # An Ollama-style tag (":latest") names no quant, so the resolver misses a servable model.
    if await asyncio.to_thread(_loaded_satisfies, requested_model):
        return
    try:
        refusal = await maybe_auto_download(
            requested_model,
            hf_token = _auto_download_hf_token(fastapi_request),
            require_vision = require_vision,
            require_speech = require_speech,
            subject = current_subject,
            # These endpoints also serve Unsloth's chat on a JWT, so only mark real API traffic.
            via_api_key = _request_used_api_key(fastapi_request),
        )
    except Exception as exc:
        # Never turn a servable request into a 500 over the download attempt.
        logger.warning("auto-download failed for %r: %s", requested_model, exc)
        return
    if refusal is None:
        return
    message = refusal.message
    if refusal.code == "invalid_value":
        message = f"{rejection_prefix}{message}"
    path = getattr(getattr(fastapi_request, "url", None), "path", None)
    detail = (
        error_body_for_path(
            path,
            message,
            status = refusal.status,
            code = refusal.code,
            param = "model",
        )
        if isinstance(path, str)
        else message
    )
    _record_refused_request(fastapi_request, requested_model, refusal, current_subject)
    raise HTTPException(
        status_code = refusal.status,
        detail = detail,
        headers = ({"Retry-After": str(refusal.retry_after)} if refusal.retry_after else None),
    )


def _record_refused_request(
    fastapi_request: Optional[Request],
    requested_model: str,
    refusal: Any,
    current_subject: Optional[str],
) -> None:
    """Logs the refused call itself: the refusal replaces the handler, so its api_monitor.start
    never runs."""
    state = getattr(fastapi_request, "state", None)
    if getattr(state, "skip_api_monitor", False):
        return
    path = getattr(getattr(fastapi_request, "url", None), "path", None)
    entry_id = api_monitor.start(
        endpoint = path if isinstance(path, str) else "/v1",
        method = str(getattr(fastapi_request, "method", "") or "POST"),
        model = requested_model,
        prompt = "",
        subject = current_subject,
        via_api_key = _request_used_api_key(fastapi_request),
    )
    api_monitor.fail(entry_id, refusal.message)


def _resident_id_is_namespaced() -> bool:
    """Directory-loaded models have bare names, so a namespaced request is undecidable, not refused."""
    llama_backend = get_llama_cpp_backend()
    if getattr(llama_backend, "is_loaded", False):
        candidates = (
            getattr(llama_backend, "model_identifier", None),
            getattr(llama_backend, "_openai_advertised_id", None),
            _llama_public_model_id(llama_backend),
        )
    else:
        orchestrator = get_inference_backend()
        active = getattr(orchestrator, "active_model_name", None)
        # The alias outlives an unload; only trust it while active_model_name is set.
        candidates = (
            (active, getattr(orchestrator, "_openai_advertised_id", None)) if active else ()
        )
    return any("/" in (public_model_id(c) or "") for c in candidates if c)


def _resident_npu_model():
    """The NPU model serving chat, or None. It answers to its own names only, and holds the
    primary's seat: a request routed to a model kept alongside is not the NPU's."""
    from core.inference.npu_backend import peek_npu_backend

    if routed_slot.get() is not None:
        return None
    npu = peek_npu_backend()
    return npu.loaded_model if npu is not None else None


def _unindexed_build_stem(variant: str) -> bool:
    """Whether *variant* may name a same-quant build (``beta-Q4_K_M``) the cold index cannot place yet."""
    from core.inference.local_model_resolver import index_is_built
    from hub.utils.gguf import extract_quant_token

    return not index_is_built() and extract_quant_token(variant) is not None


def _loaded_satisfies(requested: str) -> bool:
    """A bare org/model matches any loaded quant of that repo; an explicit :QUANT must match it."""
    from core.inference.openai_auto_download import looks_like_quant, split_model_ref

    npu_model = _resident_npu_model()
    if npu_model is not None:
        return requested in (npu_model.model_path, npu_model.id) or npu_model.answers_to(requested)
    base, variant = split_model_ref(requested)
    llama_backend = get_llama_cpp_backend()
    if getattr(llama_backend, "is_loaded", False):
        candidates = [
            candidate
            for candidate in (
                getattr(llama_backend, "model_identifier", None),
                getattr(llama_backend, "_openai_advertised_id", None),
                _llama_public_model_id(llama_backend),
            )
            if candidate
        ]
        identifier = getattr(llama_backend, "model_identifier", None)
        if identifier and is_ollama_manifest_ref(identifier):
            # A re-pull keeps a spelling and replaces its blobs: the tag vouches for itself only.
            own = [name for name in (identifier, _ollama_public_id(identifier)) if name]
            still_tagged = _resident_is_still_tagged(identifier, llama_backend)
            if _matches_any(requested, own):
                return still_tagged
            if _matches_any(base, own):
                # The tag itself is the whole name, so a quant suffix on top of it names nothing.
                return still_tagged and not looks_like_quant(variant)
            return _ollama_request_is_resident(requested, llama_backend)
        if not _matches_any(requested, candidates) and not _matches_any(base, candidates):
            return False
        if variant and not looks_like_quant(variant):
            from core.inference.local_model_resolver import (
                local_gguf_pinned_variant,
                local_gguf_withheld,
            )

            pinned_variant = local_gguf_pinned_variant(requested, allow_scan = False)
            if pinned_variant is not None:
                return _same_local_build(
                    base, getattr(llama_backend, "hf_variant", None) or "", pinned_variant
                )
            if _unindexed_build_stem(variant) or local_gguf_withheld(requested):
                return False
        if not looks_like_quant(variant):
            return True
        return (getattr(llama_backend, "hf_variant", None) or "").lower() == variant.lower()
    backend = get_inference_backend()
    active = getattr(backend, "active_model_name", None)
    if not active:
        return False
    matches = _matches_any(
        base, [active, public_model_id(active), getattr(backend, "_openai_advertised_id", None)]
    )
    if not matches:
        # a fine-tuning job's "<run>/checkpoint-N" name for the folder loaded by path
        trained = _trained_run_dir(requested)
        matches = trained is not None and _norm_path(trained) == _norm_path(active)
    if not matches:
        return False
    # Only llama.cpp carries a quant identity, so this backend can only match on the repo.
    if looks_like_quant(variant):
        return False
    if variant:
        from core.inference.local_model_resolver import (
            local_gguf_pinned_variant,
            local_gguf_withheld,
        )
        if local_gguf_pinned_variant(requested, allow_scan = False) is not None:
            return False
        if _unindexed_build_stem(variant) or local_gguf_withheld(requested):
            return False
    # The alias too: auto-switch records the repo id there, not in active_model_name.
    return True


def _loaded_identity_satisfies(requested: str) -> bool:
    """Excludes the path-derived public id so an alias reaches the resolver to be recorded; a request naming the load path is held back until then."""
    from core.inference.openai_auto_download import split_model_ref

    npu_model = _resident_npu_model()
    if npu_model is not None:
        return requested in (npu_model.model_path, npu_model.id) or npu_model.answers_to(requested)
    base, _ = split_model_ref(requested)
    llama_backend = get_llama_cpp_backend()
    if getattr(llama_backend, "is_loaded", False):
        identifier = getattr(llama_backend, "model_identifier", None)
        advertised = getattr(llama_backend, "_openai_advertised_id", None)
        # Local-path loads advertise nothing; go through the resolver so the alias is recorded.
        if advertised is None and identifier and _looks_like_local_path(identifier):
            return False
        companion_roots = tuple(getattr(llama_backend, "_openai_gguf_companion_roots", ()) or ())
        if companion_roots:
            from core.inference.local_model_resolver import (
                local_gguf_companion_roots,
                local_gguf_companion_state,
            )

            # A revision pin drops repo scope; a repo alias must notice newly cached companions.
            if _looks_like_local_path(base) or companion_roots != local_gguf_companion_roots(
                identifier, repo_level = True
            ):
                return False
            if getattr(
                llama_backend, "_openai_gguf_companion_state", ()
            ) != local_gguf_companion_state(companion_roots):
                return False
        return _matches_any(base, (identifier, advertised)) and _loaded_satisfies(requested)
    backend = get_inference_backend()
    active = getattr(backend, "active_model_name", None)
    if not active:
        return False
    advertised = getattr(backend, "_openai_advertised_id", None)
    # Same rule as the llama branch: answering from the path alone skips the recording.
    if advertised is None and _looks_like_local_path(active):
        return False
    return _matches_any(base, (active, advertised)) and _loaded_satisfies(requested)


def _raise_still_indexing(requested_model: str, fastapi_request) -> None:
    """Refuse a name we cannot yet place, rather than answer it with another model."""
    path = getattr(getattr(fastapi_request, "url", None), "path", None)
    message = (
        f"This server is still indexing its local models, so it cannot confirm "
        f"'{requested_model}' yet. Retry shortly."
    )
    raise HTTPException(
        status_code = 503,
        detail = (
            error_body_for_path(path, message, status = 503, code = "model_indexing")
            if isinstance(path, str)
            else message
        ),
        headers = {"Retry-After": "5"},
    )


def _matches_any(requested: str, candidates) -> bool:
    """Repo ids match case-insensitively; paths stay case-sensitive, or foo.gguf and Foo.gguf merge."""
    from core.inference.model_identity import matches_any
    return matches_any(requested, candidates)


_TRAINED_CHECKPOINT = re.compile(r"checkpoint-\d+")


def _trained_run_dir(model: Optional[str]) -> Optional[str]:
    """The outputs folder a fine-tuning job names as ``<run>`` or ``<run>/checkpoint-<step>``."""
    from utils.paths import outputs_root

    if not isinstance(model, str) or "\\" in model:
        return None
    parts = model.split("/")
    if len(parts) > 2 or (len(parts) == 2 and not _TRAINED_CHECKPOINT.fullmatch(parts[1])):
        return None
    if any(part in ("", ".", "..") or part != os.path.basename(part) for part in parts):
        return None
    try:
        run_dir = outputs_root().joinpath(*parts)
        return str(run_dir) if run_dir.is_dir() else None
    except (OSError, ValueError):
        return None


def _resolve_trained_run_request(request) -> bool:
    """Rewrites a run or checkpoint name on a load / unload request to its folder."""
    trained = _trained_run_dir(request.model_path)
    if not trained:
        return False
    from hub.utils.host_paths import note_resolved_handle

    note_resolved_handle(request.model_path, trained)
    request.model_path = trained
    return True


def _looks_like_local_path(value: str) -> bool:
    """A filesystem path rather than a repo id, so case matters."""
    from core.inference.model_identity import looks_like_path
    return looks_like_path(value, strict = True)


def _norm_path(value: str) -> str:
    from core.inference.model_identity import path_key
    return path_key(value)


def _resident_quant_is(variant: Optional[str], base: Optional[str] = None) -> bool:
    """Whether the loaded GGUF is that exact quant."""
    resident = getattr(get_llama_cpp_backend(), "hf_variant", None) or ""
    return bool(variant) and _same_local_build(base, resident, variant)


def _same_local_build(base: Optional[str], resident: str, wanted: str) -> bool:
    from core.inference.local_model_resolver import local_gguf_same_build
    return local_gguf_same_build(base, resident, wanted)


def _blob_identity(identity: Optional[tuple]) -> Optional[tuple]:
    """A load identity reduced to (device, inode, size, mtime): link, hardlink and blob then match."""
    return tuple(part[-4:] for part in identity) if identity else None


def _ollama_public_id(ref: str) -> Optional[str]:
    try:
        return ollama_model_ref_public_id(ref)
    except (OSError, ValueError):
        return None


def _ollama_source_identity(ref: str) -> Optional[tuple]:
    """Blob identity of every file *ref*'s manifest names now, projector included, or None."""
    from core.inference.llama_cpp import LlamaCppBackend
    from hub.services.models.ollama import ollama_model_ref_files

    try:
        model_path, projector_path = ollama_model_ref_files(ref)
        return _blob_identity(
            LlamaCppBackend._gguf_load_source_identity(model_path, projector_path)
        )
    except (OSError, ValueError):
        return None


def _resident_is_still_tagged(ref: str, llama_backend) -> bool:
    # The load identity survives a failed load, so it describes a resident model only while one is.
    if not getattr(llama_backend, "is_loaded", False):
        return False
    source = _ollama_source_identity(ref)
    loaded = _blob_identity(getattr(llama_backend, "_gguf_load_identity", None))
    return bool(source and source == loaded) and _same_ollama_system(ref, llama_backend)


def _same_ollama_system(ref: str, llama_backend) -> bool:
    # Tags sharing blobs can carry different SYSTEM layers; only the resident tag's is applied.
    try:
        wanted = ollama_model_ref_system_prompt(ref)
    except (OSError, ValueError):
        wanted = ""
    return wanted == _resident_ollama_system_prompt(llama_backend)


def _ollama_request_is_resident(requested: str, llama_backend) -> bool:
    """Whether *requested*'s blobs are the resident ones. Reads the built index, never a scan."""
    identifier = getattr(llama_backend, "model_identifier", None)
    if not identifier or not is_ollama_manifest_ref(identifier):
        return False
    if is_ollama_manifest_ref(requested):
        return _resident_is_still_tagged(requested, llama_backend)
    from core.inference.local_model_resolver import resolve_local_gguf

    try:
        load_path = (resolve_local_gguf(requested, allow_scan = False) or (None,))[0]
    except Exception as e:
        logger.debug("inference.ollama_alias_resolve_failed: %s", e)
        return False
    return bool(
        load_path
        and is_ollama_manifest_ref(load_path)
        and _resident_is_still_tagged(load_path, llama_backend)
    )


def _resolves_to_resident(
    load_path: Optional[str],
    *,
    llama_only: bool = False,
    exact_only: bool = False,
) -> bool:
    """llama_only drops Transformers (no quant identity); exact_only drops directory-prefix matches."""
    if not load_path:
        return False
    target = _norm_path(load_path)
    llama_backend = get_llama_cpp_backend()
    # A reference and the .gguf link the picker loaded share no spelling, so only the blobs decide.
    if is_ollama_manifest_ref(load_path):
        return _resident_is_still_tagged(load_path, llama_backend)
    orchestrator_model = (
        None if llama_only else getattr(get_inference_backend(), "active_model_name", None)
    )
    for candidate in (
        getattr(llama_backend, "gguf_path", None)
        if getattr(llama_backend, "is_loaded", False)
        else None,
        getattr(llama_backend, "model_identifier", None)
        if getattr(llama_backend, "is_loaded", False)
        else None,
        orchestrator_model,
    ):
        if not candidate:
            continue
        current = _norm_path(candidate)
        if current == target:
            return True
        # Non-GGUF loads from its own directory, so nested rows are different weights.
        if exact_only or (candidate is orchestrator_model and orchestrator_model is not None):
            continue
        if current.startswith(f"{target}/"):
            # Innermost indexed model owns the file, so /models/A is not answered with A/sub/B; with no nested model indexed, keep matching.
            owner = _innermost_indexed_owner(current)
            if owner is None or owner == target:
                return True
            continue
        if target.startswith(f"{current}/"):
            return True
    return False


def _classify_and_probe_residency(
    load_path: str, alias: Optional[str], llama_only: bool
) -> tuple[bool, bool]:
    """A non-GGUF checkpoint must not match resident models through the GGUF directory-prefix rules."""
    from core.inference.local_model_resolver import local_target_is_gguf

    is_gguf = local_target_is_gguf(load_path, alias)
    return is_gguf, _resolves_to_resident(load_path, llama_only = llama_only, exact_only = not is_gguf)


def _validated_target_is_resident(
    request: "ValidateModelRequest",
    *,
    model_identifier: str,
    config,
    is_gguf: bool,
    native_grant_backed: bool,
) -> bool:
    """Judges the artifact validation resolved, not the spelling asked; a lease picks file and variant."""
    if is_ollama_manifest_ref(request.model_path):
        return _resolves_to_resident(request.model_path, llama_only = is_gguf)
    if native_grant_backed or not is_gguf:
        target = model_identifier
    else:
        from hub.utils.gguf import resolve_local_gguf_path
        target = config.gguf_file or resolve_local_gguf_path(model_identifier, request.gguf_variant)
    return _resolves_to_resident(target, llama_only = is_gguf, exact_only = True)


def _innermost_indexed_owner(path: str) -> Optional[str]:
    """Longest catalog-listed model path containing *path*, or None if none does."""
    best = None
    for info in _account_catalog_cache()["models"] or ():
        listed = getattr(info, "path", None)
        if not listed:
            continue
        normalized = _norm_path(listed)
        if path == normalized or path.startswith(f"{normalized}/"):
            if best is None or len(normalized) > len(best):
                best = normalized
    return best


async def _reject_unservable_model(
    requested_model: Optional[str],
    fastapi_request: Optional[Request],
    *,
    switch_kind: str = "audio",
) -> None:
    """Namespace decides nothing: refuses only an explicit quant or a model present locally."""
    from core.inference.openai_auto_download import (
        looks_like_gguf_hub_repo_id,
        looks_like_quant,
        split_model_ref,
    )

    if (
        not isinstance(requested_model, str)
        or not requested_model.strip()
        or requested_model == _RELOAD_ONLY_MODEL
    ):
        return
    base, variant = split_model_ref(requested_model)
    quantified = looks_like_quant(variant)
    gguf_hub_repo = looks_like_gguf_hub_repo_id(base)
    from core.inference.local_model_resolver import (
        index_is_built,
        local_gguf_pinned_variant,
        local_gguf_torn_only,
        local_gguf_withheld,
        recently_downloaded,
        resolve_local_gguf,
        warm_index_soon,
    )
    from utils.openai_auto_switch_settings import get_openai_auto_switch_enabled
    from core.inference.npu_backend import is_npu_model_path

    if is_npu_model_path(requested_model) and not await asyncio.to_thread(
        _loaded_satisfies, requested_model
    ):
        message = (
            f"The NPU model '{requested_model}' is not loaded. Load it in Unsloth Studio, or turn "
            "on 'Switch model by request' under Settings > API to load it from a request."
        )
        path = getattr(getattr(fastapi_request, "url", None), "path", None)
        raise HTTPException(
            status_code = 404,
            detail = (
                error_body_for_path(
                    path, message, status = 404, code = "model_not_found", param = "model"
                )
                if isinstance(path, str)
                else message
            ),
        )
    if (
        _names_audio_cpp_model(requested_model)
        and not get_openai_auto_switch_enabled()
        and not await asyncio.to_thread(_loaded_satisfies, requested_model)
    ):
        # The resolver and the Hub id check never see these ids; without this the route
        # answers a bare "load a model first".
        from core.inference.ensure_model import not_resident_with_switch_off

        path = getattr(getattr(fastapi_request, "url", None), "path", None)
        kind = "tts" if switch_kind == "tts" else "audio"
        raise not_resident_with_switch_off(kind, requested_model).http_exception(path)

    still_indexing = torn = trained = False
    try:
        if await asyncio.to_thread(_loaded_satisfies, requested_model):
            return
        if not (
            get_llama_cpp_backend().is_loaded
            or getattr(await asyncio.to_thread(get_inference_backend), "active_model_name", None)
            or _resident_npu_model() is not None
        ):
            return
        # Do not scan here; a cold index only costs evidence and the gate fails safe.
        if index_is_built():
            warm_index_soon()
            resolved = resolve_local_gguf(requested_model, allow_scan = False)
        else:
            # Nothing cached: pay one bounded scan off the loop rather than answer with the resident.
            try:
                resolved = await asyncio.wait_for(
                    asyncio.to_thread(resolve_local_gguf, requested_model),
                    _COLD_INDEX_WAIT_S,
                )
            except (TimeoutError, asyncio.TimeoutError):
                # Still scanning, so the name is unknown: answer not yet, never guess the resident model.
                warm_index_soon()
                still_indexing = True
                resolved = None
        if resolved is not None:
            # canonical even for a quant-shaped key: a saved build key can be re-keyed
            pinned_variant = local_gguf_pinned_variant(requested_model, allow_scan = False)
            if pinned_variant is not None:
                variant = pinned_variant
                quantified = True
        elif local_gguf_withheld(requested_model):
            # names a build that cannot be served, so no sibling may answer for it
            quantified = True
        # A manual load stores the on-disk path the resolver advertises under an alias,
        # so match on the path too. Quants of one repo share a directory, so the path
        # alone cannot tell them apart: without the variant check an explicit :Q8_0
        # would be answered by a resident Q4_K_M.
        # Off-loop: reads the Transformers singleton, and the llama.cpp short-circuits above
        # skip the offloaded reads, so on a restart this built the singleton on the loop.
        # the resolver's colon base: split_model_ref keeps a slash-qualified pin whole
        index_base = requested_model.rpartition(":")[0] or base
        resolved_is_resident = (
            resolved is not None
            and (
                await asyncio.to_thread(
                    _classify_and_probe_residency, resolved[0], resolved[2], quantified
                )
            )[1]
        )
        if resolved_is_resident and (not quantified or _resident_quant_is(variant, index_base)):
            return
        downloaded = resolved is not None
        # /v1/models may have advertised this id off its own scan while the index is cold.
        advertised_alias = requested_model
        advertised = _advertised_local_path(requested_model)
        if advertised is None:
            advertised_alias = base
            advertised = _advertised_local_path(base)
        # classified from the advertised path itself, since a resolver miss left the pair above safe.
        advertised_is_resident = (
            advertised is not None
            and (
                await asyncio.to_thread(
                    _classify_and_probe_residency, advertised, advertised_alias, quantified
                )
            )[1]
        )
        if advertised_is_resident and (not quantified or _resident_quant_is(variant, index_base)):
            return
        # The exact ref may miss on the quant alone, so ask about the repo too.
        here = (
            downloaded
            or advertised is not None
            # Just landed, so no scan has indexed it yet and neither of the above sees it.
            or recently_downloaded(base)
            or (variant is not None and resolve_local_gguf(base, allow_scan = False) is not None)
        )
        # Torn split sets are kept out of the index, but the name is still ours, not a foreign label.
        torn = (
            not here
            and base.strip().count("/") == 1
            and await asyncio.to_thread(local_gguf_torn_only, base)
        )
        trained = (
            not here and await asyncio.to_thread(_trained_run_dir, requested_model) is not None
        )
        here = here or torn or trained
        switchable = downloaded and get_openai_auto_switch_enabled()
    except HTTPException:
        # A refusal decided above must propagate, not fall through to the resident model.
        raise
    except Exception as exc:
        # Cannot verify: refuse only an explicit quant; this path cannot tell missing from broken scan.
        logger.debug("unservable-model check failed for %r: %s", requested_model, exc)
        if not quantified:
            return
        downloaded = here = switchable = torn = trained = False
    if still_indexing:
        _raise_still_indexing(requested_model, fastapi_request)
    if gguf_hub_repo and not (quantified or here):
        # Only decisive against a resident with a hub-style id; directory loads use bare names.
        gguf_hub_repo = await asyncio.to_thread(_resident_id_is_namespaced)
    if not (quantified or here or gguf_hub_repo):
        return
    if (
        switchable
        and fastapi_request is not None
        and await _keyless_caller_held_back(fastapi_request)
    ):
        # Switching is on but not for this caller, so a retry can never succeed.
        status_code, code = 404, "model_not_found"
        message = (
            f"The model '{requested_model}' is downloaded but not loaded, and keyless API "
            "access can only use the loaded model. Send an Unsloth API key to switch "
            "models by request, or load it in Unsloth Studio."
        )
    elif switchable:
        # On disk and switching allowed, so the swap failed: the resident model is wrong weights.
        status_code, code = 503, "model_switch_failed"
        message = (
            f"The model '{requested_model}' is downloaded, but this server could not "
            "switch to it. Retry shortly, or load it in Unsloth Studio."
        )
    elif torn:
        status_code, code = 404, "model_not_found"
        message = (
            f"The model '{requested_model}' is only partly downloaded on this server, so it "
            "cannot be served. Finish the download in Unsloth Studio."
        )
    elif trained:
        status_code, code = 404, "model_not_found"
        message = (
            f"The fine-tuned model '{requested_model}' is not loaded. Load it in Unsloth "
            "Studio, or with POST /api/inference/load, then retry."
        )
    elif downloaded:
        status_code, code = 404, "model_not_found"
        message = (
            f"The model '{requested_model}' is downloaded but not loaded, and "
            "'Switch model by request' is off, so this server can only serve the "
            "loaded model. Turn it on in Unsloth Studio under Settings > API."
        )
    else:
        status_code, code = 404, "model_not_found"
        try:
            message = await _unavailable_model_message(requested_model)
        except Exception as exc:
            # Only the wording is uncertain; the mismatch is already established.
            logger.debug("unavailable-model diagnosis failed for %r: %s", requested_model, exc)
            message = f"The model '{requested_model}' is not the model this server is serving."
    path = getattr(getattr(fastapi_request, "url", None), "path", None)
    raise HTTPException(
        status_code = status_code,
        detail = (
            error_body_for_path(path, message, status = status_code, code = code, param = "model")
            if isinstance(path, str)
            else message
        ),
        headers = {"Retry-After": "5"} if status_code == 503 else None,
    )


async def _require_named_model_access(
    named_model: str, fastapi_request: Optional[Request] = None
) -> None:
    """Authorize a named model via the account catalog, or an uncached Hub ref via caller token."""
    trained = await asyncio.to_thread(_trained_run_dir, named_model)
    if trained is not None:
        # a run name is no Hub id: the Hub allowlist would refuse it, so authorize the folder
        await asyncio.to_thread(account_access.require_model_access, trained)
        return
    try:
        await asyncio.to_thread(account_access.require_model_access, named_model)
        return
    except HTTPException as refusal:
        if refusal.status_code != 404:
            raise
    from core.inference.openai_auto_download import split_model_ref

    alias = (split_model_ref(named_model)[0] or "").strip().lower()
    if alias:
        await _cached_local_catalog()
        if await asyncio.to_thread(_own_local_model_for_alias, alias) is not None:
            return
        # split_model_ref keeps a quant-directory build pin (custom:Q4_K_M/beta-Q4_K_M) whole
        from core.inference.local_model_resolver import local_gguf_pinned_variant

        pinned_base = named_model.rpartition(":")[0].strip().lower()
        if (
            pinned_base
            and pinned_base != alias
            and await asyncio.to_thread(local_gguf_pinned_variant, named_model) is not None
            and await asyncio.to_thread(_own_local_model_for_alias, pinned_base) is not None
        ):
            return
    if await _caller_token_authorizes_download(named_model, fastapi_request):
        return
    raise HTTPException(status_code = 404, detail = "Model not found")


async def _caller_token_authorizes_download(
    named_model: str, fastapi_request: Optional[Request]
) -> bool:
    """Whether the caller's own Hub token authorizes fetching an uncached Hub reference."""
    from core.inference.openai_auto_download import is_downloadable_ref, split_model_ref
    from utils.openai_auto_switch_settings import get_openai_auto_download_enabled

    if fastapi_request is None or not get_openai_auto_download_enabled():
        return False
    reference = named_model.strip()
    if reference.startswith(("./", "../", "~", "/")) or not is_downloadable_ref(reference):
        return False
    # Only the caller's own token, never the server's ambient one.
    hf_token = _auto_download_hf_token(fastapi_request)
    if not hf_token:
        return False
    try:
        await asyncio.to_thread(
            account_access.authorize_download, split_model_ref(reference)[0], "model", hf_token
        )
    except HTTPException:
        return False
    return True


def _own_local_model_for_alias(alias: str) -> Optional[str]:
    for info in _account_catalog_cache()["models"] or ():
        cid = getattr(info, "model_id", None) or public_model_id(getattr(info, "id", None))
        path = getattr(info, "path", None)
        if not cid or not path or cid.strip().lower() != alias:
            continue
        if account_access.model_visible(path):
            return path
    return None


def _names_audio_cpp_model(requested_model: Optional[str]) -> bool:
    """No I/O: an audio.cpp umbrella id, legacy key or id this process has resolved."""
    from core.inference.audio_cpp_models import looks_like_audio_cpp
    return isinstance(requested_model, str) and looks_like_audio_cpp(requested_model)


def _audio_cpp_switch_target(requested_model: Optional[str]) -> Optional[tuple]:
    """Answered from the HF cache alone: an umbrella folder id cannot be keyed by the local index, and a repo GGUF would otherwise reach llama-server."""
    from core.inference import audio_cpp_files
    from core.inference.audio_cpp_models import parse_identifier, resolve, split_variant_ref
    from core.inference.audio_cpp_server import model_runtime_problem

    if not isinstance(requested_model, str):
        return None
    base, _variant = split_variant_ref(requested_model)
    if parse_identifier(base) is None:
        return None
    try:
        model = resolve(requested_model, network = False)
    except Exception:  # noqa: BLE001 - not resolvable from the cache: not a switch target
        return None
    if model is None or model.audio_type is None or not audio_cpp_files.is_downloaded(model):
        return None
    # Refuse before the switch evicts the resident model.
    problem = model_runtime_problem(model)
    if problem:
        from core.inference.audio_cpp_failures import problem_http_exception
        raise problem_http_exception(problem, model)
    return (model.id, model.variant.key, model.id, False)


async def _refuse_unservable_npu_switch(
    named_model: str,
    fastapi_request: Request,
    *,
    gguf_only: bool,
    needs_vision: bool,
    needs_audio: bool,
    rejection_prefix: str,
    request_check: Optional[Callable[[Any], None]] = None,
) -> None:
    """400 for a request naming an NPU model that could not serve it once loaded.

    ``request_check`` runs the serving route's own checks against the target's catalog entry.
    """
    from core.inference.npu_backend import NpuError, get_npu_backend, model_id_from_path

    message = None
    if gguf_only:
        message = (
            f"The NPU model '{named_model}' serves /v1/chat/completions only. "
            "Load a GGUF model to use this endpoint."
        )
    elif needs_audio:
        message = f"{rejection_prefix}The NPU model '{named_model}' takes no audio or video input."
    elif (needs_vision or request_check is not None) and not await asyncio.to_thread(
        _loaded_satisfies, named_model
    ):
        try:
            model = await asyncio.to_thread(
                get_npu_backend().loadable_model, model_id_from_path(named_model)
            )
        except NpuError:
            model = None  # Not downloaded or unknown: the load reports that itself.
        if model is not None and needs_vision and not model.vision:
            message = f"{rejection_prefix}The NPU model '{named_model}' cannot read images."
        elif model is not None and request_check is not None:
            request_check(model)
    if message is None:
        return
    path = getattr(getattr(fastapi_request, "url", None), "path", None)
    raise HTTPException(
        status_code = 400,
        detail = (
            error_body_for_path(path, message, status = 400, code = "invalid_value", param = "model")
            if isinstance(path, str)
            else message
        ),
    )


async def _auto_switch_npu_model(
    named_model: str, fastapi_request: Request, current_subject: str, *, claim_resident: bool
) -> None:
    """Load a downloaded ``lemonade:<id>`` model a request names.

    The caller has checked auto-switch is on. Same lock, gates, waiter count, cancellation and
    deferred claim as a GGUF switch.
    """
    from core.inference.gpu_arbiter import MultiModelAlwaysRefusal, require_no_foreign_generations
    from core.inference.llama_keepwarm import inference_lifecycle_gate, model_load_gate
    from core.inference.npu_flm_args import NPU_FLM_FIELDS
    from utils.openai_auto_switch_settings import get_model_override, resolve_fit_max_seq_length

    if await asyncio.to_thread(_loaded_satisfies, named_model):
        return
    override = get_model_override(named_model)
    max_seq_length = resolve_fit_max_seq_length(override, is_gguf = False)
    flm_fields = {key: override[key] for key in NPU_FLM_FIELDS if override.get(key) is not None}
    cancel_event = getattr(getattr(fastapi_request, "state", None), "generation_cancel_event", None)

    def _raise_if_cancelled() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise HTTPException(status_code = 409, detail = "Generation cancelled")

    _raise_if_cancelled()
    switch_path = getattr(getattr(fastapi_request, "url", None), "path", None)
    # Counted as a queued switch, so another switch's drain does not wait on this request.
    key = _switch_key(named_model, None)
    _note_switch_waiter(key, 1)
    try:
        async with _auto_switch_lock():
            await _acquire_swap_gate()
            try:
                async with model_load_gate(), inference_lifecycle_gate():
                    # Re-read under the gate: another request may have loaded it while this one waited.
                    if await asyncio.to_thread(_loaded_satisfies, named_model):
                        return
                    # Again under the gates: a chat model can have loaded since the preflight.
                    _refuse_unless_any_load("llm", named_model, fastapi_request)
                    require_no_foreign_generations(path = switch_path)
                    prior_marker = _get_preview_resident()
                    loaded_ok = False
                    try:
                        await _load_model_impl(
                            LoadRequest(
                                model_path = named_model,
                                max_seq_length = max_seq_length or 0,
                                **flm_fields,
                            ),
                            fastapi_request,
                            current_subject,
                            current_request_counted = True,
                            **(
                                {"load_cancel_event": cancel_event}
                                if cancel_event is not None
                                else {}
                            ),
                        )
                        loaded_ok = True
                        _raise_if_cancelled()
                    except MultiModelAlwaysRefusal as exc:
                        raise exc.as_http_exception(switch_path) from exc
                    finally:
                        if not claim_resident:
                            # Preview-owned until the route's 2xx claims it, so a later rejection
                            # leaves it evictable, as in the GGUF switch.
                            if loaded_ok or _loaded_slot_ident() == named_model:
                                _set_preview_resident(_loaded_slot_ident())
                            else:
                                _set_preview_resident(prior_marker)
            finally:
                # Deregister before releasing the gate, as the GGUF switch does.
                _note_switch_waiter(key, -1)
                key = None
                _auto_switch_process_lock.release()
    finally:
        if key is not None:
            _note_switch_waiter(key, -1)


def _chat_model_resident(*, kept: bool = True) -> bool:
    """A chat, speech or NPU model is loaded in the primary, or (``kept``) beside it."""
    if _llama_cpp_backend.is_active or getattr(get_llama_cpp_backend(), "is_loaded", False):
        return True
    if _resident_npu_model() is not None or (kept and model_slots.slots):
        return True
    return bool(getattr(_peek_inference_backend(), "active_model_name", None))


def _refuse_unless_any_load(kind: str, model: Optional[str], fastapi_request) -> None:
    """A load whose effect on the serving model is not known yet (an NPU swap, a download)."""
    from core.inference.ensure_model import ensure_load

    if _loads_anything():
        return
    path = getattr(getattr(fastapi_request, "url", None), "path", None)
    ensure_load(
        kind = kind,
        model = model,
        beside = False,
        unloads_chat = _chat_model_resident(),
        path = path,
    )


def _switch_loads_beside(target_speaks: Callable[[], bool]) -> bool:
    """Under Keep multiple models loaded, a speech model loads beside a text one (or the reverse); the same kind replaces."""
    from utils.multi_model_settings import get_multi_model_enabled

    if not get_multi_model_enabled():
        return False
    if _llama_cpp_backend.is_active:
        return target_speaks() != bool(getattr(_llama_cpp_backend, "_is_audio", False))
    orchestrator = _peek_inference_backend()
    active = getattr(orchestrator, "active_model_name", None)
    if not active or getattr(orchestrator, "_managed_engine", None) is not None:
        return False
    info = orchestrator.models.get(active, {})
    return target_speaks() != bool(info.get("is_audio") and info.get("audio_type") != "whisper")


async def _npu_path_for_display_name(
    requested_model: Optional[str],
    fastapi_request: Request,
    serves_npu: bool = True,
) -> Optional[str]:
    """``lemonade:<id>`` for the NPU model name the app shows (``Qwen3-0.6B-NPU2`` or its
    ``FastFlowLM/`` repo); any other name is returned unchanged."""
    from core.inference.npu_backend import (
        NpuError,
        get_npu_backend,
        looks_like_npu_display_name,
    )

    if not looks_like_npu_display_name(requested_model):
        return requested_model
    npu = get_npu_backend()
    if not npu.hardware().get("supported"):
        return requested_model
    from core.inference.load_policy import LoadPolicy, current_load_policy, owner_chat_loads_beside
    from utils.openai_auto_switch_settings import get_openai_auto_switch_enabled

    # Reading the catalog starts the runtime, so only a request that could load may start it:
    # the credential's policy as _refuse_unless_any_load reads it, then the switch settings.
    policy = current_load_policy()
    scope = getattr(fastapi_request, "scope", None)
    may_load = (
        serves_npu
        and (
            policy is LoadPolicy.ANY
            or (policy is LoadPolicy.BESIDE_ONLY and not _chat_model_resident())
        )
        and not (isinstance(scope, dict) and scope.get(LOADED_MODELS_ONLY_SCOPE_KEY))
        and not account_access.managed_account()
        and not _auto_switch_opted_out(fastapi_request)
        and (
            get_openai_auto_switch_enabled()
            or _model_switch_allowed_for_request(fastapi_request)
            or owner_chat_loads_beside()
        )
        and not await _keyless_caller_held_back(fastapi_request)
    )
    if account_access.managed_account():
        # The NPU is the owner's; a managed caller only reaches the model already loaded.
        loaded = _resident_npu_model()
        if loaded is not None and loaded.answers_to(requested_model):
            return loaded.model_path
        return requested_model
    path = getattr(getattr(fastapi_request, "url", None), "path", None)

    def _refuse(status: int, message: str, code: str) -> HTTPException:
        return HTTPException(
            status_code = status,
            detail = (
                error_body_for_path(path, message, status = status, code = code, param = "model")
                if isinstance(path, str)
                else message
            ),
        )

    try:
        resolved = await asyncio.to_thread(
            npu.model_path_for_name, requested_model, start_runtime = may_load
        )
    except NpuError as exc:
        raise _refuse(400, str(exc), "invalid_value") from None
    if resolved:
        return resolved
    if not await asyncio.to_thread(npu.can_run):
        return requested_model
    # This host runs the NPU, so the name is an NPU model's: never answered by another model.
    if may_load:
        message = (
            f"No NPU model is named '{requested_model}'. GET /api/npu/models lists them, "
            "with the name Unsloth Studio shows in hf_repo."
        )
    else:
        message = (
            f"The NPU model '{requested_model}' is not loaded. Load it in Unsloth Studio, or turn "
            "on 'Switch model by request' under Settings > API to load it from a request."
        )
    raise _refuse(404, message, "model_not_found")


@_serves_alias_load_settings
async def _maybe_auto_switch_model(
    requested_model: Optional[str],
    fastapi_request: Request,
    current_subject: str,
    *,
    require_vision: bool = False,
    require_image: bool = True,
    modality_label: str = "image or audio",
    rejection_prefix: str = "",
    claim_resident: bool = True,
    require_audio_input: bool = False,
    require_video: bool = False,
    gguf_only: bool = False,
    gguf_only_reason: Optional[str] = None,
    audio_cpp_ok: bool = True,
    audio_preflight: Optional[dict] = None,
    image_preflight: Optional[dict] = None,
    require_speech: bool = False,
    require_audio_workflow: Optional[str] = None,
    speech_budget: Optional[dict] = None,
    tool_images_only: bool = False,
    serves_npu: bool = False,
    npu_request_check: Optional[Callable[[Any], None]] = None,
    gguf_target_check: Optional[Callable[[], None]] = None,
) -> None:
    """Load a downloaded local model named by an OpenAI request when auto-switch is on.

    Covers both formats this server can serve from disk: a GGUF through llama.cpp
    and a non-GGUF checkpoint (safetensors, MLX) through the inference orchestrator.
    No-op unless enabled and ``requested_model`` resolves to a downloaded local
    model different from the loaded one. Unknown names fall through (drop-in
    compat); a miss only reaches the network when auto-download is also on, and
    even then only for ``namespace/name`` ids. ``require_vision`` rejects a swap
    to a target that cannot accept the request's input before it runs, so an image
    or audio request can't evict the resident model only to 400 afterwards.
    ``claim_resident`` claims a resident model the request adopts (clears the preview
    marker) at the no-load exits; a route that still has its own capability/backend
    checks that can reject (e.g. GGUF-only /v1/completions, /audio/generate) passes
    ``False`` and claims itself only after those checks pass, so a later rejection
    can't strand a preview-owned model as Unsloth-owned. ``require_image`` makes that
    rejection modality-aware for a GGUF, whose one projector carries both, and
    ``require_audio_input`` covers a non-GGUF checkpoint, which declares the two
    separately, and ``require_video`` asks a non-GGUF target for a video placeholder
    token. ``modality_label`` names the inputs attached, so the
    rejection does not report a modality the request never carried. ``gguf_only``
    marks an endpoint that reads llama.cpp alone, where loading a non-GGUF model
    would unload the resident one and leave the handler with nothing to serve;
    ``gguf_only_reason`` replaces its refusal message when the request, not the
    endpoint, is what only llama.cpp can serve. ``audio_preflight`` carries an audio upload whose format-dependent
    checks only the resolved target can decide; see
    :func:`_preflight_audio_for_switch`. ``image_preflight`` does the same for
    non-GGUF image count and byte validation. ``require_audio_workflow`` refuses a target that
    cannot run that Audio page workflow (``separate``, ``clone``...). ``serves_npu`` marks
    the chat route, the only one an NPU model serves; ``npu_request_check``
    refuses a request an NPU target would reject once loaded, given its catalog entry.
    """
    # A text-only GGUF reads tool-result images as a note, so only audio or video needs its mmproj.
    gguf_requires_vision = (
        (require_audio_input or require_video) if tool_images_only else require_vision
    )
    requested_model = await _npu_path_for_display_name(
        requested_model, fastapi_request, serves_npu = serves_npu
    )
    # The reload-only sentinel means an omitted model, not a name.
    named_model = requested_model if requested_model != _RELOAD_ONLY_MODEL else None
    # What a refused load asks the user to load, and on which page.
    switch_kind = (
        "audio" if require_audio_workflow == "music" else "tts" if require_speech else "llm"
    )
    held = routed_slot.get()
    if (
        requested_model == _RELOAD_ONLY_MODEL
        and held in model_slots.visible()
        and not _auto_switch_opted_out(fastapi_request)
    ):
        # A later step of a run this task already routed (music speaks through the TTS core).
        routed = held
    else:
        # The public preview serves its pinned checkpoint only, never a model kept alongside.
        routed = await _route_to_extra_slot(
            None if _auto_switch_opted_out(fastapi_request) else named_model
        )
    if account_access.managed_account():
        if named_model:
            await _require_named_model_access(named_model, fastapi_request)
        elif account_access.resident_hidden("chat", _loaded_slot_ident()):
            raise HTTPException(status_code = 404, detail = "Model not found")
    if routed is not None:
        return

    async def _refuse_foreign_resident() -> None:
        """Serve a named model only if the resident is the caller's own, or answers to the name
        and is itself a model the caller may load."""
        if not named_model or not account_access.managed_account():
            return
        if not account_access.resident_hidden("chat", _loaded_slot_ident()):
            return
        if await asyncio.to_thread(_loaded_identity_satisfies, named_model):
            # The name was authorized, not the resident: a caller's own file can carry any id.
            resident = _loaded_slot_ident()
            try:
                await asyncio.to_thread(account_access.require_model_access, resident)
                await asyncio.to_thread(_require_loaded_base_access)
            except HTTPException as refusal:
                # A Hub resident the caller's own token can fetch is theirs to use as well.
                if refusal.status_code != 404:
                    raise
                resident_reference = str(resident or "")
                cached_repo = await asyncio.to_thread(
                    account_access.cached_model_repo, resident_reference
                )
                if not await _caller_token_authorizes_download(
                    cached_repo or resident_reference, fastapi_request
                ):
                    raise
            return
        raise HTTPException(status_code = 404, detail = "Model not found")

    from utils.openai_auto_switch_settings import (
        get_openai_auto_switch_enabled,
        get_model_override,
        idle_unload_is_configured,
        model_override_load_kwargs,
    )
    from core.inference.local_model_resolver import (
        local_gguf_companion_roots,
        local_gguf_pinned_variant,
        local_gguf_companion_state,
        local_target_is_gguf,
        resolve_local_gguf_for_switch,
        resolve_trusted_cached_local_gguf,
        warm_index_soon,
    )
    from utils.security.remote_code_approvals import approved_local_fingerprint
    from core.inference.llama_keepwarm import (
        get_last_unloaded_intent,
        get_last_unloaded_model,
        inference_lifecycle_gate,
        model_load_gate,
        note_admitted_inference,
        preview_swapped_since_entry,
        stash_is_mlx,
    )

    generation_cancel_event = getattr(
        getattr(fastapi_request, "state", None),
        "generation_cancel_event",
        None,
    )
    caller_hf_token = _auto_download_hf_token(fastapi_request)

    def _raise_if_generation_cancelled() -> None:
        if generation_cancel_event is not None and generation_cancel_event.is_set():
            raise HTTPException(status_code = 409, detail = "Generation cancelled")

    # Count in the admitted-inference tally the preview busy guard uses, not raw _inflight.
    _swap_scope = getattr(fastapi_request, "scope", None)
    note_admitted_inference(_swap_scope)
    # Reject if a preview swapped checkpoints since entry; never serve its model. Here, not middleware, so external providers are not refused.
    if preview_swapped_since_entry(_swap_scope):
        raise HTTPException(
            status_code = 503,
            detail = "A preview is loading a model. Please retry shortly.",
            headers = {"Retry-After": "1"},
        )

    # Treat a non-string model (e.g. {"model": 123} on a raw-body endpoint) as
    # absent so it falls through instead of raising in the membership checks below.
    if not isinstance(requested_model, str) or not requested_model:
        # Omitted model on a non-preview call uses the resident one, so claim it; previews keep ownership.
        if claim_resident:
            _claim_slot_for_non_preview(fastapi_request)
        return
    # Preview route opts out so callers cannot switch away from the pinned checkpoint.
    if _auto_switch_opted_out(fastapi_request):
        return
    if (
        named_model
        and isinstance(_swap_scope, dict)
        and _swap_scope.get(LOADED_MODELS_ONLY_SCOPE_KEY)
    ):
        # A named model not routed to a kept slot: only the resident may answer, under the same
        # access check. An omitted one (the reload-only sentinel) keeps the path below.
        if not await asyncio.to_thread(_loaded_identity_satisfies, named_model):
            raise HTTPException(status_code = 404, detail = "Model not found")
        await _refuse_foreign_resident()
        if claim_resident:
            _claim_slot_for_non_preview(fastapi_request)
        return
    from core.inference.load_policy import owner_chat_loads_beside

    auto_switch_on = (
        get_openai_auto_switch_enabled()
        or _model_switch_allowed_for_request(fastapi_request)
        or owner_chat_loads_beside()
    )

    def _refuse_non_gguf_endpoint() -> None:
        """Refuse a switch target this endpoint cannot serve.

        Raised only for a target the resolver found and that is not already serving:
        a resident non-GGUF model reaches the handler's own error instead, since no
        swap is pending to refuse.
        """
        message = gguf_only_reason or (
            f"This endpoint serves GGUF models only, and '{requested_model}' is not one. "
            "Use /v1/chat/completions for this model."
        )
        # error_body_for_path: Anthropic routes reach this too.
        path = getattr(getattr(fastapi_request, "url", None), "path", None)
        raise HTTPException(
            status_code = 400,
            detail = (
                error_body_for_path(path, message, status = 400, code = "invalid_value", param = "model")
                if isinstance(path, str)
                else message
            ),
        )

    # configured, not effective: residency zeroes the TTL, and the stash still has to restore.
    if not auto_switch_on and not idle_unload_is_configured():
        # Reject before claiming the slot.
        await _reject_unservable_model(requested_model, fastapi_request, switch_kind = switch_kind)
        await _refuse_foreign_resident()
        # Auto-switch off: this non-preview turn uses the resident model, claim it.
        if claim_resident:
            _claim_slot_for_non_preview(fastapi_request)
        return

    # Check resident state before the filesystem index; rebuilding it can take seconds.
    if (
        auto_switch_on
        and await asyncio.to_thread(_loaded_identity_satisfies, requested_model)
        and not _alias_reload_due(fastapi_request)
    ):
        await _refuse_foreign_resident()
        warm_index_soon()
        if claim_resident:
            _claim_slot_for_non_preview(fastapi_request)
        return

    keyless_held_back = await _keyless_caller_held_back(fastapi_request)
    if auto_switch_on and keyless_held_back:
        auto_switch_on = False
        if not idle_unload_is_configured():
            await _reject_unservable_model(
                requested_model, fastapi_request, switch_kind = switch_kind
            )
            return

    from core.inference.npu_backend import is_npu_model_path

    if auto_switch_on and named_model and is_npu_model_path(named_model):
        # Refused before the switch, so a request the NPU cannot serve never evicts the resident model.
        await _refuse_unservable_npu_switch(
            named_model,
            fastapi_request,
            # gguf_only alone misses routes that relax it for in-process models.
            gguf_only = gguf_only or not serves_npu,
            # Not gguf_requires_vision: NPU chat rejects tool-result images too.
            needs_vision = require_vision,
            needs_audio = bool(
                require_audio_input
                or require_video
                or require_speech
                or require_audio_workflow
                or audio_preflight
            ),
            rejection_prefix = rejection_prefix,
            request_check = npu_request_check,
        )
        _refuse_unless_any_load("llm", named_model, fastapi_request)
        await _auto_switch_npu_model(
            named_model, fastapi_request, current_subject, claim_resident = claim_resident
        )
        if claim_resident:
            _claim_slot_for_non_preview(fastapi_request)
        return

    async def _resolve_and_switch() -> None:
        from core.inference.openai_auto_download import looks_like_quant, split_model_ref

        _raise_if_generation_cancelled()
        # Off the loop: a cold rebuild walks model dirs and HF caches; with auto-switch off or reload-only, skip the resolve so no name is matched.
        reload_only = requested_model == _RELOAD_ONLY_MODEL
        resolved = None
        repo_level_companion_resolution = False
        stashed_gguf_companion_roots: tuple[str, ...] = ()
        stashed_mlx = False
        stashed_intent = None
        if auto_switch_on and not reload_only:
            # audio.cpp GGUFs load via the audio worker, not llama-server; the HF cache resolves them.
            resolved = await asyncio.to_thread(_audio_cpp_switch_target, requested_model)
            if resolved is None:
                # Trusted hits are used at once; switch resolution refreshes stale hits and unconfirmed misses.
                resolved = resolve_trusted_cached_local_gguf(
                    requested_model,
                    include_companion_scope = True,
                )
            if resolved is not None:
                warm_index_soon()
            else:
                resolved = await asyncio.to_thread(
                    resolve_local_gguf_for_switch,
                    requested_model,
                    include_companion_scope = True,
                )
        if resolved is None:
            # A "<run>/checkpoint-N" name looks like a Hub id; the reject below refuses it instead.
            trained = (
                not reload_only
                and await asyncio.to_thread(_trained_run_dir, requested_model) is not None
            )
            # Not on disk. Opt-in: fetch in the background and ask the caller to retry.
            if auto_switch_on and not reload_only and not trained:
                # A beside-only credential downloads with its own tool, not as part of a load.
                from core.inference.load_policy import LoadPolicy, current_load_policy
                if current_load_policy() is not LoadPolicy.ANY:
                    from core.inference.ensure_model import needs_download
                    raise needs_download(switch_kind, requested_model).http_exception(
                        getattr(getattr(fastapi_request, "url", None), "path", None)
                    )
                await _maybe_auto_download_model(
                    requested_model,
                    fastapi_request,
                    # One mmproj carries both; splitting the needs would fetch a text-only repo.
                    require_vision = gguf_requires_vision or require_audio_input,
                    require_speech = require_speech,
                    current_subject = current_subject,
                    rejection_prefix = rejection_prefix,
                )
            if (
                auto_switch_on
                and not reload_only
                and _names_audio_cpp_model(requested_model)
                and isinstance(_swap_scope, dict)
                and _swap_scope.get(_NO_AUTO_DOWNLOAD_SCOPE_KEY)
                and not await asyncio.to_thread(_loaded_satisfies, requested_model)
            ):
                # A trusted local-only request has already tried the cache. Do not resurrect
                # an unrelated model or tell the owner to enable the global API switch.
                from core.inference.ensure_model import needs_download
                kind = "tts" if switch_kind == "tts" else "audio"
                raise needs_download(kind, requested_model).http_exception(
                    getattr(getattr(fastapi_request, "url", None), "path", None)
                )
            # Reload exactly what idle-unload freed (path, quant, advertised id), keying the override by advertised id so an alias stays servable.
            last = get_last_unloaded_model()
            # Do not resurrect a stale GGUF over a live non-GGUF model.
            if (
                not last
                or get_llama_cpp_backend().is_loaded
                or getattr(
                    await asyncio.to_thread(get_inference_backend), "active_model_name", None
                )
            ):
                # Unknown name, model already resident: the non-preview call uses it,
                # so claim it for Unsloth.
                if claim_resident:
                    _claim_slot_for_non_preview(fastapi_request)
                return
            if len(last) >= 3:
                target_id, variant, override_id = last[:3]
                if len(last) >= 4:
                    stashed_gguf_companion_roots = tuple(last[3] or ())
            else:  # pre-3-tuple stash: fall back to the path as the override key
                target_id, variant = last
                override_id = target_id
            stashed_mlx = stash_is_mlx(last)
            stashed_intent = get_last_unloaded_intent(last)
            # Held-back keyless callers may restore only the model they named; check before loading.
            if keyless_held_back and not reload_only:
                requested_base, requested_variant = split_model_ref(requested_model)
                if not _matches_any(
                    requested_base, (target_id, override_id, public_model_id(target_id))
                ) or (
                    looks_like_quant(requested_variant)
                    and (not variant or requested_variant.lower() != variant.lower())
                ):
                    return
        else:
            # load_path is a concrete local path, so /load cannot trigger a download.
            if len(resolved) >= 4:
                target_id, variant, override_id, repo_level_companion_resolution = resolved[:4]
            else:
                target_id, variant, override_id = resolved
                requested_base, _requested_variant = split_model_ref(requested_model)
                repo_level_companion_resolution = _matches_any(
                    requested_base,
                    (override_id, public_model_id(override_id)),
                )
            # A request naming the idle-freed model reloads it as it was launched too.
            last = get_last_unloaded_model()
            if last and _same_launch_target(last[0], last[1], target_id, variant):
                stashed_intent = get_last_unloaded_intent(last)
        # Not inferred from the quant; audio.cpp GGUFs are read only by audiocpp_server.
        from core.inference.audio_cpp_models import looks_like_audio_cpp

        # A cold resolver index reads an unknown repo id as GGUF, so trust the stash's own format.
        target_is_gguf = (
            not stashed_mlx
            and not looks_like_audio_cpp(target_id)
            and await asyncio.to_thread(local_target_is_gguf, target_id, override_id)
        )
        gguf_companion_roots: tuple[str, ...] = ()
        if target_is_gguf:
            if resolved is None:
                gguf_companion_roots = stashed_gguf_companion_roots
            else:
                gguf_companion_roots = await asyncio.to_thread(
                    local_gguf_companion_roots,
                    target_id,
                    repo_level = repo_level_companion_resolution,
                )
        gguf_companion_state = (
            await asyncio.to_thread(local_gguf_companion_state, gguf_companion_roots)
            if gguf_companion_roots
            else ()
        )
        # no orchestrator means nothing non-GGUF is resident, so the cold build only precedes a 400.
        if (
            gguf_only
            and not target_is_gguf
            and resolved is not None
            and _peek_inference_backend() is None
        ):
            _refuse_non_gguf_endpoint()
        # Resolved once, off the loop: a cold orchestrator build waits on hardware detection.
        target_backend = (
            get_llama_cpp_backend()
            if target_is_gguf
            else await asyncio.to_thread(get_inference_backend)
        )
        backend = get_llama_cpp_backend()
        # A bare id or non-quant tag (':latest') is satisfied by any loaded quant of the repo.
        _, _requested_variant = split_model_ref(requested_model)
        # the index pin also covers directory-qualified keys split_model_ref cannot parse
        bare = (
            not looks_like_quant(_requested_variant)
            and local_gguf_pinned_variant(requested_model, allow_scan = False) is None
        )

        ollama_target = target_is_gguf and is_ollama_manifest_ref(target_id)
        ollama_source_identity = (
            await asyncio.to_thread(_ollama_source_identity, target_id) if ollama_target else None
        )
        ollama_same_system = (
            await asyncio.to_thread(_same_ollama_system, target_id, backend)
            if ollama_target
            else True
        )

        def _already_serving() -> bool:
            # Match the load path and advertised repo id, so either load style counts as already serving.
            if not target_is_gguf:
                active = getattr(target_backend, "active_model_name", None)
                if not active:
                    return False
                # _matches_any, not lowercased: case-differing roots are different weights.
                loaded_keys = [active, getattr(target_backend, "_openai_advertised_id", None)]
                if _matches_any(target_id, loaded_keys):
                    return True
                # two scan roots can advertise one basename, so it cannot vouch for a path.
                if _looks_like_local_path(target_id) and _looks_like_local_path(active):
                    return False
                return _matches_any(override_id, loaded_keys)
            if not backend.is_loaded or not backend.model_identifier:
                return False
            if _alias_reload_due(fastapi_request):
                return False
            loaded_keys = {backend.model_identifier.lower()}
            advertised = getattr(backend, "_openai_advertised_id", None)
            if advertised:
                loaded_keys.add(advertised.lower())
            if ollama_target:
                # The blobs, not the keys: an alias shares no spelling with the resident tag.
                loaded_source = _blob_identity(getattr(backend, "_gguf_load_identity", None))
                if not ollama_source_identity or loaded_source != ollama_source_identity:
                    return False
                if not ollama_same_system:
                    return False
            elif loaded_keys.isdisjoint({target_id.lower(), override_id.lower()}):
                return False
            loaded_companion_roots = tuple(
                getattr(backend, "_openai_gguf_companion_roots", ()) or ()
            )
            if loaded_companion_roots != gguf_companion_roots:
                return False
            if getattr(backend, "_openai_gguf_companion_state", ()) != gguf_companion_state:
                return False
            if bare:
                return True
            if variant:
                loaded_variant = (getattr(backend, "hf_variant", None) or "").lower()
                return loaded_variant == variant.lower()
            return True

        def _record_serving_alias() -> None:
            # Record the alias as public id, resolver branch only (a stash override_id can be a bare path). Lock-free: the busy guard blocks concurrent swaps.
            if resolved is None or not override_id:
                return
            if getattr(target_backend, "_openai_advertised_id", None) != override_id:
                target_backend._openai_advertised_id = override_id

        if _already_serving():
            # Claiming it stops a later preview swapping it out from under an active OpenAI caller.
            if claim_resident:
                _set_preview_resident(None)
            _record_serving_alias()
            return
        from core.inference.gpu_arbiter import require_no_foreign_generations

        switch_path = getattr(getattr(fastapi_request, "url", None), "path", None)
        require_no_foreign_generations(path = switch_path)
        # These endpoints read llama.cpp only; a non-GGUF swap would strand them.
        if gguf_only and not target_is_gguf and resolved is not None:
            _refuse_non_gguf_endpoint()
        # A raw-prompt endpoint opened to MLX still has nothing an audio.cpp model can serve.
        if not audio_cpp_ok and looks_like_audio_cpp(target_id) and resolved is not None:
            _refuse_non_gguf_endpoint()
        # Raises for a request only a non-GGUF target serves, before any GGUF load or reload.
        if gguf_target_check is not None and target_is_gguf:
            gguf_target_check()
        # An image/audio request naming a different text-only target would load it
        # here and only 400 below, evicting the working model. Reject before the
        # swap. Only the resolver branch (an explicit new target); the reload-stash
        # path just restores the model the request was already using. The probe hits
        # the filesystem, so run it off the loop like the resolver above.
        target_requires_image = require_image
        if require_audio_input and not target_is_gguf and audio_preflight is not None:
            target_requires_image = bool(audio_preflight.get("has_image"))
        target_requires_vision = gguf_requires_vision if target_is_gguf else require_vision
        if tool_images_only and target_is_gguf:
            target_requires_image = False
        if (
            (target_requires_vision or require_audio_input)
            and resolved is not None
            and not await asyncio.get_running_loop().run_in_executor(
                # Its lease wait belongs on the lease pool, never the default executor.
                _OLLAMA_LEASE_EXECUTOR if _names_ollama_tag(target_id) else None,
                run_as,
                current_account(),
                _target_accepts_request_input,
                target_id,
                target_is_gguf,
                target_requires_vision,
                require_audio_input,
                variant,
                target_requires_image,
                require_video,
                gguf_companion_roots,
            )
        ):
            raise HTTPException(
                status_code = 400,
                detail = openai_error_body(
                    f"{rejection_prefix}The requested model does not support the {modality_label} input in this request.",
                    status = 400,
                    code = "invalid_value",
                    param = "model",
                ),
            )
        speech_type = None
        if require_speech and resolved is not None:
            speech_type = await asyncio.to_thread(
                _target_speech_audio_type, target_id, target_is_gguf, variant
            )
            if speech_type is None:
                raise HTTPException(
                    status_code = 400,
                    detail = openai_error_body(
                        "The requested model is not a text-to-speech model.",
                        status = 400,
                        code = "invalid_value",
                        param = "model",
                    ),
                )
            from core.inference.native_audio import PYTHON310_AUDIO_TYPES

            if speech_type in PYTHON310_AUDIO_TYPES and sys.version_info < (3, 10):
                raise HTTPException(
                    status_code = 400,
                    detail = openai_error_body(
                        "The requested text-to-speech model requires Python 3.10 or newer in Unsloth.",
                        status = 400,
                        code = "unsupported_runtime",
                        param = "model",
                    ),
                )
            if speech_budget is not None:
                target_context = await asyncio.to_thread(
                    _target_effective_context_length,
                    target_id,
                    target_is_gguf,
                    variant,
                    override_id,
                    speech_type,
                )
                prompt_tokens = _byte_fallback_prompt_tokens(
                    _speech_prompt_for_budget(speech_type, speech_budget)
                )
                if target_context and _speech_budget_exhausted(target_context, prompt_tokens):
                    raise HTTPException(
                        status_code = 400,
                        detail = openai_error_body(
                            f"Input is too long for the requested model's "
                            f"{target_context}-token context. Shorten it, or pick a model "
                            "with a larger context.",
                            status = 400,
                            code = "invalid_value",
                            param = "input",
                        ),
                    )
            if (
                speech_type == "minimax_music3"
                and not str((speech_budget or {}).get("instructions") or "").strip()
            ):
                raise HTTPException(
                    status_code = 400,
                    detail = openai_error_body(
                        _MINIMAX_NEEDS_DESCRIPTION,
                        status = 400,
                        code = "invalid_value",
                        param = "instructions",
                    ),
                )
        if require_audio_workflow and resolved is not None:
            target_workflows = await asyncio.to_thread(
                _target_audio_workflows, target_id, speech_type
            )
            if require_audio_workflow not in target_workflows:
                from core.inference.audio_workflows import AUDIO_WORKFLOW_LABELS, pages_sentence

                page = AUDIO_WORKFLOW_LABELS.get(require_audio_workflow, require_audio_workflow)
                # Name the model as asked, never target_id: that can be a local path.
                label = _audio_model_label(str(named_model or "").replace("\\", "/"))
                raise HTTPException(
                    status_code = 400,
                    detail = openai_error_body(
                        f"{label} can't run {page} "
                        f"({require_audio_workflow}). {pages_sentence(target_workflows)}",
                        status = 400,
                        code = "invalid_value",
                        param = "model",
                    ),
                )
        # resolver branch only, like the probe above: a reload-stash restore changes no format.
        if audio_preflight is not None and resolved is not None:
            await _preflight_audio_for_switch(audio_preflight, target_is_gguf)
        if (
            image_preflight is not None
            and resolved is not None
            and (target_is_gguf or not require_audio_input)
            and not (
                not target_is_gguf
                and _override_selects_managed_engine(target_id, override_id, variant)
            )
        ):
            await _preflight_image_for_switch(
                image_preflight,
                target_is_gguf,
                target_takes_several = not target_is_gguf
                and await asyncio.to_thread(_local_target_may_take_several_images, target_id),
            )
        speech_cache_environment = None
        speech_codec_path = None
        if speech_type is not None:
            try:
                speech_preflight_result = await asyncio.to_thread(
                    _preflight_speech_codec_for_switch,
                    speech_type,
                    target_id,
                    target_is_gguf,
                    caller_hf_token,
                )
                if isinstance(speech_preflight_result, _SpeechCodecPreflightResult):
                    speech_cache_environment = speech_preflight_result.cache_environment
                    speech_codec_path = speech_preflight_result.codec_path
                elif isinstance(speech_preflight_result, dict):
                    speech_cache_environment = speech_preflight_result
            except Exception as exc:
                raise HTTPException(
                    status_code = 503,
                    detail = openai_error_body(
                        modelscope_missing(exc)
                        or "The requested model's codec assets are unavailable. Connect this "
                        "server to the network once to download them, or install them in the "
                        "active cache before retrying.",
                        status = 503,
                        code = "codec_unavailable",
                        param = "model",
                    ),
                ) from None
        # Stash restores too: the load carries this account's approval of the code on disk.
        remote_code_fingerprint = (
            None
            if target_is_gguf
            else await asyncio.to_thread(
                approved_local_fingerprint, current_subject, (override_id, target_id), target_id
            )
        )
        key = _switch_key(override_id, variant)
        _note_switch_waiter(key, 1)
        waiter_noted = True
        try:
            async with _auto_switch_lock():
                # Process-wide gate: the asyncio lock is per loop.
                await _acquire_swap_gate()
                try:
                    # Hold the keep-warm gate across the swap so no new inference can
                    # start on the model while it is being torn down and replaced.
                    from utils.multi_model_settings import get_multi_model_enabled

                    from core.inference.ensure_model import ensure_load
                    from core.inference.load_policy import LoadPolicy, current_load_policy

                    # Beside: load_model_gated takes the load gate itself; the primary keeps serving.
                    beside = await asyncio.to_thread(
                        _switch_loads_beside,
                        # Chat serves a TTS model too, so the target decides, not the endpoint.
                        lambda: require_speech
                        or (
                            resolved is not None
                            and _target_speech_audio_type(target_id, target_is_gguf, variant)
                            is not None
                        ),
                    ) or (
                        # The load itself still replaces the loaded model when it does not fit
                        # beside it; for a beside-only caller it refuses there instead.
                        (
                            _load_alongside_for_request(fastapi_request)
                            or current_load_policy() is LoadPolicy.BESIDE_ONLY
                        )
                        and await asyncio.to_thread(get_multi_model_enabled)
                    )
                    async with AsyncExitStack() as swap_gates:
                        if not beside:
                            await swap_gates.enter_async_context(model_load_gate())
                            await swap_gates.enter_async_context(inference_lifecycle_gate())
                        # Re-read under the gate: the snapshot above predates the wait.
                        if ollama_target:
                            ollama_source_identity = await asyncio.to_thread(
                                _ollama_source_identity, target_id
                            )
                            ollama_same_system = await asyncio.to_thread(
                                _same_ollama_system, target_id, backend
                            )
                        _refuse_changed_alias(fastapi_request)
                        if _already_serving():
                            if claim_resident:
                                _set_preview_resident(None)
                            _record_serving_alias()
                            return
                        require_no_foreign_generations(path = switch_path)
                        if isinstance(_swap_scope, dict):
                            _swap_scope[_SWITCH_TARGET_SCOPE_KEY] = (switch_kind, named_model)
                        ensure_load(
                            kind = switch_kind,
                            model = named_model,
                            beside = beside,
                            unloads_chat = not beside
                            and not _loads_anything()
                            and await asyncio.to_thread(_chat_model_resident),
                            path = switch_path,
                        )
                        # Last chance to refuse: held swap gates keep inference and loads from starting before it.
                        _check_switch_precondition(fastapi_request)
                        # Order: variant-qualified keys before bare ids, load path before advertised id.
                        from utils.openai_auto_switch_settings import (
                            resolve_override_for_load,
                            stored_gpu_index_kind,
                        )

                        # Shared candidate order so the settings panel reads the same row.
                        _override_key, override = resolve_override_for_load(
                            target_id, override_id, variant
                        )
                        alias = _request_alias(fastapi_request)
                        alias_settings = None
                        if alias is not None and resolved is not None and target_is_gguf:
                            alias_settings = alias["load_settings"]
                            override = {**override, **alias_settings}
                            if "max_seq_length" in alias_settings:
                                # Manual GPU memory with Auto layers reads the context from this key.
                                override["custom_context_length"] = alias_settings["max_seq_length"]
                        if require_speech and resolved is not None and speech_budget is not None:
                            target_context = await asyncio.to_thread(
                                _target_effective_context_length,
                                target_id,
                                target_is_gguf,
                                variant,
                                override_id,
                                speech_type,
                                override,
                                True,
                            )
                            prompt_tokens = _byte_fallback_prompt_tokens(
                                _speech_prompt_for_budget(speech_type, speech_budget)
                            )
                            if target_context and _speech_budget_exhausted(
                                target_context, prompt_tokens
                            ):
                                raise HTTPException(
                                    status_code = 400,
                                    detail = openai_error_body(
                                        f"Input is too long for the requested model's "
                                        f"{target_context}-token context. Shorten it, or pick a model "
                                        "with a larger context.",
                                        status = 400,
                                        code = "invalid_value",
                                        param = "input",
                                    ),
                                )
                        load_kwargs = {"model_path": target_id, "gguf_variant": variant}
                        override_kwargs = model_override_load_kwargs(
                            override, is_gguf = target_is_gguf
                        )
                        if stashed_intent is not None and target_is_gguf:
                            replay = _replay_load_kwargs(stashed_intent, override_kwargs)
                            if alias_settings is not None:
                                # Blank alias fields load the defaults, not the last launch's.
                                for name in _ALIAS_DEFAULTED_FIELDS:
                                    replay.pop(name, None)
                            load_kwargs.update(replay)
                        load_kwargs.update(override_kwargs)
                        if caller_hf_token:
                            load_kwargs["hf_token"] = caller_hf_token
                        if remote_code_fingerprint:
                            load_kwargs["trust_remote_code"] = True
                            load_kwargs["approved_remote_code_fingerprint"] = (
                                remote_code_fingerprint
                            )
                        if beside:
                            load_kwargs["alongside"] = True
                        saved_gpu_ids = load_kwargs.get("gpu_ids")
                        if saved_gpu_ids and not await _override_gpu_ids_still_resolve(
                            saved_gpu_ids,
                            # A replayed pin was sent in this process's index space.
                            stored_gpu_index_kind(override)
                            if "gpu_ids" in override_kwargs
                            else None,
                        ):
                            # Stale pin (GPU removed, another host, or a backend change
                            # renumbering these ids): drop it rather than 400 the load.
                            load_kwargs.pop("gpu_ids", None)
                            load_kwargs.pop("tensor_split", None)
                            logger.warning(
                                "Dropping saved gpu_ids %s for %s: not available here.",
                                saved_gpu_ids,
                                override_id,
                            )
                        # Call the impl directly: we hold the lifecycle gate the /load route takes (deadlock).
                        # Deferred claim: base preview ownership on what is actually resident, in a finally.
                        _switch_prior_marker = _get_preview_resident()
                        _switch_loaded_ok = False
                        try:
                            durable_cancel_kw = (
                                {"load_cancel_event": generation_cancel_event}
                                if generation_cancel_event is not None
                                else {}
                            )
                            load_internal_kw = dict(durable_cancel_kw)
                            if speech_cache_environment is not None:
                                load_internal_kw["cache_environment"] = speech_cache_environment
                            if speech_codec_path is not None:
                                load_internal_kw["speech_codec_path"] = speech_codec_path
                            if speech_type is not None and caller_hf_token is None:
                                load_internal_kw["anonymous_hf_access"] = True

                            async def _switch_load(load_request: LoadRequest) -> None:
                                nonlocal target_backend
                                if not beside:
                                    await _load_model_impl(
                                        load_request,
                                        fastapi_request,
                                        current_subject,
                                        current_request_counted = True,
                                        **load_internal_kw,
                                    )
                                    model_slots.mark_used(None)
                                    return
                                await load_model_gated(
                                    load_request,
                                    fastapi_request,
                                    current_subject,
                                    current_request_counted = True,
                                    impl_kwargs = load_internal_kw,
                                    background = True,
                                )
                                slot = routed_slot.get()
                                if slot is None:
                                    return
                                if not model_slots.reserve(slot):
                                    # Unloaded since: never answer as the primary.
                                    routed_slot.set(None)
                                    raise HTTPException(
                                        status_code = 503,
                                        detail = openai_error_body(
                                            "The requested model was unloaded before this request "
                                            "could use it. Please retry shortly.",
                                            status = 503,
                                            code = "model_loading",
                                            param = "model",
                                        ),
                                    )
                                target_backend = slot.llama if target_is_gguf else slot.orchestrator

                            try:
                                load_request = LoadRequest(**load_kwargs)
                                load_request._gguf_companion_roots = gguf_companion_roots
                                load_request._gguf_companion_roots_set = True
                                load_request._override_alias_id = override_id
                                await _switch_load(load_request)
                            except HTTPException as exc:
                                # Stale gpu_ids pins must never block a request; retry without.
                                if not (
                                    exc.status_code == 400
                                    and load_kwargs.get("gpu_ids")
                                    and "gpu" in str(exc.detail).lower()
                                ):
                                    raise
                                logger.warning(
                                    "Retrying %s without saved gpu_ids %s: %s",
                                    override_id,
                                    load_kwargs.get("gpu_ids"),
                                    exc.detail,
                                )
                                load_kwargs.pop("gpu_ids", None)
                                load_kwargs.pop("tensor_split", None)
                                load_request = LoadRequest(**load_kwargs)
                                load_request._gguf_companion_roots = gguf_companion_roots
                                load_request._gguf_companion_roots_set = True
                                load_request._override_alias_id = override_id
                                await _switch_load(load_request)
                            _switch_loaded_ok = True
                            # publish the completed load before a late cancellation is observed.
                            target_backend._openai_advertised_id = override_id
                            target_backend._loaded_by_user_action = False
                            _raise_if_generation_cancelled()
                        finally:
                            if not claim_resident:
                                if _switch_loaded_ok or _loaded_slot_ident() == target_id:
                                    _set_preview_resident(_loaded_slot_ident())
                                else:
                                    _set_preview_resident(_switch_prior_marker)
                finally:
                    # Deregister before releasing the gate or another loop's swap counts this as queued.
                    _note_switch_waiter(key, -1)
                    waiter_noted = False
                    _auto_switch_process_lock.release()
        finally:
            if waiter_noted:
                _note_switch_waiter(key, -1)

    from core.inference.gpu_arbiter import MultiModelAlwaysRefusal

    try:
        await _resolve_and_switch()
    except MultiModelAlwaysRefusal as exc:
        raise exc.as_http_exception(
            getattr(getattr(fastapi_request, "url", None), "path", None)
        ) from exc
    except HTTPException as exc:
        path = getattr(getattr(fastapi_request, "url", None), "path", None)
        if (
            path
            and path.startswith("/v1/")
            and isinstance(exc.detail, dict)
            and exc.detail.get("error") == "gpu_busy"
        ):
            raise HTTPException(
                status_code = 409,
                detail = error_body_for_path(
                    path, exc.detail["message"], status = 409, code = "gpu_busy", param = "model"
                ),
                headers = exc.headers,
            ) from exc
        raise
    # The switch may have missed, so refuse rather than answer as whatever is resident.
    await _reject_unservable_model(requested_model, fastapi_request, switch_kind = switch_kind)
    await _refuse_foreign_resident()


async def _auto_switch_from_request_body(
    request: Request,
    current_subject: str,
    *,
    gguf_only: bool = False,
    gguf_only_reason: Optional[str] = None,
    gguf_target_check: Optional[Callable[[], None]] = None,
    audio_cpp_ok: bool = True,
):
    """A malformed body yields no model, so an unloaded backend still 503s rather than 500."""
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return None
    if isinstance(body, dict):
        # A raw-body client may omit ``model`` and rely on the loaded backend. Pass
        # a reload-only sentinel so the idle-stash reload still runs (an idle-freed
        # model is restored) without the resolver ever matching a real name.
        model = body.get("model") or _RELOAD_ONLY_MODEL
    else:
        model = None
    # Serves /v1/completions and /v1/embeddings, which still 503 "No GGUF model loaded"
    # after this returns when nothing loaded can serve them. Don't claim here
    # (claim_resident=False), so that 503 can't strand a preview-owned model as Unsloth-owned.
    await _maybe_auto_switch_model(
        model,
        request,
        current_subject,
        claim_resident = False,
        gguf_only = gguf_only,
        gguf_only_reason = gguf_only_reason,
        gguf_target_check = gguf_target_check,
        audio_cpp_ok = audio_cpp_ok,
    )
    return body
