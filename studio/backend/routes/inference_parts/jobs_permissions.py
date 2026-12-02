# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Background jobs, tool permission rules and active generations (/background-jobs, /permission-rules, /active-generations).
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.


@studio_router.get("/background-jobs")
async def get_background_jobs(current_subject: str = Depends(get_current_subject)):
    """Ganjalf: this account's background terminal jobs (dev servers the agent left running)."""
    from core.inference import background_jobs

    await asyncio.to_thread(background_jobs.forget_ended)
    return {"jobs": await asyncio.to_thread(background_jobs.account_jobs)}


@studio_router.post("/background-jobs/{job_id}/stop")
async def stop_background_job(job_id: str, current_subject: str = Depends(get_current_subject)):
    """Ganjalf: stop one of this account's background jobs from the chat."""
    from core.inference import background_jobs

    result = await asyncio.to_thread(background_jobs.stop_for_account, job_id)
    if result is None:
        raise HTTPException(status_code = 404, detail = "No such background job.")
    return {"message": result}


class _PermissionRuleRequest(BaseModel):
    session_id: Optional[str] = None
    # The rules menu names a stored project directly (it lists every project's rules).
    project: Optional[str] = None
    command_prefix: str = ""
    tool: str = ""


@studio_router.get("/permission-rules/all")
async def get_all_permission_rules(current_subject: str = Depends(get_current_subject)):
    """Ganjalf: every project's "always allow" rules, for the chat's rules menu."""
    from core.inference import permission_rules
    return {"projects": await asyncio.to_thread(permission_rules.all_rules)}


@studio_router.get("/permission-rules")
async def get_permission_rules(
    session_id: Optional[str] = None,
    command: str = "",
    current_subject: str = Depends(get_current_subject),
):
    """Ganjalf: this project's "always allow" rules, plus the prefix a card would offer for ``command``."""
    from core.inference import permission_rules

    project = await asyncio.to_thread(permission_rules.project_key, session_id)
    rules = await asyncio.to_thread(permission_rules.rules_for, project)
    return {
        "project": project,
        **rules,
        "suggested_prefix": permission_rules.suggested_prefix(command) if command else "",
    }


@studio_router.post("/permission-rules")
async def add_permission_rule(
    body: _PermissionRuleRequest, current_subject: str = Depends(get_current_subject)
):
    """Ganjalf: remember "always allow" for a command prefix or for file edits in this project."""
    from core.inference import permission_rules

    project = await asyncio.to_thread(permission_rules.project_key, body.session_id)
    try:
        rules = await asyncio.to_thread(
            lambda: permission_rules.add_rule(
                project, command_prefix = body.command_prefix, tool = body.tool
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    return {"project": project, **rules}


@studio_router.post("/permission-rules/remove")
async def remove_permission_rule(
    body: _PermissionRuleRequest, current_subject: str = Depends(get_current_subject)
):
    """Ganjalf: forget one rule of this project."""
    from core.inference import permission_rules

    if body.project:
        known = await asyncio.to_thread(permission_rules.all_rules)
        if body.project not in known:
            raise HTTPException(status_code = 404, detail = "No rules for that project.")
        project = body.project
    else:
        project = await asyncio.to_thread(permission_rules.project_key, body.session_id)
    rules = await asyncio.to_thread(
        lambda: permission_rules.remove_rule(
            project, command_prefix = body.command_prefix, tool = body.tool
        )
    )
    return {"project": project, **rules}


@studio_router.get("/active-generations")
async def get_active_generations(
    fastapi_request: Request,
    current_subject: str = Depends(get_current_subject),
    model: Optional[str] = None,
):
    """return interruptible local generations and the effective decode capacity."""
    scope = account_access.account_scope()
    exclude, only, llama = set(), None, None
    if model and model_slots.slots:
        slot = await asyncio.to_thread(
            model_slots.serving_slot, model, model_slots.visible(), _loaded_satisfies
        )
        if slot is not None:
            only, llama = set(slot.generations), slot.llama
        elif await asyncio.to_thread(
            model_slots.in_slot,
            None,
            # A cached standard-backend model counts as primary: /unload of it stops primary chats.
            lambda: _loaded_satisfies(model)
            or (
                (standard := _peek_inference_backend()) is not None
                and _unload_evicts_standard_backend(standard, model)
            ),
        ):
            exclude |= model_slots.all_generations()
        else:
            only = set()  # an absent model cannot interrupt any generation
    entries = active_generations.snapshot(scope, exclude, only, include_external = False)
    # legacy streams record native model paths, so redact them at the serialization boundary.
    for _entry in entries:
        if isinstance(_entry.get("model"), str):
            _entry["model"] = redact_native_paths(_entry["model"])
    slots = 1
    try:
        slots = _openai_llama_admission_capacity(fastapi_request, llama or get_llama_cpp_backend())
    except Exception:
        slots = int(getattr(fastapi_request.app.state, "llama_parallel_slots", 1) or 1)
    return {
        "active": entries,
        "count": len(entries),
        "thread_ids": active_generations.active_thread_ids(
            scope, exclude, only, include_external = False
        ),
        "parallel_slots": max(1, int(slots)),
    }
