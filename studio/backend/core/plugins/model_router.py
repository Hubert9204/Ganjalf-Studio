# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: which loaded model works in which role of the agents.

The user can give a role (planner, coder, researcher, reviewer) to one of the models
that are loaded in llama.cpp, for instance a small one to survey and a large one to write. Without a
choice, and whenever the chosen model cannot take the role now, the chat's own model does the work
and the trace says why: with one model loaded nothing changes.

What it never does: load, unload or swap a model (on one GPU that would end the chat's model in the
middle of its turn), or turn to a remote provider. A sub-agent keeps one model from its first turn
to its last, because tool calls and cached context do not move between models.
"""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

ROLES = ("planner", "coder", "researcher", "reviewer")
# Answers once, without tools.
_NO_TOOLS = frozenset({"planner"})
MIN_CONTEXT = 8192
SETTING = "ganjalf-agent-model-roles"


@dataclass(frozen = True)
class Choice:
    role: str
    slot: Any  # an ExtraSlot, or None for the primary model
    model: Optional[str]
    reason: str
    # Why the user's choice does not work in the role now: not_loaded, no_tools, small_context.
    problem: Optional[str] = None


_CACHED = re.compile(r"^.*[/\\]models--([^/\\]+?)--([^/\\]+)[/\\]snapshots[/\\][^/\\:]+")


def readable(name: Optional[str]) -> Optional[str]:
    """A model loaded from the Hugging Face cache by its repository, not by the folder of one of its
    revisions: the name people know, and one that outlives an update."""
    return _CACHED.sub(r"\1/\2", name) if name else name


def model_id(llama: Any) -> Optional[str]:
    """The name a loaded model goes by here: its repository or path, with the quantization."""
    name = readable(getattr(llama, "model_identifier", None))
    variant = getattr(llama, "hf_variant", None)
    return f"{name}:{variant}" if name and variant else name


def role_of(agent: dict) -> str:
    """The role of an agent: the built-in ones by name, a plugin's by what its tools can do."""
    if agent.get("builtin"):
        return {"explore": "researcher", "reviewer": "reviewer"}.get(agent["id"], "coder")
    from .supervisor import is_read_only

    return "researcher" if is_read_only(agent) else "coder"


def loaded_models() -> list[dict]:
    """The llama.cpp models this account can use now, the primary first."""
    from core.inference import model_slots

    found = []
    for slot in (None, *model_slots.visible()):
        llama = model_slots.in_slot(slot, _backend)
        if llama is None or not getattr(llama, "is_loaded", False) or not model_id(llama):
            continue
        found.append(
            {
                "id": model_id(llama),
                "slot": slot,
                "contextLength": getattr(llama, "context_length", None),
                "supportsTools": bool(getattr(llama, "supports_tools", False)),
                "parallel": int(getattr(llama, "effective_parallel_slots", 1) or 1),
            }
        )
    return found


def _backend() -> Any:
    try:
        from routes.inference import get_llama_cpp_backend
        return get_llama_cpp_backend()
    except Exception:  # noqa: BLE001 -- no llama.cpp here
        return None


def unfit_code(model: dict, role: str) -> Optional[str]:
    """Why the model cannot take the role; None when it can."""
    if role not in _NO_TOOLS and not model["supportsTools"]:
        return "no_tools"
    if 0 < int(model["contextLength"] or 0) < MIN_CONTEXT:
        return "small_context"
    return None


def unfit(model: dict, role: str) -> str:
    """unfit_code in words; "" when it can."""
    return {
        None: "",
        "no_tools": "it cannot call tools",
        "small_context": f"its context ({model['contextLength']} tokens) is too small",
    }[unfit_code(model, role)]


def get_roles() -> dict[str, Optional[str]]:
    """The account's choices; None is the chat's own model."""
    from storage.studio_db import get_app_setting

    stored = get_app_setting(SETTING)
    stored = stored if isinstance(stored, dict) else {}
    return {
        role: readable(stored.get(role)) if isinstance(stored.get(role), str) else None
        for role in ROLES
    }


def set_roles(changes: dict[str, Optional[str]]) -> dict[str, Optional[str]]:
    from storage.studio_db import upsert_app_settings

    unknown = set(changes) - set(ROLES)
    if unknown:
        raise ValueError(f"no such role: {', '.join(sorted(unknown))}")
    roles = {**get_roles(), **{role: model or None for role, model in changes.items()}}
    upsert_app_settings({SETTING: roles})
    return roles


def choose(role: str) -> Choice:
    """The model for ``role`` now: the user's choice if it is loaded and fit, else the chat's own."""
    from core.inference.orchestrator import routed_slot

    current = routed_slot.get()
    own = model_id(_backend())
    try:
        wanted = get_roles().get(role)
    except Exception:  # noqa: BLE001 -- without its settings the agent uses the chat's model
        logger.warning("could not read the agents' model roles", exc_info = True)
        wanted = None
    if not wanted:
        return Choice(role, current, own, "the chat's model")
    if own and wanted.casefold() == own.casefold():
        return Choice(role, current, own, "chosen for this role")
    for model in loaded_models():
        if model["id"].casefold() == wanted.casefold():
            problem = unfit(model, role)
            if not problem:
                return Choice(role, model["slot"], model["id"], "chosen for this role")
            return Choice(
                role,
                current,
                own,
                f"{wanted} was chosen, but {problem}",
                problem = unfit_code(model, role),
            )
    return Choice(
        role, current, own, f"{wanted} was chosen, but it is not loaded", problem = "not_loaded"
    )


@contextmanager
def using(role: str) -> Iterator[Choice]:
    """Work inside with the role's model, held so that loading another one does not evict it."""
    from core.inference import model_slots
    from core.inference.orchestrator import routed_slot

    choice = choose(role)
    with model_slots.hold(choice.slot) as held:
        if not held:
            # Unloaded between the choice and now.
            choice = Choice(role, None, None, f"{choice.model} was unloaded")
        token = routed_slot.set(choice.slot)
        try:
            yield choice
        finally:
            routed_slot.reset(token)
