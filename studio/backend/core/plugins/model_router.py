# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: which loaded model works in which role of the agents.

The user can give a role (planner, coder, researcher, reviewer) to one of the models
that are loaded in llama.cpp, for instance a small one to survey and a large one to write. Without a
choice, and whenever the chosen model cannot take the role now, the chat's own model does the work
and the trace says why: with one model loaded nothing changes.

A role can also be given to a model of a saved connection (Settings > Connections): another computer
of the user, or a provider that may cost money. That happens only where the user chose it for the role,
and never as a fallback: when a connection does not work, the chat's own model does the work.

What it never does: load, unload or swap a model (on one GPU that would end the chat's model in the
middle of its turn), or turn to a remote provider by itself. A sub-agent keeps one model from its first turn
to its last, because tool calls and cached context do not move between models.
"""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from contextvars import ContextVar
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
    # Why the user's choice does not work in the role now: not_loaded, no_tools, small_context,
    # no_connection.
    problem: Optional[str] = None
    remote: Optional["Remote"] = None


# --- saved connections -------------------------------------------------------------------------------

REMOTE_PREFIX = "connection:"
# Types that answer at /chat/completions with OpenAI's tool calls.
REMOTE_TYPES = frozenset(
    "openai deepseek openrouter zai kimi mistral minimax xai nvidia vercel opencode opencode_go qwen "
    "qwencloud huggingface vllm custom ollama llama_cpp lemonade".split()
)
# What llama-server understands and others refuse or ignore.
_LOCAL_ONLY = (
    "thinking_budget_tokens",
    "chat_template_kwargs",
    "top_k",
    "min_p",
    "repeat_penalty",
)


class Remote(str):
    """A connection's address, as the sub-agents' transport takes it (agents._post)."""

    model: str
    label: str
    provider_type: str

    @property
    def completions(self) -> str:
        return f"{self.rstrip('/')}/chat/completions"

    def shape(self, payload: dict) -> dict:
        """The request in the words this kind of server knows."""
        shaped = {key: value for key, value in payload.items() if key not in _LOCAL_ONLY}
        shaped["model"] = self.model
        if self.provider_type == "openai":
            shaped["max_completion_tokens"] = shaped.pop("max_tokens", None)
            # Its reasoning models take only their own values.
            shaped.pop("temperature", None)
            shaped.pop("top_p", None)
        return shaped


def _usable(row: dict) -> bool:
    return bool(
        row["is_enabled"]
        and row["provider_type"] in REMOTE_TYPES
        and (row.get("api_type") or "chat_completions") == "chat_completions"
    )


def connections() -> list[dict]:
    """The saved connections a role can be given to, with their models."""
    from storage import providers_db
    return [
        {
            "id": row["id"],
            "name": row["display_name"],
            "type": row["provider_type"],
            "models": row["models"] or [],
        }
        for row in providers_db.list_providers()
        if _usable(row) and row["models"]
    ]


def _remote(wanted: str) -> "Optional[tuple[Remote, dict]]":
    """The connection a choice names, with its headers; None when it is not there or off."""
    from core.inference.providers import PROVIDER_REGISTRY, validate_provider_base_url
    from storage import providers_db
    from storage.credential_secrets import get_provider_api_key

    provider_id, _, model = wanted.removeprefix(REMOTE_PREFIX).partition("/")
    row = providers_db.get_provider(provider_id)
    if not row or not _usable(row) or model not in (row["models"] or []):
        return None
    base = row.get("base_url") or PROVIDER_REGISTRY[row["provider_type"]]["base_url"]
    if not base:
        return None
    remote = Remote(validate_provider_base_url(base))
    remote.model, remote.provider_type = model, row["provider_type"]
    remote.label = f"{row['display_name']} · {model}"
    key = get_provider_api_key(provider_id)
    headers = {str(k): str(v) for k, v in (row.get("extra_headers") or {}).items()}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return remote, headers


_remote_now: ContextVar["Optional[tuple[Remote, dict]]"] = ContextVar(
    "ganjalf_agent_connection", default = None
)


def remote_now() -> "Optional[tuple[Remote, dict]]":
    """The connection the running agent's role was given to."""
    return _remote_now.get()


def ready_without_local() -> bool:
    """Whether agents can work although no llama.cpp model is loaded: every role has a connection."""
    try:
        roles = get_roles()
        return all(
            (wanted or "").startswith(REMOTE_PREFIX) and _remote(wanted) is not None
            for wanted in roles.values()
        )
    except Exception:  # noqa: BLE001 -- then they need a loaded model, as before
        return False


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
    if wanted.startswith(REMOTE_PREFIX):
        try:
            found = _remote(wanted)
        except Exception:  # noqa: BLE001 -- a connection that cannot be read is one that is not there
            logger.warning("the connection of the role %s cannot be used", role, exc_info = True)
            found = None
        if found is not None:
            return Choice(role, current, found[0].label, "chosen for this role", remote = found[0])
        return Choice(
            role,
            current,
            own,
            "a connection was chosen, but it is not there or turned off",
            problem = "no_connection",
        )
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
        wanted = get_roles().get(role) if choice.remote is not None else None
        remote = _remote_now.set(_remote(wanted) if wanted else None)
        try:
            yield choice
        finally:
            _remote_now.reset(remote)
            routed_slot.reset(token)
