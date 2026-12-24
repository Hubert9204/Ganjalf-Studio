# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: what a chat has read is kept while its agents make a film.

The agents take the engine's slots, and the chat's context goes to the engine's own memory. A picture then
takes the chat model down: the slots come back with it (gpu_coordinator), that memory does not, and the
chat read everything again to say that the film was ready: 21 thousand tokens, 55 s. Here the chat's own
slot is saved before such a call and put back after it, only when the engine was started again meanwhile.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

AGENTS = frozenset({"run_agent", "run_plan"})
DIRECTOR = "creative_pipeline"


def _starts_agents(call: Any) -> bool:
    function = (call.get("function") if isinstance(call, dict) else None) or {}
    name = function.get("name")
    if name in AGENTS:
        return True
    if name != DIRECTOR:
        return False
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return False
    return isinstance(arguments, dict) and arguments.get("action") == "run"


class TurnContext:
    def __init__(self, llama: Any, tools: Optional[Sequence[dict]]) -> None:
        self._llama = llama
        names = {(tool.get("function") or {}).get("name") for tool in tools or []}
        # Only there can an agent ask for a picture; elsewhere the engine is not taken down.
        self.wanted = DIRECTOR in names
        self._slot: Optional[tuple[str, int]] = None
        self._kept: Optional[tuple[Any, dict]] = None

    def seen(self, base_url: str, slot: int) -> None:
        """Where the chat's last round was read."""
        self._slot = (base_url, slot)

    def keep(self, calls: Optional[Sequence[dict]]) -> None:
        if not self.wanted or self._slot is None or not any(map(_starts_agents, calls or [])):
            return
        base_url, slot = self._slot
        try:
            if base_url != self._llama.base_url:
                return
            saved = self._llama.save_slots_for_resume(only = slot)
        except Exception as exc:  # noqa: BLE001 - without it the chat is read again, as before
            logger.debug("the chat's context was not kept: %s", exc)
            return
        if saved:
            self._kept = (self._llama._process, saved)

    def back(self) -> None:
        """The agents are done and the chat model is loaded: put the context back if it lost it."""
        if self._kept is None:
            return
        process, saved = self._kept
        if self._llama._process is process or not self._llama.is_loaded:
            self.drop()
            return
        self._kept = None
        from core.inference import llama_keepwarm

        llama_keepwarm.restore_kv_resume(self._llama, saved)

    def drop(self) -> None:
        """The turn is over, however it ended: no file stays behind."""
        if self._kept is None:
            return
        (_process, saved), self._kept = self._kept, None
        from core.inference import llama_keepwarm

        llama_keepwarm._delete_resume_files(saved)
