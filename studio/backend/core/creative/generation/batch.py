# SPDX-License-Identifier: AGPL-3.0-only
"""Several generations asked in one message are one job for the GPU.

The chat model makes room for a generation and comes back for the next answer. Between two generations
of the same message nobody asks it anything: it was loaded back and unloaded again each time, some twenty
seconds a time, and so was the voice model. Whoever runs a message's calls says how many generations
are still to come; until the last one, the chat model stays out and the generating model stays in.
"""

from __future__ import annotations

import json
from typing import Any, Optional

TOOL = "creative_generate"


def _generates(call: Any) -> bool:
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or function.get("name") != TOOL:
        return False
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return False
    return isinstance(arguments, dict) and not arguments.get("estimate_only")


def still_to_come(calls: Optional[list], index: int) -> int:
    """How many calls after ``index`` generate something."""
    return sum(1 for call in (calls or [])[index + 1 :] if _generates(call))


def announce(key: object, calls: Optional[list], index: int) -> None:
    """Before the call at ``index`` runs. Costs nothing where no generation is asked."""
    calls = calls or []
    if len(calls) < 2 or not any(_generates(call) for call in calls):
        return
    from core.inference import gpu_coordinator

    gpu_coordinator.get().more_to_come(key, still_to_come(calls, index))


def over(key: object, cancel: Any = None) -> None:
    """The message's calls are over, however they ended. With ``cancel`` (an event), the chat model is
    waited for: whoever ran the calls asks it for the next answer."""
    from core.inference import gpu_coordinator
    gpu_coordinator.no_more(key, cancel)
