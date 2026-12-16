# SPDX-License-Identifier: AGPL-3.0-only
"""Stand-ins for an 8 GB card and Ganjalf's resident models, for the GPU queue's tests."""

from __future__ import annotations

import threading

from core.inference import gpu_coordinator as gc

TOTAL = 8188  # an RTX 4060, as nvidia-smi reports it


class Card:
    """The memory of the card: what is used, by whom, and every time it would have overflowed."""

    def __init__(self, used: int = 300) -> None:
        self.used = used
        self.lock = threading.Lock()
        self.overflows: list = []
        self.readable = True

    def take(self, who: str, mib: int) -> None:
        with self.lock:
            if self.used + mib > TOTAL:
                self.overflows.append((who, self.used, mib))
            self.used += mib

    def give(self, mib: int) -> None:
        with self.lock:
            self.used -= mib

    def read(self):
        if not self.readable:
            return None
        with self.lock:
            return gc.Reading(TOTAL, self.used, TOTAL - self.used, "RTX 4060")


class Models:
    """Ganjalf's resident models as the arbiter would show them."""

    def __init__(self, card: Card, **resident: int) -> None:
        self.card = card
        self.mib = dict(resident)
        for mib in resident.values():
            card.used += mib
        self.busy_now: set = set()
        self.log: list = []

    def present(self):
        return [owner for owner in gc.ArbiterResidents.ORDER if owner in self.mib]

    def label(self, owner):
        return {"chat": "chat: Qwen3.6-35B-A3B", "video": "video: LTX"}.get(owner, owner)

    def busy(self, owner):
        return owner in self.busy_now

    def evictable(self, owner):
        return True

    def evict(self, owner):
        self.card.give(self.mib.pop(owner))
        self.log.append(("unload", owner))
        return ("snapshot", owner) if owner == "chat" else None

    def restore(self, saved, account):
        assert saved == ("snapshot", "chat")
        if "chat" in self.mib:
            return False
        self.mib["chat"] = 7400
        self.card.take("chat reload", 7400)
        self.log.append(("reload", "chat"))
        return True
