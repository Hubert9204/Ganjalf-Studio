# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4-35B-A3B slips Chinese characters and English words into answers in other languages
(QwenLM/Qwen4#15), and then imitates itself. It is in the weights: sampling makes it rarer, no more.

A small adapter (LPFchan, Apache 2.0, 18 MB) corrects the output layer by the language being written, and
leaves English, code, Chinese when wanted and tool calls as they are. Ganjalf loads it with that model:
a fixed revision, checked by its SHA-256, fetched once. Without network the model loads as before.

Measured here, one request of ~10,000 tokens in Italian at temperature 1: 3 and ~20 Chinese slips without
it, 0 with it. Off in Settings > Resources, or with GANJALF_LANGUAGE_FIX=0.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

from loggers import get_logger

logger = get_logger(__name__)

SETTING_KEY = "language_fix"
ENV = "GANJALF_LANGUAGE_FIX"
# A start that waits for 18 MB on a dead line is worse than a slip.
FETCH_SECONDS = 45.0


@dataclass(frozen = True)
class Fix:
    names: re.Pattern
    repo: str
    revision: str
    filename: str
    sha256: str


# The published quants of the base model only: a fine-tune speaks its own way, and the ones named after a
# fix carry it already.
_FIXES = (
    Fix(
        re.compile(
            r"^qwen4-35b-a3b(?:-(?:gguf|mtp|ud|i?q\d\w*|bf16|f16|xs|xl|\d{5}-of-\d{5}))*(?:\.gguf)?$",
            re.IGNORECASE,
        ),
        "LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA",
        "7aa8b663942e660f6b672b4584799778d4dac50c",
        "qwen4-35b-a3b-multilingual-fix.gguf",
        "b126f7b39ce909caab34ba9ab9eb5eb5d69d360bbd56f5367326f49e48979554",
    ),
)

_checked: set[tuple[str, int, int]] = set()


def enabled() -> bool:
    forced = os.environ.get(ENV, "").strip().lower()
    if forced in {"0", "false", "no", "off"}:
        return False
    if forced in {"1", "true", "yes", "on"}:
        return True
    try:
        from storage.studio_db import get_app_setting
        from utils.account_context import OWNER, run_as
        return run_as(OWNER, get_app_setting, SETTING_KEY, None) is not False
    except Exception:  # noqa: BLE001 - an unreadable setting never stops a load
        return True


def set_enabled(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("The language fix is either on or off.")
    from storage.studio_db import upsert_app_settings

    upsert_app_settings({SETTING_KEY: value})
    return value


def fix_for(tails: Iterable[str]) -> Optional[Fix]:
    """The fix of a model, from the names it goes by (``_model_name_tails``): all must be the base model's."""
    names = [t for t in tails if t]
    if not names:
        return None
    return next((f for f in _FIXES if all(f.names.match(n) for n in names)), None)


def _sound(path: Path, fix: Fix) -> bool:
    stat = path.stat()
    seen = (str(path), stat.st_size, stat.st_mtime_ns)
    if seen in _checked:
        return True
    if hashlib.sha256(path.read_bytes()).hexdigest() != fix.sha256:
        logger.warning("The language fix at %s is not the file expected: not used", path)
        return False
    _checked.add(seen)
    return True


def path_for(fix: Fix, *, cancel_event: Optional[threading.Event] = None) -> Optional[str]:
    """Where the adapter is, fetching it the first time. None when it cannot be had: the model loads anyway."""
    from utils.hf_xet_fallback import hf_hub_download_with_xet_fallback

    def get(local: bool) -> str:
        return hf_hub_download_with_xet_fallback(
            fix.repo,
            fix.filename,
            None,
            cancel_event = stop,
            revision = fix.revision,
            local_files_only = local,
            reuse_other_cache_root = True,
        )

    stop = cancel_event or threading.Event()
    try:
        found = Path(get(True))
        return str(found) if _sound(found, fix) else None
    except Exception:  # noqa: BLE001 - not here yet
        pass
    from utils.utils import hf_env_offline

    if hf_env_offline():
        return None
    got: list[str] = []
    stop = threading.Event()

    def fetch() -> None:
        try:
            got.append(get(False))
        except Exception as error:  # noqa: BLE001
            logger.info("The language fix could not be downloaded (%s)", error)

    logger.info("Downloading the language fix of this model (18 MB): %s", fix.repo)
    worker = threading.Thread(target = fetch, name = "language-fix", daemon = True)
    worker.start()
    worker.join(FETCH_SECONDS)
    if worker.is_alive():
        # Left to finish: the next load finds it.
        logger.info("The language fix is still downloading: used from the next load")
        return None
    return got[0] if got and _sound(Path(got[0]), fix) else None


def args_for(
    tails: Iterable[str],
    extra_args: Optional[Iterable[str]],
    *,
    cancel_event: Optional[threading.Event] = None,
) -> list[str]:
    """What to add to the server's command. An adapter the user passes is the user's choice: none is added."""
    fix = fix_for(tails)
    if fix is None or not enabled():
        return []
    if any(str(a).split("=", 1)[0] in {"--lora", "--lora-scaled"} for a in extra_args or ()):
        return []
    path = path_for(fix, cancel_event = cancel_event)
    return ["--lora", path] if path else []


def without(cmd: list[str], args: list[str]) -> list[str]:
    """``cmd`` without what ``args_for`` added."""
    for at in range(len(cmd) - len(args) + 1):
        if args and cmd[at : at + len(args)] == args:
            return cmd[:at] + cmd[at + len(args) :]
    return list(cmd)


def refused(output: str) -> bool:
    """Whether a start failed for the adapter: an engine that cannot apply it to this model."""
    said = output.lower()
    return "lora" in said and any(w in said for w in ("failed", "error", "unsupported", "invalid"))
