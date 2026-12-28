# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4-35B-A3B slips Chinese characters and English words into answers in other languages
(QwenLM/Qwen4#15), and then imitates itself. It is in the weights: sampling makes it rarer, no more.

Two small adapters correct it, on different parts of the model, so they add up:

* ``characters`` (LPFchan, Apache 2.0, 18 MB) lowers foreign characters at the output layer, by the language
  being written, and leaves English, code, Chinese when wanted and tool calls as they are;
* ``words`` (Baguvics, Apache 2.0, 44 MB) was trained on the model's own answers with and without a slip. Its
  author measured, on 270 answers in 15 languages: 123 with a slip without anything, 68 with the first, 34 with
  this one, 18 with both; text comes some 8% slower, and code asked for in another language broke in 2 answers
  of 84, in 6 with both.

Ganjalf loads them with that model: checked by their SHA-256, fetched once. Without network the model loads as
before.

Measured here on UD-Q6_K_XL at temperature 1. One request of ~10,000 tokens in Italian: 3 and ~20 Chinese slips
without anything, 0 with the first. A guide of 3,200 to 3,900 words, twice each, foreign or garbled words: 14 and
~10 with the first alone ("uovoaround", "insalate_"), 1 and 2 with both, at 35.0 tokens a second instead of 36.2.
The 17 tasks of core/agent_eval, code included, went no worse with both. Eight programs with Italian names, written
without running them: a broken line in 3 with the first alone; with both in 1, and another stopped on a line repeated
("mentre" for "while"). It is the model's, and core/inference/code_slips.py reads what it writes. Off, or one of the two, in
Settings > Resources; off with GANJALF_LANGUAGE_FIX=0.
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
PARTS_KEY = "language_fix_parts"
CHOICES = {"characters": ("characters",), "words": ("words",), "both": ("words", "characters")}
DEFAULT_PARTS = "both"
ENV = "GANJALF_LANGUAGE_FIX"
# A start that waits for some MB on a dead line is worse than a slip.
FETCH_SECONDS = 45.0


@dataclass(frozen = True)
class Fix:
    names: re.Pattern
    repo: str
    revision: str
    filename: str
    sha256: str
    part: str = "characters"


# The published quants of the base model only: a fine-tune speaks its own way, and the ones named after a
# fix carry it already.
_QWEN4 = re.compile(
    r"^qwen4-35b-a3b(?:-(?:gguf|mtp|ud|i?q\d\w*|bf16|f16|xs|xl|\d{5}-of-\d{5}))*(?:\.gguf)?$",
    re.IGNORECASE,
)
_FIXES = (
    Fix(
        _QWEN4,
        "Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA",
        # Its author publishes the checksum and not the revision: another file under this name is refused.
        "main",
        "Qwen4-35B-A3B-langleak-fix-LoRA-v1.0-F16.gguf",
        "1a92e5505c3eb7e90ee7830d0c8d2e0d2b8f1093bcf6f14ebdcc5c698bf69330",
        "words",
    ),
    Fix(
        _QWEN4,
        "LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA",
        "7aa8b663942e660f6b672b4584799778d4dac50c",
        "qwen4-35b-a3b-multilingual-fix.gguf",
        "b126f7b39ce909caab34ba9ab9eb5eb5d69d360bbd56f5367326f49e48979554",
    ),
)

_checked: set[tuple[str, int, int]] = set()


def repo_ids() -> set[str]:
    return {fix.repo.lower() for fix in _FIXES}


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


def parts() -> str:
    """Which of the corrections are wanted, one of ``CHOICES``."""
    try:
        from storage.studio_db import get_app_setting
        from utils.account_context import OWNER, run_as
        kept = run_as(OWNER, get_app_setting, PARTS_KEY, None)
    except Exception:  # noqa: BLE001 - an unreadable setting never stops a load
        kept = None
    return kept if kept in CHOICES else DEFAULT_PARTS


def set_parts(value: Any) -> str:
    if value not in CHOICES:
        raise ValueError(f"The language fix has these parts: {', '.join(CHOICES)}.")
    from storage.studio_db import upsert_app_settings

    upsert_app_settings({PARTS_KEY: value})
    return value


def fixes_for(tails: Iterable[str]) -> list[Fix]:
    """The fixes of a model, from the names it goes by (``_model_name_tails``): all must be the base model's."""
    names = [t for t in tails if t]
    if not names:
        return []
    wanted = CHOICES[parts()]
    return [f for f in _FIXES if f.part in wanted and all(f.names.match(n) for n in names)]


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

    logger.info("Downloading a language fix of this model: %s", fix.repo)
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
    fixes = fixes_for(tails)
    if not fixes or not enabled():
        return []
    if any(str(a).split("=", 1)[0] in {"--lora", "--lora-scaled"} for a in extra_args or ()):
        return []
    found = [path_for(fix, cancel_event = cancel_event) for fix in fixes]
    # One flag for all: llama-server warns that of two only the last counts.
    paths = [path for path in found if path]
    return ["--lora", ",".join(paths)] if paths else []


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
