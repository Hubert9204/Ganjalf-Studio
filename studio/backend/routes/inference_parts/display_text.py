# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Cleaning model text for display: tool-call markup stripping, held mentions while streaming, and the reasoning-span guard.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.

# Strip leaked tool-call markup: every shared-parser format plus the leak shapes
# llama_cpp.py's speculative buffer splits across the visible/DRAIN boundary:
#   1. well-formed `<tool_call>...</tool_call>` / `<function=...>...</function>`
#   2. orphan opening to EOF (close was DRAINED)
#   3. bare orphan close (open was DRAINED)
#   4. tail-only `</parameter>` (outer close truncated by EOS); anchored to
#      `\Z` so mid-text `<parameter>` in user code samples survives.
#   5. Mistral `[TOOL_CALLS]name{json}` / rehearsal `name[ARGS]{json}`: the balanced
#      scan removes the whole call (a non-greedy regex would truncate nested JSON).
# DeepSeek/GLM/Kimi envelopes are covered by the parser's own arms/scans, so a signal
# we parse is never left un-stripped; the DeepSeek opener alternation is the parser's own.
from core.inference.tool_call_parser import _DEEPSEEK_OPEN_RE_SRC as _DS_OPEN_SRC

_TOOL_XML_RE = _re.compile(
    # Closed <function=...> arm first so a literal </function> in a value does not leak.
    # DeepSeek/Kimi arms use a call-shaped lookahead so prose mentions survive.
    # Name class [\w.\-] and the arms mirror tool_call_parser; keep them in sync.
    r'<function(?:=[\w.\-]+|\s+name="[\w.\-]+")>(?:(?!<function(?:=[\w.\-]+|\s+name="[\w.\-]+")>).)*</function>'
    r'|<(?:tool_call|function(?:=[\w.\-]+|\s+name="[\w.\-]+"))>.*?(?:</(?:tool_call|function)>|\Z)'
    r"|<\|tool_call>.*?(?:<tool_call\|>|\Z)"
    r"|</(?:tool_call|function)>"
    r"|<tool_call\|>"
    r"|<\|python_tag\|>(?:[^<]|<(?!\|(?:eot_id|eom_id|python_tag|start_header_id|end_header_id|begin_of_text|finetune_right_pad_id)\|))*"
    r"|\[/TOOL_CALLS\]"
    # Truncated [TOOL_CALLS] array (lost ']' to EOS): strip its tail.
    r"|\[TOOL_CALLS\]\s*\[.*\Z"
    # Named / v11 forms and bare rehearsal; arms aligned with the parser regexes.
    r"|\[TOOL_CALLS\]\s*[\w-]+(?:\[CALL_ID\][\w-]+)?(?:\[ARGS\])?\s*(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}|.*?\Z)"
    # Rehearsal: match only at EOS so prose like foo[ARGS] survives; NAME captured as reh.
    r"|(?<!\[CALL_ID\])\b(?P<reh>[\w-]+)\[ARGS\]\s*(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}|\{.*\Z|\Z)"
    # DeepSeek envelopes, Kimi blocks and bare Kimi calls; a call-shaped lookahead keeps prose safe.
    r"|"
    + _DS_OPEN_SRC
    + r"(?=\s*(?:<｜tool▁call▁begin｜>|function)|\s*$).*?(?:<｜tool▁calls▁end｜>|\Z)"
    r"|<\|tool_calls_section_begin\|>(?=\s*<\|tool_call_begin\|>|\s*$).*?(?:<\|tool_calls_section_end\|>|\Z)"
    r"|<\|tool_call_begin\|>(?=\s*[A-Za-z_][\w.\-]*:\d|\s*$).*?(?:<\|tool_call_end\|>|\Z)"
    # </param> is the attribute-form alias of </parameter>; strip a tail-only orphan close of either.
    r"|</(?:parameter|param)>\s*\Z",
    _re.DOTALL,
)

# Closed-only: \Z arms would treat a segment boundary as EOS.
_TOOL_XML_CLOSED_RE = _re.compile(
    r"<(?:tool_call|function=[\w-]+)>.*?</(?:tool_call|function)>"
    r"|<\|tool_call>.*?<tool_call\|>"
    r"|</(?:tool_call|function)>"
    r"|<tool_call\|>"
    r"|\[/TOOL_CALLS\]",
    _re.DOTALL,
)


def _gemma_strip_gate(tools) -> set:
    """No tools enabled must yield an empty set: None would strip legitimate answers."""
    names = {
        (t.get("function") or {}).get("name")
        for t in (tools or [])
        if isinstance(t, dict) and isinstance(t.get("function"), dict)
    }
    names.discard(None)
    return names


def _display_tool_name_gate(active_tools):
    """None (no tool list) keeps legacy strip-all; a bare NAME[ARGS] is a call only when NAME is active."""
    names = {
        (t.get("function") or {}).get("name")
        for t in (active_tools or [])
        if isinstance(t, dict) and isinstance(t.get("function"), dict)
    }
    names.discard(None)
    return names or None


def _strip_tool_xml_for_display(
    text: str,
    *,
    auto_heal_tool_calls: bool,
    enabled_tool_names: Optional[set] = None,
) -> str:
    """Only with Auto-Heal on; bare NAME[ARGS] needs an enabled non-execution tool; [TOOL_CALLS] always."""
    if not auto_heal_tool_calls:
        return text
    # No arm edits text holding no sentinel and no ``call:`` (as ``_StreamingDisplayStrip`` relies on): skip the chain.
    if (
        not any(sentinel in text for sentinel in _DISPLAY_STRIP_SENTINELS)
        and _DISPLAY_GEMMA_CALL_RE.search(text) is None
    ):
        return text
    from core.tool_healing import (
        _markerless_promotable,
        _strip_bracket_tag_calls,
        strip_outside_think,
    )

    def _keep_inactive_rehearsal(m) -> str:
        # Deleting a call the parser will not promote leaves the turn empty.
        name = m.groupdict().get("reh")
        if name is not None and not _markerless_promotable(name, enabled_tool_names):
            return m.group(0)
        return ""

    def _strip_segment(seg: str, is_last: bool) -> str:
        # Strips close at each call's real terminator, so a quoted </function> cannot truncate them.
        seg = _strip_mistral_closed_calls(seg)
        # llama-server leaves MiniMax blocks in content when tool_choice is "none".
        seg = _strip_minimax_calls(seg, final = is_last)
        seg = _strip_lfm_calls(seg, final = is_last)
        seg = _strip_bracket_tag_calls(seg, enabled_tool_names = enabled_tool_names)
        if is_last:
            seg = _strip_gemma_wrapperless_calls(seg, enabled_tool_names)
        seg = _strip_glm_calls(seg, final = is_last)
        seg = _strip_function_xml_calls(seg, final = is_last)
        if is_last:
            return _TOOL_XML_RE.sub(_keep_inactive_rehearsal, seg)
        return _TOOL_XML_CLOSED_RE.sub("", seg)

    # Mask blocked-call bodies and lone backticked tags (prose) so these passes do not edit them.
    from core.inference.tool_call_parser import _mask_blocked_bodies, _unmask_blocked_bodies

    masked, bodies = _mask_blocked_bodies(text, enabled_tool_names, mentions = True)
    result = strip_outside_think(masked, _strip_segment)
    if not bodies:
        return result
    restored = _unmask_blocked_bodies(result, bodies)
    return restored if restored is not None else strip_outside_think(text, _strip_segment)


# Every literal some arm of ``_strip_tool_xml_for_display`` needs before it can edit text. Markerless Gemma has
# none and is caught by ``_DISPLAY_GEMMA_CALL_RE``, a superset of ``_GEMMA_BARE_TC_RE``.
_DISPLAY_STRIP_SENTINELS = (
    "<minimax:tool_call>",
    "<tool_call",
    "</tool_call",
    "<|tool_call",
    "<function",
    "</function",
    "[TOOL_CALLS]",
    "[/TOOL_CALLS]",
    "[ARGS]",
    "<|python_tag|>",
    "<｜",
    "</param",
)
_DISPLAY_SENTINEL_OVERLAP = max(len(sentinel) for sentinel in _DISPLAY_STRIP_SENTINELS) - 1
# Lookbehind after the literal keeps ``call`` a literal prefix, so re scans for it instead of trying every position.
_DISPLAY_GEMMA_CALL_RE = _re.compile(r"call(?<!\wcall)\s*:")
# A trailing ``call`` (or a prefix of one) that later text could still turn into ``call:``.
_DISPLAY_GEMMA_TAIL_RE = _re.compile(r"(?<!\w)c(?:a(?:l(?:l\s*)?)?)?\Z")


# A backticked tool tag whose closing backticks have not arrived: it may still become a lone-tag mention (prose,
# see ``tool_healing.tag_mention_spans``), so a stream must not show it and then take it back.
_PENDING_MENTION_RE = _re.compile(
    r"(?<!`)(``?)[ \t]*("
    r"(?:<(?!/?think(?:ing)?>)[^<>`\n]*(?:>[\w.\-]*)?|\[/?[A-Z_]*(?:\][\w.\-]*)?)"
    r"[ \t]*)(`*)\Z"
)
_PENDING_MENTION_MAX_CHARS = 256


def _pending_mention_cut(text: str) -> int:
    """Where to cut a cumulative stream so a still-open backticked tool tag is held back, else -1. The cut keeps
    the backticks, so for a tag the strip would remove anyway the held display equals the full strip."""
    lo = max(0, len(text) - _PENDING_MENTION_MAX_CHARS)
    # The tag holds no backtick, so its opening run is the last one before any trailing closers.
    end = len(text)
    while end > lo and text[end - 1] == "`":
        end -= 1
    i = text.rfind("`", lo, end)
    if i < 0:
        return -1
    while i > lo and text[i - 1] == "`":
        i -= 1
    m = _PENDING_MENTION_RE.match(text, i)
    if m is None or len(m.group(3)) >= len(m.group(1)):
        return -1
    tag = m.group(2).rstrip(" \t")
    if not any(tag.startswith(s) or s.startswith(tag) for s in _DISPLAY_STRIP_SENTINELS):
        return -1
    return m.start(2)


def _hold_pending_mention(text: str, auto_heal_tool_calls: bool) -> str:
    """A cumulative stream event with a still-open backticked tool tag held back; the strips only remove text
    with Auto-Heal on, so only then can a shown tag be taken back."""
    if not auto_heal_tool_calls:
        return text
    cut = _pending_mention_cut(text)
    return text[:cut] if cut >= 0 else text


def _held_mention_display(display_strip, raw_text: str, auto_heal_tool_calls: bool):
    """The display a turn owes when it ends with ``_hold_pending_mention`` still holding a backticked tag, else None.
    Its closing backticks never came, so it is not a mention: the full strip decides, as for a non-streaming reply."""
    if not raw_text or not auto_heal_tool_calls or _pending_mention_cut(raw_text) < 0:
        return None
    return display_strip.strip(raw_text)


# After the first sentinel: ``P + O + B`` with P free of ``<``, ``[``, ``{`` and ``call:``, O one of these openers.
_DISPLAY_HOLD_OPENER_RE = _re.compile(
    r'<tool_call>(?:\s*<function(?:=[\w.\-]+|\s+name="[\w.\-]+")>)?'
    r'|<function(?:=[\w.\-]+|\s+name="[\w.\-]+")>'
)
# Every sentinel but ``</param`` (its end-anchored arm loses to the match at O), plus think and GLM argument tags.
_DISPLAY_HOLD_TRIGGERS = tuple(
    dict.fromkeys(
        tuple(s for s in _DISPLAY_STRIP_SENTINELS if s != "</param")
        + ("<think", "</think", "[THINK", "[/THINK", "<arg_key", "<arg_value", "</arg_value")
    )
)
_DISPLAY_HOLD_OVERLAP = max(len(trigger) for trigger in _DISPLAY_HOLD_TRIGGERS) - 1
# The longest text after a backtick that ``tool_healing.tag_mention_spans`` could still close as a lone-tag mention.
_DISPLAY_HOLD_MENTION_TAG_RE = _re.compile(r"<[^<>`\n]*>?[\w.\-]*[ \t]*")


class _StreamingDisplayStrip:
    """``_strip_tool_xml_for_display`` for a cumulative buffer that grows one token at a time.

    No arm edits text holding no ``_DISPLAY_STRIP_SENTINELS`` and no ``call:``, so such a buffer is returned as is.
    After a sentinel it holds at P while the buffer is ``P + O + B`` (P free of ``<``, ``[``, ``{``, ``call:``; O an
    opener in ``_DISPLAY_HOLD_OPENER_RE``; B free of ``_DISPLAY_HOLD_TRIGGERS`` and ``call:``): every arm either runs
    from O to the end or needs a ``<`` or ``[`` before O. Arms only once the full strip returned exactly P.
    """

    __slots__ = (
        "_auto_heal",
        "_names",
        "_prev",
        "_scanned",
        "_gemma_from",
        "_marked",
        "_hold_out",
        "_hold_dead",
        "_hold_from",
        "_hold_scanned",
        "_hold_gemma_from",
    )

    def __init__(
        self,
        *,
        auto_heal_tool_calls: bool,
        enabled_tool_names: Optional[set] = None,
    ):
        self._auto_heal = auto_heal_tool_calls
        self._names = enabled_tool_names
        self._reset()

    def _reset(self) -> None:
        self._prev = ""
        self._scanned = 0
        self._gemma_from = 0
        self._marked = False
        self._hold_out = None
        self._hold_dead = False
        self._hold_from = 0
        self._hold_scanned = 0
        self._hold_gemma_from = 0

    def _has_sentinel(self, text: str) -> bool:
        start = max(0, self._scanned - _DISPLAY_SENTINEL_OVERLAP)
        if any(text.find(sentinel, start) >= 0 for sentinel in _DISPLAY_STRIP_SENTINELS):
            return True
        # Searched on the whole string from an offset, so ``(?<!\w)`` still reads the character before it.
        if _DISPLAY_GEMMA_CALL_RE.search(text, self._gemma_from) is not None:
            return True
        tail = _DISPLAY_GEMMA_TAIL_RE.search(text, max(self._gemma_from, len(text.rstrip()) - 4))
        self._gemma_from = tail.start() if tail is not None else len(text)
        self._scanned = len(text)
        return False

    def _hold_clean(self, text: str) -> bool:
        """No trigger and no ``call:`` in B, scanning only what was appended since the last call."""
        lo = max(self._hold_from, self._hold_scanned - _DISPLAY_HOLD_OVERLAP)
        if any(text.find(trigger, lo) >= 0 for trigger in _DISPLAY_HOLD_TRIGGERS):
            return False
        if _DISPLAY_GEMMA_CALL_RE.search(text, self._hold_gemma_from) is not None:
            return False
        tail = _DISPLAY_GEMMA_TAIL_RE.search(
            text, max(self._hold_gemma_from, len(text.rstrip()) - 4)
        )
        self._hold_gemma_from = tail.start() if tail is not None else len(text)
        self._hold_scanned = len(text)
        return True

    def _try_hold(self, text: str, out: str) -> None:
        first = min(
            (at for at in (text.find(s) for s in _DISPLAY_STRIP_SENTINELS) if at >= 0),
            default = -1,
        )
        if first < 0:
            self._hold_dead = True
            return
        prefix = text[:first]
        if (
            "<" in prefix
            or "[" in prefix
            or "{" in prefix
            or _DISPLAY_GEMMA_CALL_RE.search(prefix) is not None
        ):
            self._hold_dead = True
            return
        if prefix.rstrip(" \t").endswith("`"):
            # A backticked tag followed by its closing backticks is a mention the strip keeps; wait until B rules it out.
            tag = _DISPLAY_HOLD_MENTION_TAG_RE.match(text, first)
            if tag is not None and tag.end() == len(text):
                return
            if tag is not None and text[tag.end()] == "`":
                self._hold_dead = True
                return
        opener = _DISPLAY_HOLD_OPENER_RE.match(text, first)
        if opener is not None and opener.group().endswith("<tool_call>"):
            # A wrapped ``<function=NAME>`` may still be arriving after the whitespace.
            nxt = opener.end()
            while nxt < len(text) and text[nxt].isspace():
                nxt += 1
            if nxt == len(text) or (text[nxt] == "<" and text.find(">", nxt) < 0):
                return
        if opener is None:
            # ``<tool_call`` or ``<function=NA`` still arriving.
            if text.find(">", first) < 0 and (
                text.startswith("<function", first)
                or (len(text) - first < 11 and "<tool_call>".startswith(text[first:]))
            ):
                return
            self._hold_dead = True
            return
        if out != prefix:
            self._hold_dead = True
            return
        self._hold_from = opener.end()
        self._hold_scanned = opener.end()
        self._hold_gemma_from = opener.end()
        if not self._hold_clean(text):
            self._hold_dead = True
            return
        self._hold_out = out

    def strip(self, text: str) -> str:
        if not self._auto_heal:
            return text
        if not text.startswith(self._prev):
            self._reset()
        self._prev = text
        if not self._marked and self._has_sentinel(text):
            self._marked = True
        if not self._marked:
            return text
        if self._hold_out is not None:
            if self._hold_clean(text):
                return self._hold_out
            self._hold_out = None
            self._hold_dead = True
        out = _strip_tool_xml_for_display(
            text,
            auto_heal_tool_calls = True,
            enabled_tool_names = self._names,
        )
        if not self._hold_dead:
            self._try_hold(text, out)
        return out


class _ReasoningSpanGuard:
    """Display strip that never edits a provenance-recorded reasoning trace.

    ``_THINK_TAG_RE`` closes on the FIRST ``</think>``, so a trace quoting the literal tag
    leaves its own tail exposed to the cleaner while ``wrap["len"]`` still measures the
    unstripped trace; the emitter/splitter then consume the real terminator and the answer as
    thinking. Provenance records the true length, so the recorded span is protected and only
    the answer after it is cleaned. Mirrors the emitter's wrap ledger: a tool loop's later
    synthesis turn opens its own leading ``<think>`` backed by the NEXT wrap entry, so the
    span is claimed per turn rather than always from ``wraps[0]``.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self, think_provenance = None):
        self._prov = think_provenance
        self._consumed = 0
        self._turn_wrap = None
        self._claimed = False
        self._display = None
        self._display_key = None

    @property
    def claimed(self) -> bool:
        """True once the current turn's leading tag is backed by a generator wrap."""
        return self._claimed

    @property
    def claimed_wrap(self):
        """The wrap entry claimed for the current turn (may be ``None`` when the
        ledger recorded the count but not the span)."""
        return self._turn_wrap

    def tool_end(self) -> None:
        # The next synthesis turn restarts its cumulative text and may open a fresh wrap.
        self._turn_wrap = None
        self._claimed = False

    def _wrap_for(
        self,
        text: str,
        wrapped_so_far = None,
    ):
        if self._claimed:
            return self._turn_wrap
        if not self._prov or not text.startswith(self._OPEN):
            return None
        # Use the ledger as of THIS event; a post-drain reducer would see the final aggregate.
        _wrapped = int(self._prov.get("wrapped", 0))
        if wrapped_so_far is not None:
            _wrapped = min(_wrapped, int(wrapped_so_far))
        if _wrapped <= self._consumed:
            # The generator did not wrap this tag: literal model text.
            return None
        wraps = self._prov.get("wraps") or []
        self._turn_wrap = wraps[self._consumed] if self._consumed < len(wraps) else None
        self._consumed += 1
        self._claimed = True
        return self._turn_wrap

    def strip(
        self,
        text: str,
        *,
        auto_heal_tool_calls: bool,
        enabled_tool_names: Optional[set] = None,
        wrapped_so_far = None,
        hold: bool = True,
    ) -> str:
        """``hold=False`` is the end-of-turn strip: a backticked tag still open there is final text."""
        wrap = self._wrap_for(text, wrapped_so_far)
        display = self._display_strip(auto_heal_tool_calls, enabled_tool_names)
        if wrap is None:
            return display.strip(_hold_pending_mention(text, auto_heal_tool_calls and hold))
        # Clamp: mid-stream the close tag has not arrived yet, so the whole text is trace.
        end = min(len(self._OPEN) + int(wrap.get("len", 0)) + len(self._CLOSE), len(text))
        return text[:end] + display.strip(
            _hold_pending_mention(text[end:], auto_heal_tool_calls and hold)
        )

    def _display_strip(
        self, auto_heal_tool_calls: bool, enabled_tool_names
    ) -> "_StreamingDisplayStrip":
        """Returns exactly ``_strip_tool_xml_for_display`` for any input; a buffer that does not extend the last
        one resets it, so a new turn or a moved span start is handled."""
        key = (bool(auto_heal_tool_calls), enabled_tool_names)
        if self._display is None or self._display_key != key:
            self._display = _StreamingDisplayStrip(
                auto_heal_tool_calls = auto_heal_tool_calls,
                enabled_tool_names = enabled_tool_names,
            )
            # A copy: the caller's set may change between events.
            self._display_key = (
                key[0],
                None if enabled_tool_names is None else frozenset(enabled_tool_names),
            )
        return self._display


def _strip_tool_xml(text: str, enabled_tool_names: Optional[set] = None) -> str:
    # Mistral pre-strip kept explicit so the regression guards see it.
    text = _strip_mistral_closed_calls(text)
    return _strip_tool_xml_for_display(
        text, auto_heal_tool_calls = True, enabled_tool_names = enabled_tool_names
    )


logger = get_logger(__name__)
