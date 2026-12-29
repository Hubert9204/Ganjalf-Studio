"""Ganjalf: a thought going in circles, caught while it streams.

Local models under an agent loop sometimes repeat the same few sentences for minutes ("Actually,
I think the issue might be ... This should work. ... OK, I'm going in circles.") until the
thinking budget runs out: at 12 tokens a second that was 8-9 minutes per round in a Qwen3.6
35B-A3B session, three times in one task. The tool loop cuts such a thought as if the window had
ended it, keeps what was new in it, and asks the model to act.
"""

from __future__ import annotations

import re

# How much new reasoning arrives between two checks (the check is cheap, the stream is not).
CHECK_EVERY_CHARS = 1500
# A sentence this long that comes back this often is a loop, not a recap.
MIN_SENTENCE_CHARS = 40
MIN_REPEATS = 4
# And the repeats must be a real share of the thought, not one phrase in a long one.
MIN_REPEATED_SHARE = 0.25
_PROGRESS_CHARS = 700

_SPLIT = re.compile(r"(?<=[.!?:])\s+|\n+")
_SPACES = re.compile(r"\s+")
_LETTERS = re.compile(r"[^\W\d_]{2,}")


def _sentences(text: str) -> list[str]:
    return [
        _SPACES.sub(" ", part).strip() for part in _SPLIT.split(text or "") if part and part.strip()
    ]


def _key(sentence: str) -> str:
    return sentence.lower().rstrip(".!?:")


# A loop that starts late hides in the share of a long text: Gemma 4 thought for 30,000 new
# characters, then repeated one paragraph for 10,000 more, under the share of the whole (QA B-024).
# The tail is checked on its own too.
TAIL_CHARS = 8000


def is_looping(
    reasoning: str,
    times: int = MIN_REPEATS,
    share: float = MIN_REPEATED_SHARE,
    news: float = 1.0,
) -> bool:
    """Whether the thought, or its latest part, repeats the same long sentences over and over. ``news``: how
    much of what stands between the repeats may be said for the first time, before it is no loop."""
    text = reasoning or ""
    if _repeats(text, times, share, news):
        return True
    if len(text) > TAIL_CHARS:
        tail = text[-TAIL_CHARS:]
        # Start on a sentence boundary so the first, cut sentence is not miscounted.
        cut = _SPLIT.search(tail)
        return _repeats(tail[cut.end() :] if cut else tail, times, share, news)
    return False


def _repeats(reasoning: str, times: int, share: float, news: float) -> bool:
    # A rule of dashes around a comment, or under a heading, is no sentence however often it stands.
    sentences = [
        s for s in _sentences(reasoning) if len(s) >= MIN_SENTENCE_CHARS and _LETTERS.search(s)
    ]
    if len(sentences) < times * 2:
        return False
    counts: dict[str, int] = {}
    for sentence in sentences:
        key = _key(sentence)
        counts[key] = counts.get(key, 0) + 1
    often, most = max(counts.items(), key = lambda item: item[1])
    if most < times:
        return False
    if news < 1 and _new_lines(reasoning, often) >= news:
        return False
    repeated = sum(len(key) * (n - 1) for key, n in counts.items() if n >= 2)
    total = sum(len(s) for s in sentences)
    return total > 0 and repeated / total >= share


_COUNTER = re.compile(r"\W*[^\W\d]+(?:\s+[^\W\d]+)?\s*\d+\W*")  # "Attempt 17:" says nothing new


def _new_lines(text: str, often: str) -> float:
    """Of the lines from the first to the last that hold the sentence ``often``, how many say something for the
    first time. One paragraph without line ends is no list: 0."""
    lines = []
    for line in text.splitlines():
        said = [_key(s) for s in _sentences(line) if _LETTERS.search(s)]
        if said:
            lines.append(said)
    holding = [i for i, said in enumerate(lines) if often in said]
    if len(holding) < MIN_REPEATS:
        return 0.0
    seen: set[str] = set()
    new = 0
    between = lines[holding[0] : holding[-1] + 1]
    for said in between:
        fresh = {s for s in said if s not in seen and not _COUNTER.fullmatch(s)}
        new += bool(fresh)
        seen |= fresh
    return new / len(between)


def loop_progress(reasoning: str) -> str:
    """What the thought had, each sentence once, for the note that stands in for it."""
    seen: set[str] = set()
    kept: list[str] = []
    for sentence in _sentences(reasoning):
        key = _key(sentence)
        if key in seen:
            continue
        seen.add(key)
        kept.append(sentence)
    text = " ".join(kept)
    if len(text) > _PROGRESS_CHARS:
        text = "… " + text[-_PROGRESS_CHARS:].lstrip()
    return f"Where I had got to (my thinking was repeating itself, so it was stopped):\n{text}"


def loop_message() -> str:
    """The user turn after a cut loop: act on evidence, do not think the same thing again."""
    return (
        "Your thinking was going in circles (the same sentences over and over), so it was "
        "stopped. Do not reason about it again from memory. Act now with a tool that gives you "
        "new facts: read the code you suspect, run the check again, or add a console.log / print "
        "at the suspected spot and run it. If you already know the fix, make it."
    )


# Ganjalf: the same check on the visible answer, for models with no thinking block (Qwen3-Coder-Next
# wrote one paragraph 29 times in a row). The answer is cut once per response and the model asked
# to act or finish; a second loop in the same response just ends there.
MAX_ANSWER_LOOP_NUDGES = 1


# A few words over and over: too short for a sentence. Qwen4 slipped on one word of a guide, wrote "In quattro_AI."
# some thirty times, excused itself, began again and fell in the same place, three times.
_STUTTER = re.compile(r"(\S.{5,79}?)(?:\s*\1){24,}\W*\Z", re.DOTALL)
_STUTTER_CHARS = 2500


def stutters(answer: str, asked: str = "") -> bool:
    """Whether the end of the answer is the same few words again and again, which the user did not ask for."""
    found = _STUTTER.search((answer or "")[-_STUTTER_CHARS:])
    if found is None:
        return False
    # Rules, dots and rows of zeros hold no word; "write 100 times I must study" does, and is a request.
    words = _LETTERS.findall(found.group(1).lower())
    return bool(words) and not all(word in asked.lower() for word in words)


# (how often, how much of it) before what the user reads is a loop. A program says the same line many times
# because it has to, and a page or a table of data does little else.
# "Say where each sentence comes from": the name of the document ends every line, and every line is new.
_NEWS = 0.4
_PROSE, _PROGRAM, _DATA = (MIN_REPEATS, MIN_REPEATED_SHARE), (8, 0.5), (24, 0.9)


def answer_repeats(answer: str) -> bool:
    """is_looping() for what the user reads: its programs are judged apart, and less strictly."""
    parts: dict[tuple[int, float], list[str]] = {_PROSE: [], _PROGRAM: [], _DATA: []}
    text, at, marks, kind = answer or "", 0, "", _PROSE
    for m in _FENCE.finditer(text):
        if marks and not (m.group(1).startswith(marks) and not m.group(2)):
            continue
        parts[kind].append(text[at : m.start()])
        at = m.end()
        if marks:
            marks, kind = "", _PROSE
        else:
            marks, kind = m.group(1), _DATA if m.group(2).lower() in _ROWS else _PROGRAM
    parts[kind].append(text[at:])
    return any(is_looping("\n".join(found), *limits, _NEWS) for limits, found in parts.items())


def answer_is_looping(answer: str, asked: str = "") -> bool:
    return answer_repeats(answer) or stutters(answer, asked)


# Going back to before the slip, instead of ending there. Two tries: the model slipped on that word once already.
MAX_SLIP_RESUMES = 2
_SLIP_TIMES = 24
_SLIP_CHARS = 300


def _run(text: str) -> tuple[int, int]:
    """(where the end of ``text`` begins to be one piece again and again, how long the piece is), or (-1, 0)."""
    end = len(text)
    for size in range(6, 81):
        if text[end - size :] != text[end - 2 * size : end - size]:
            continue
        start = end - 2 * size
        while start > 0 and text[start - 1] == text[start - 1 + size]:
            start -= 1
        return start, size
    return -1, 0


_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*([\w+#-]*)[^\n]*$", re.M)
# What stands in rows, one like the other, because it is data.
_ROWS = {
    "json",
    "csv",
    "tsv",
    "yaml",
    "yml",
    "toml",
    "xml",
    "text",
    "txt",
    "markdown",
    "md",
    "html",
    "svg",
    "latex",
    "tex",
    "",
}
_FILLERS = {"none", "null", "true", "false", "undefined", "nan", "void", "zero", "pass"}


def open_code(answer: str) -> tuple[int, str, str]:
    """(where the code block still open begins, its marks, its language), or (-1, "", "")."""
    at, marks, language = -1, "", ""
    for m in _FENCE.finditer(answer or ""):
        if at < 0:
            at, marks, language = m.start(), m.group(1), m.group(2).lower()
        elif m.group(1).startswith(marks) and not m.group(2):
            at, marks, language = -1, "", ""
    return at, marks, language


def slip(answer: str, asked: str = "") -> tuple[int, bool]:
    """(where a slip into the same few words begins, whether it is certain), or (-1, False). Cheap enough for
    every token: the page is not shown a slip that has only begun, which most of the time is an ordinary "null,
    null," and comes out with the next word."""
    text = (answer or "")[-_STUTTER_CHARS:]
    start, size = _run(text)
    if start < 0:
        return -1, False
    words = _LETTERS.findall(text[-size:].lower())
    if not words or all(word in asked.lower() for word in words):
        return -1, False
    # Rows of a table of values, in a program or in an answer that is data, are the user's business. In a program
    # "corrente = fine" eighty times is not: seen live, twice in thirteen.
    if (answer or "").lstrip()[:1] in ("{", "["):
        return -1, False
    code, _marks, language = open_code(answer)
    if code >= 0 and (
        language in _ROWS or not any(len(w) > 3 and w not in _FILLERS for w in words)
    ):
        return -1, False
    length = len(text) - start
    certain = length >= _SLIP_TIMES * size and length >= _SLIP_CHARS
    return len(answer) - len(text) + start, certain


def before_slip(answer: str, start: int) -> str:
    """The answer up to the sentence or line the slip is in, to go on from there. In a program, up to where the
    program begins: half of one cannot be joined to the rest on a page that has already shown more."""
    kept = answer[:start]
    code = open_code(kept)[0]
    if code >= 0:
        return kept[:code]
    ends = [m.end() for m in re.finditer(r"[.!?:;]\s+|\n+", kept[-400:])]
    if ends:
        return kept[: len(kept) - len(kept[-400:]) + ends[-1]]
    return kept if len(kept) > 400 else ""


def asked_in(messages: list) -> str:
    """The text of the user's last message."""
    for message in reversed(messages or []):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
            return " ".join(
                part["text"]
                for part in content or []
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
    return ""


def answer_progress(answer: str) -> str:
    """The answer with every repeated sentence kept once."""
    seen: set[str] = set()
    kept: list[str] = []
    for sentence in _sentences(answer):
        key = _key(sentence)
        if key in seen:
            continue
        seen.add(key)
        kept.append(sentence)
    return " ".join(kept)


def answer_loop_message() -> str:
    return (
        "Your answer was repeating the same sentences over and over, so it was stopped; it is "
        "shown above once. Do not write it again. Either call a tool that gives you something "
        "new, or give the final answer now in a few lines, with anything still unchecked."
    )
