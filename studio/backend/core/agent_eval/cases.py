# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: an answer reported as wrong becomes a case the benchmark can ask again.

A case is a question and what the answer has to say, with no name of who reported it, no answer and no
conversation: it can be kept, given to somebody else, and run on another model or version. What looks
personal is taken out before the owner reads the draft; only a person can tell whether something is left.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Iterable

from .tasks import EvalTask

CATEGORY = "reported"
MOST_LINES = 20
LONGEST_QUESTION = 20_000
LONGEST_LINE = 300
_ID = re.compile(r"^reported-[0-9a-f]{12}$")

_PERSONAL = (
    ("[email]", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("[iban]", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b")),
    ("[tax code]", re.compile(r"\b[A-Z]{6}\d{2}[A-Z]\d{2}[A-Z]\d{3}[A-Z]\b", re.IGNORECASE)),
    # With its prefix or as a mobile number written in groups: a bare run of digits may be a quantity.
    ("[phone]", re.compile(r"(?<![\w+])(?:\+|00)\d{2}[ .-]?\d{2,4}(?:[ .-]?\d{2,4}){2,3}(?!\w)")),
    ("[phone]", re.compile(r"(?<![\w.,+-])3\d{2}[ -]\d{3}[ -]?\d{4}(?![\w.,]\d|\w)")),
    (
        "[number]",
        re.compile(
            r"(?i)(?<=matricola )\w*\d\w*|(?<=matricola: )\w*\d\w*|(?<=student id )\w*\d\w*"
        ),
    ),
    (
        "[name]",
        re.compile(
            r"(?:(?<=mi chiamo )|(?<=Mi chiamo )|(?<=my name is )|(?<=My name is ))"
            r"[A-ZÀ-Þ][\w'’-]+(?: [A-ZÀ-Þ][\w'’-]+){0,2}"
        ),
    ),
)


def without_personal_data(text: str, names: Iterable[str] = ()) -> tuple[str, int]:
    """(the text, how many things were taken out). ``names``: the accounts of this installation."""
    from hub.utils.host_paths import redact_paths_in_text
    from utils.log_redaction import redact_log_text

    text = redact_log_text(text)
    taken = text.count("<redacted>")
    for put, pattern in _PERSONAL:
        text, count = pattern.subn(put, text)
        taken += count
    for name in sorted({n.strip() for n in names if len(n.strip()) > 2}, key = len, reverse = True):
        text, count = re.subn(rf"(?i)(?<!\w){re.escape(name)}(?!\w)", "[name]", text)
        taken += count
    before = text.count("<path>")
    text = redact_paths_in_text(text)
    return text, taken + text.count("<path>") - before


def draft(report: dict, names: Iterable[str] = ()) -> dict:
    """What the report already says, for a person to finish. The right answer is offered as what has to
    be said only when it is short enough to be looked for word by word."""
    names = list(names)
    question, taken = without_personal_data(report["question"][:LONGEST_QUESTION], names)
    expected, more = without_personal_data(report["expected"], names)
    lines = [line.strip() for line in expected.splitlines() if line.strip()]
    return {
        "question": question.strip(),
        "must": lines if len(lines) <= MOST_LINES and all(len(x) <= 80 for x in lines) else [],
        "mustNot": [],
        "taken": taken + more,
    }


def case_id(report_id: str) -> str:
    return f"reported-{report_id[:12]}"


def exported(report: dict) -> dict:
    """What may leave this computer: nothing of the person, the answer or the conversation."""
    case = report["case"]
    return {
        "id": case_id(report["id"]),
        "kind": report["kind"],
        "question": case["question"],
        "must": case["must"],
        "mustNot": case["mustNot"],
        "reportedOn": report["version"],
    }


def _lines(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > MOST_LINES:
        raise ValueError(f"at most {MOST_LINES} lines")
    lines = tuple(line.strip() for line in value if isinstance(line, str) and line.strip())
    if len(lines) != len(value) or any(len(line) > LONGEST_LINE for line in lines):
        raise ValueError(f"each line is a text of at most {LONGEST_LINE} characters")
    if any(not any(_tokens(part) for part in line.split("|")) for line in lines):
        raise ValueError("a line has nothing that can be looked for")
    return lines


def to_task(case: Any) -> EvalTask:
    """A case as a task of the benchmark. ValueError when it cannot be one."""
    if not isinstance(case, dict) or not _ID.match(str(case.get("id"))):
        raise ValueError("not a case made from a report")
    question = case.get("question")
    if not isinstance(question, str) or not question.strip() or len(question) > LONGEST_QUESTION:
        raise ValueError("the case has no question")
    must, must_not = _lines(case.get("must")), _lines(case.get("mustNot"))
    if not must and not must_not:
        raise ValueError("the case does not say what the answer has to say, or must not say")
    return EvalTask(
        id = case["id"],
        category = CATEGORY,
        prompt = question.strip(),
        files = {},
        says = must,
        never_says = must_not,
    )


def read_file(path: str) -> EvalTask:
    with open(path, encoding = "utf-8") as handle:
        return to_task(json.load(handle))


# --- what an answer says ---------------------------------------------------------------------------

_RAISED = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_SAME = str.maketrans(
    {
        "−": "-",
        "–": "-",
        "·": "*",
        "⋅": "*",
        "×": "*",
        "µ": "μ",
        "’": "'",
        "\u00a0": " ",
        "\u202f": " ",
    }
)


def _plain(text: str) -> str:
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m: "^" + m[0].translate(_RAISED), text)
    text = re.sub(r"\\(?:cdot|times)\b", "*", text)
    text = re.sub(r"\\(?:text|mathrm|mathbf|left|right|boxed)\b|\\[,;:! ]|[{}$`]|\*\*|__", "", text)
    text = unicodedata.normalize("NFKC", text.translate(_SAME)).casefold()
    return re.sub(r"(?<=\d),(?=\d)", ".", text)


def _tokens(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)*|[^\W\d_]+|[^\w\s]", _plain(text))


def _pattern(wanted: str) -> str:
    tokens = _tokens(wanted)
    first, last = tokens[0], tokens[-1]
    start = r"(?<![\d.])" if first[0].isdigit() else r"(?<![^\W\d_])" if first[0].isalpha() else ""
    end = r"(?!\d|\.\d)" if last[-1].isdigit() else r"(?![^\W_])" if last[-1].isalpha() else ""
    return start + r"\s*".join(map(re.escape, tokens)) + end


def says(answer: str, wanted: str) -> bool:
    """Whether the answer says it, however it writes numbers, powers and spaces. A line may hold more
    ways to say the same thing, divided by ``|``."""
    plain = _plain(answer)
    return any(
        re.search(_pattern(part), plain) is not None for part in wanted.split("|") if _tokens(part)
    )


def judged(task: EvalTask, answer: str) -> tuple[list[str], list[str]]:
    """(what the answer had to say and does not, what it says and must not)."""
    return (
        [line for line in task.says if not says(answer, line)],
        [line for line in task.never_says if says(answer, line)],
    )


def problem(task: EvalTask, answer: str) -> str:
    missing, unwanted = judged(task, answer)
    parts = [f"the answer does not say: {'; '.join(missing)}"] if missing else []
    if unwanted:
        parts.append(f"the answer says: {'; '.join(unwanted)}")
    return ". ".join(parts)
