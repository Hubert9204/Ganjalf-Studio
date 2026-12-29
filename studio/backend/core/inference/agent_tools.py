"""Ganjalf: Claude Code-style tools for the coding agent.

* ``todo_write`` - the task list (Claude Code's TodoWrite): the model writes its plan, keeps one
  item in progress and ticks items off; the chat shows it as a checklist.
* ``read_file`` - numbered lines of a file, by range (Read).
* ``grep`` - search file contents with a regular expression (Grep).
* ``glob`` - list files by pattern, newest first (Glob).
* ``ask_user`` - a question with options the user picks from (AskUserQuestion); the turn ends.

read_file also opens Jupyter notebooks (cells with their outputs), PDFs (text by page) and
describes images (size, then view_image to see them).

They are offered with the local code tools (terminal), read only the conversation's working
directory (the same paths edit_file may use), and never run code.
"""

from __future__ import annotations

import fnmatch
import logging
import os
import re
import threading
from typing import Optional

logger = logging.getLogger(__name__)

TODO_STATUSES = ("pending", "in_progress", "completed", "blocked", "cancelled")
MAX_TODOS = 40
READ_DEFAULT_LINES = 400
READ_MAX_LINES = 2000
READ_MAX_CHARS = 60_000
LINE_MAX_CHARS = 2000
GREP_MAX_MATCHES = 200
GREP_MAX_FILE_BYTES = 2 * 1024 * 1024
GLOB_MAX_RESULTS = 300
SCAN_MAX_FILES = 20_000
# Folders a search skips unless the pattern or path names them.
SKIPPED_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".next",
        ".cache",
        "dist",
        "build",
        ".ganjalf",
        ".ganjalf-copy",
    }
)

_todos_lock = threading.Lock()
# The lists this server has seen, by (account, chat); storage/agent_work_db.py keeps them across restarts.
_todos: dict[tuple[str, str], list[dict]] = {}
# Same list sent again, in a row: the model is circling, not working.
_todo_repeats: dict[tuple[str, str], int] = {}
MAX_CACHED_LISTS = 500
# A result that starts with this changed nothing; the tool loop counts these to stop the circling.
TODO_UNCHANGED = "No change:"
_TODO_MARKS = {
    "completed": "[x]",
    "in_progress": "[>]",
    "pending": "[ ]",
    "blocked": "[!]",
    "cancelled": "[-]",
}


# --- todo_write ---------------------------------------------------------------------------


def _clean_todos(todos) -> "list[dict] | str":
    """The list the model sent, checked; a str is the error to answer with."""
    if isinstance(todos, str):
        import json
        try:
            todos = json.loads(todos)
        except ValueError:
            return "Error: todos must be a list of {content, status} objects."
    if not isinstance(todos, list) or not todos:
        return "Error: todos must be a non-empty list of {content, status} objects."
    if len(todos) > MAX_TODOS:
        return f"Error: at most {MAX_TODOS} items; group small steps together."
    clean = []
    for item in todos:
        if not isinstance(item, dict):
            return "Error: each item needs content and status."
        content = str(item.get("content") or "").strip()
        status = str(item.get("status") or "pending").strip().lower()
        if not content:
            return "Error: an item has no content."
        if status not in TODO_STATUSES:
            return f"Error: status must be one of {', '.join(TODO_STATUSES)} (got {status!r})."
        entry = {"content": content[:300], "status": status}
        active = str(item.get("activeForm") or item.get("active_form") or "").strip()
        if active:
            entry["activeForm"] = active[:300]
        # Not in the tool's schema (small models do better without them), kept when a client sends them.
        for field, names in (
            ("id", ("id",)),
            ("dependsOn", ("depends_on", "dependsOn")),
            ("result", ("result",)),
            ("error", ("error",)),
        ):
            value = next((item[name] for name in names if item.get(name)), None)
            if value is not None:
                entry[field] = value
        clean.append(entry)
    return clean


def _todo_key(session_id: Optional[str], thread_id: Optional[str]) -> tuple[str, str]:
    """A project's chats share session_id, so the chat's own id comes first: each has its own list."""
    from storage.agent_work_db import scope_for
    from utils.account_context import current_account_id

    return current_account_id(), scope_for(session_id, thread_id).list_key


def _stored_todos(session_id: Optional[str], thread_id: Optional[str]) -> list[dict]:
    """The chat's list from before a restart; [] when there is none or it cannot be read."""
    from storage import agent_work_db as db

    try:
        scope = db.scope_for(session_id, thread_id)
        if not db.storable(scope):
            return []
        stored = db.current_list(scope)
    except Exception:  # noqa: BLE001 -- a storage problem must never stop the agent
        logger.warning("could not read the stored task list", exc_info = True)
        return []
    out = []
    for task in stored:
        entry = {"id": task["id"], "content": task["content"], "status": task["status"]}
        if task["activeForm"]:
            entry["activeForm"] = task["activeForm"]
        if task["interrupted"]:
            entry["interrupted"] = True
        out.append(entry)
    return out


def _store_todos(session_id: Optional[str], thread_id: Optional[str], todos: list[dict]) -> None:
    """Write the list through to the account's database, and note the items' ids in it."""
    from storage import agent_work_db as db
    try:
        scope = db.scope_for(session_id, thread_id)
        if db.storable(scope):
            for item, task_id in zip(todos, db.save_list(scope, todos)):
                item["id"] = task_id
    except Exception:  # noqa: BLE001 -- the list still works from memory
        logger.warning("could not store the task list", exc_info = True)


def _known_todos(
    session_id: Optional[str], thread_id: Optional[str]
) -> tuple[tuple[str, str], Optional[list[dict]]]:
    key = _todo_key(session_id, thread_id)
    with _todos_lock:
        if key in _todos:
            return key, _todos[key]
    return key, _stored_todos(session_id, thread_id) or None


def todo_write(
    arguments: dict,
    session_id: Optional[str],
    thread_id: Optional[str] = None,
) -> str:
    clean = _clean_todos((arguments or {}).get("todos"))
    if isinstance(clean, str):
        return clean
    key, previous = _known_todos(session_id, thread_id)
    with _todos_lock:
        # No status moved: a reworded item is not progress (models reword to look busy).
        unchanged = previous is not None and [item["status"] for item in previous] == [
            item["status"] for item in clean
        ]
        _todo_repeats[key] = _todo_repeats.get(key, 0) + 1 if unchanged else 0
        repeats = _todo_repeats[key]
    unchecked = _completed_after_interruption(previous or [], clean)
    _store_todos(session_id, thread_id, clean)
    with _todos_lock:
        _todos.pop(key, None)
        _todos[key] = clean
        while len(_todos) > MAX_CACHED_LISTS:
            oldest = next(iter(_todos))
            _todos.pop(oldest)
            _todo_repeats.pop(oldest, None)
    if unchanged:
        return _unchanged_note(clean, repeats)
    done = sum(item["status"] == "completed" for item in clean)
    doing = [item for item in clean if item["status"] == "in_progress"]
    left = [item for item in clean if item["status"] in ("pending", "in_progress")]
    blocked = [item for item in clean if item["status"] == "blocked"]
    lines = [f"{_TODO_MARKS[item['status']]} {item['content']}" for item in clean]
    advice = []
    if unchecked:
        advice.append(
            "The server had stopped while you were working on "
            + ", ".join(f"'{content}'" for content in unchecked)
            + ": make sure you checked the result before calling it done."
        )
    if len(doing) > 1:
        advice.append("Keep exactly one item in_progress at a time.")
    if not doing and left:
        advice.append("Mark the item you start now as in_progress.")
    if left:
        advice.append("Update the list as soon as an item is done (do not batch the updates).")
    elif blocked:
        advice.append("What is left is blocked: tell the user what it needs.")
    else:
        advice.append("All items are done: verify the result, then give the final answer.")
    return (
        f"Task list updated ({done}/{len(clean)} done):\n"
        + "\n".join(lines)
        + "\n"
        + " ".join(advice)
    )


def _completed_after_interruption(previous: list[dict], clean: list[dict]) -> list[str]:
    """Items a restart interrupted that the model now calls completed."""
    from storage.agent_work_db import match_items

    interrupted = {item["id"] for item in previous if item.get("interrupted") and item.get("id")}
    if not interrupted:
        return []
    return [
        item["content"]
        for item, task_id in zip(clean, match_items(previous, clean))
        if task_id in interrupted and item["status"] == "completed"
    ]


def _unchanged_note(clean: list[dict], repeats: int) -> str:
    """The list did not move: name the one thing to do, so the next call is the work itself."""
    doing = next((item for item in clean if item["status"] == "in_progress"), None)
    doing = doing or next((item for item in clean if item["status"] == "pending"), None)
    times = "" if repeats < 2 else f" You have now sent it {repeats + 1} times in a row."
    if doing is None and any(item["status"] == "blocked" for item in clean):
        step = "What is left is blocked: tell the user what it needs."
    elif doing is None:
        step = "Every item is completed: verify the result, then give the final answer."
    else:
        step = (
            f"Do this item now: '{doing['content']}'. Your next tool call must be that work "
            "itself, e.g. edit_file to write a file or terminal to run a command. If it is "
            "already done, mark it completed and set the next one in_progress."
        )
    return (
        f"{TODO_UNCHANGED} no item changed status since the list you last sent, so this "
        f"call did nothing useful.{times} Do not call todo_write again until an item's status "
        f"changes. {step}"
    )


def current_todos(session_id: Optional[str], thread_id: Optional[str] = None) -> list[dict]:
    return list(_known_todos(session_id, thread_id)[1] or [])


def forget_todos(thread_id: Optional[str] = None) -> None:
    """Drop cached lists so the next read comes from the database (one chat's, or every one)."""
    with _todos_lock:
        for key in [k for k in _todos if thread_id is None or k[1] == thread_id]:
            _todos.pop(key, None)
            _todo_repeats.pop(key, None)


def interrupted_note(session_id: Optional[str], thread_id: Optional[str] = None) -> str:
    """For the system prompt: the server stopped in the middle of this chat's work. Goes away when
    the list is next updated or the user decides in the app."""
    try:
        waiting = [item for item in current_todos(session_id, thread_id) if item.get("interrupted")]
    except Exception:  # noqa: BLE001 -- a hint must never break a chat
        return ""
    if not waiting:
        return ""
    names = "; ".join(f"'{item['content']}'" for item in waiting[:5])
    resumed = any(item["status"] == "pending" for item in waiting)
    asked = " The user wants it resumed." if resumed else ""
    return (
        f"INTERRUPTED WORK: the server stopped while you were working on {names}. It is not done: "
        f"nobody knows how far it got.{asked} Before resuming it, look at what is "
        "already there (read the files, git status, run the checks). Do not repeat a command that "
        "changes something outside the project (a deploy, a push, a payment, a migration) unless "
        "you can see it did not happen; if you cannot tell, ask the user. Then update the task list."
    )


def interrupted_left(session_id: Optional[str], thread_id: Optional[str] = None) -> str:
    """Said once at the end of a turn that worked: the list still calls a step interrupted, and so does the
    page, for ever, when the work was finished without saying so. The model says how it stands; nothing here does."""
    try:
        waiting = [item for item in current_todos(session_id, thread_id) if item.get("interrupted")]
    except Exception:  # noqa: BLE001 -- a hint must never break a chat
        return ""
    if not waiting:
        return ""
    names = "; ".join(f"'{item['content']}'" for item in waiting[:5])
    return (
        "(Written by Ganjalf, not by the user.) The task list of this chat still marks as interrupted: "
        f"{names}. Call todo_write now with the whole list as it really stands: completed only for what you "
        "have done or found done and checked, blocked or pending for the rest. Do not repeat your answer: "
        "after the call add at most one sentence, only if something is still to do."
    )


# --- read_file ------------------------------------------------------------------------------


def _resolve(raw: str, session_id, disable_sandbox) -> tuple[Optional[str], str]:
    from .tools import _STUDIO_CREDENTIAL_BLOCKED, _edit_file_resolve, _references_studio_credential

    if _references_studio_credential(str(raw or "")):
        return None, _STUDIO_CREDENTIAL_BLOCKED
    target, error = _edit_file_resolve(str(raw or ""), session_id, disable_sandbox)
    if error:
        return None, error.replace("edit_file can write", "these tools can read")
    if _references_studio_credential(target):
        return None, _STUDIO_CREDENTIAL_BLOCKED
    return target, ""


def _shown(path: str, session_id) -> str:
    """Path as the model should pass it back: relative to the working directory when inside it."""
    from .tools import _get_workdir

    try:
        workdir = os.path.realpath(_get_workdir(session_id))
        relative = os.path.relpath(path, workdir)
    except (OSError, ValueError):
        return path
    return path if relative.startswith("..") else relative.replace(os.sep, "/")


def _int(value, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _not_here(path, instead: str) -> str:
    """A document of the project was looked for three times among the files: "No matches" sounded as if it was there."""
    return (
        f"Error: {path} does not exist in the working folder. {instead} A document added to the chat or to the "
        "project is not a file here: it is read with search_knowledge_base."
    )


def read_file(
    arguments: dict,
    session_id: Optional[str],
    disable_sandbox: bool = False,
) -> str:
    arguments = arguments or {}
    target, error = _resolve(arguments.get("path"), session_id, disable_sandbox)
    if error:
        return error
    if os.path.isdir(target):
        return f"Error: {arguments.get('path')} is a folder; use glob to list it."
    if not os.path.isfile(target):
        return _not_here(arguments.get("path"), "Use glob to find the file.")
    extension = os.path.splitext(target)[1].lower()
    if extension in IMAGE_EXTENSIONS:
        return _describe_image(target, arguments.get("path"))
    if extension == ".pdf":
        return _read_pdf(target, arguments)
    lines = None
    if extension == ".ipynb":
        lines = _notebook_lines(target)
        if isinstance(lines, str):
            return lines
    else:
        with open(target, "rb") as handle:
            head = handle.read(8192)
        if b"\x00" in head:
            return f"Error: {arguments.get('path')} is a binary file (use view_image for images)."
    return _numbered(lines if lines is not None else target, arguments)


IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff"})
PDF_MAX_PAGES = 20
PDF_TIMEOUT_S = 60
NOTEBOOK_OUTPUT_CHARS = 4000


def _numbered(source, arguments: dict) -> str:
    """Numbered lines of a file path, or of a list of lines already rendered (a notebook)."""
    offset = _int(arguments.get("offset"), 1, 1, 10**9)
    limit = _int(arguments.get("limit"), READ_DEFAULT_LINES, 1, READ_MAX_LINES)
    out: list[str] = []
    chars = 0
    total = 0
    stopped_at = None
    if isinstance(source, list):
        from contextlib import nullcontext
        opened = nullcontext(source)
    else:
        opened = open(source, "r", encoding = "utf-8", errors = "replace")
    with opened as handle:
        for number, line in enumerate(handle, start = 1):
            total = number
            if number < offset:
                continue
            if stopped_at is not None:
                continue
            text = line.rstrip("\n").rstrip("\r")
            if len(text) > LINE_MAX_CHARS:
                text = text[:LINE_MAX_CHARS] + f" ... ({len(text) - LINE_MAX_CHARS} chars cut)"
            entry = f"{number:>6}\t{text}"
            if len(out) >= limit or chars + len(entry) > READ_MAX_CHARS:
                stopped_at = number
                continue
            out.append(entry)
            chars += len(entry) + 1
    if total == 0:
        return f"{arguments.get('path')} is empty."
    if offset > total:
        return f"Error: {arguments.get('path')} has {total} lines; offset {offset} is past the end."
    shown_to = offset + len(out) - 1
    footer = (
        f"\n\n(lines {offset}-{shown_to} of {total}; continue with offset={stopped_at})"
        if stopped_at is not None
        else f"\n\n(lines {offset}-{shown_to} of {total})"
    )
    return "\n".join(out) + footer


def _describe_image(target: str, shown: str) -> str:
    size = os.path.getsize(target)
    try:
        from PIL import Image
        with Image.open(target) as image:
            what = f"{image.format or 'image'}, {image.width}x{image.height} px, {_size(size)}"
    except Exception:
        what = _size(size)
    return (
        f"{shown} is an image ({what}). read_file shows text only: open it with view_image to "
        "see the pixels."
    )


def _notebook_lines(target: str):
    """A Jupyter notebook as text: each cell under a header, code with its text outputs."""
    import json

    try:
        with open(target, "r", encoding = "utf-8", errors = "replace") as handle:
            notebook = json.load(handle)
    except (OSError, ValueError) as exc:
        return f"Error: not a readable notebook ({exc})."
    cells = notebook.get("cells") if isinstance(notebook, dict) else None
    if not isinstance(cells, list):
        return "Error: not a readable notebook (no cells)."
    language = ((notebook.get("metadata") or {}).get("kernelspec") or {}).get(
        "language"
    ) or "python"

    def text(value) -> str:
        return "".join(value) if isinstance(value, list) else str(value or "")

    lines: list[str] = []
    for index, cell in enumerate(cells, start = 1):
        if not isinstance(cell, dict):
            continue
        kind = cell.get("cell_type") or "code"
        count = cell.get("execution_count")
        label = f"[{count}]" if kind == "code" and count is not None else ""
        lines.append(f"# %% Cell {index} ({kind}){' ' + label if label else ''}")
        source = text(cell.get("source"))
        if kind == "code":
            lines.append(f"```{language}")
            lines.extend(source.splitlines())
            lines.append("```")
        else:
            lines.extend(source.splitlines())
        outputs = []
        for output in cell.get("outputs") or []:
            if not isinstance(output, dict):
                continue
            kind_out = output.get("output_type")
            if kind_out == "stream":
                outputs.append(text(output.get("text")))
            elif kind_out == "error":
                outputs.append(f"{output.get('ename')}: {output.get('evalue')}")
            elif kind_out in ("execute_result", "display_data"):
                data = output.get("data") or {}
                if "text/plain" in data:
                    outputs.append(text(data["text/plain"]))
                images = [key for key in data if key.startswith("image/")]
                if images:
                    outputs.append(f"(image output: {', '.join(images)})")
        if outputs:
            joined = "\n".join(part.rstrip("\n") for part in outputs)
            if len(joined) > NOTEBOOK_OUTPUT_CHARS:
                joined = joined[:NOTEBOOK_OUTPUT_CHARS] + "\n... (output cut)"
            lines.append("Output:")
            lines.extend(joined.splitlines())
        lines.append("")
    return [line + "\n" for line in lines]


def _page_range(raw, count: int) -> "tuple[int, int] | str":
    text = str(raw or "").strip()
    if not text:
        return 1, min(count, PDF_MAX_PAGES)
    match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", text)
    if not match:
        return "Error: pages must look like '3' or '1-5'."
    first = int(match[1])
    last = int(match[2] or match[1])
    if first < 1 or last < first:
        return "Error: pages must look like '3' or '1-5'."
    if first > count:
        return f"Error: the PDF has {count} pages."
    last = min(last, count)
    if last - first + 1 > PDF_MAX_PAGES:
        return f"Error: at most {PDF_MAX_PAGES} pages per call."
    return first, last


# PyMuPDF is not thread safe (core/chat_pdf.py): the text comes from a child process.
_PDF_SCRIPT = """
import json, sys
import fitz
path, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
with fitz.open(path) as doc:
    if first == 0:
        print(json.dumps({"count": doc.page_count}))
    else:
        pages = [doc[i].get_text() for i in range(first - 1, min(last, doc.page_count))]
        print(json.dumps({"count": doc.page_count, "pages": pages}))
"""


def _pdf_call(target: str, first: int, last: int):
    import json
    import subprocess
    import sys

    from utils.child_stdio import utf8_child_env

    try:
        done = subprocess.run(
            [sys.executable, "-I", "-c", _PDF_SCRIPT, target, str(first), str(last)],
            env = utf8_child_env(),
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = PDF_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"Error: could not read the PDF ({exc.__class__.__name__})."
    if done.returncode != 0:
        tail = (done.stderr or "").strip().splitlines()[-1:] or ["unknown error"]
        return f"Error: could not read the PDF ({tail[0][:200]})."
    try:
        return json.loads(done.stdout)
    except ValueError:
        return "Error: could not read the PDF."


def _read_pdf(target: str, arguments: dict) -> str:
    info = _pdf_call(target, 0, 0)
    if isinstance(info, str):
        return info
    count = int(info.get("count") or 0)
    if count == 0:
        return f"{arguments.get('path')} has no pages."
    span = _page_range(arguments.get("pages"), count)
    if isinstance(span, str):
        return span
    first, last = span
    data = _pdf_call(target, first, last)
    if isinstance(data, str):
        return data
    parts = []
    chars = 0
    shown_to = first - 1
    for number, page in enumerate(data.get("pages") or [], start = first):
        block = (
            f"--- Page {number} ---\n{page.strip() or '(no text on this page: it may be a scan)'}"
        )
        if parts and chars + len(block) > READ_MAX_CHARS:
            break
        parts.append(block[:READ_MAX_CHARS])
        chars += len(block)
        shown_to = number
    more = (
        f"; continue with pages='{shown_to + 1}-{min(count, shown_to + PDF_MAX_PAGES)}'"
        if shown_to < count
        else ""
    )
    return "\n\n".join(parts) + (
        f"\n\n(pages {first}-{shown_to} of {count}{more})\n(view_image with 'page' shows how a page looks)"
    )


# --- ask_user -------------------------------------------------------------------------------

AWAITING_ANSWER_TAG = "[awaiting_user_answer]"
ASK_MAX_OPTIONS = 4


def ask_user(arguments: dict) -> str:
    arguments = arguments or {}
    question = str(arguments.get("question") or "").strip()
    if not question:
        return "Error: give the question in 'question'."
    options = arguments.get("options")
    if isinstance(options, str):
        import json
        try:
            options = json.loads(options)
        except ValueError:
            options = None
    labels = []
    for option in options if isinstance(options, list) else []:
        label = option.get("label") if isinstance(option, dict) else option
        label = str(label or "").strip()
        if label and label not in labels:
            labels.append(label[:200])
    if not 2 <= len(labels) <= ASK_MAX_OPTIONS:
        return (
            f"Error: give 2 to {ASK_MAX_OPTIONS} options (the user can always type another "
            "answer); for an open question just ask it in your reply."
        )
    return (
        f"{AWAITING_ANSWER_TAG} The user now sees this question with its options in a card and "
        "answers in their next message. End your turn now with no further text: do not answer "
        "the question yourself, do not repeat it, and do not continue the work until the "
        "answer arrives."
    )


# --- grep / glob ----------------------------------------------------------------------------


def _walk(root: str, include_skipped: bool):
    """Files under root, skipping heavy folders; stops after SCAN_MAX_FILES."""
    seen = 0
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(
            d for d in dirs if include_skipped or (d not in SKIPPED_DIRS and not d.startswith("."))
        )
        for name in sorted(files):
            seen += 1
            if seen > SCAN_MAX_FILES:
                return
            yield os.path.join(folder, name)


def _matches_glob(relative: str, pattern: str) -> bool:
    if not pattern:
        return True
    relative = relative.replace(os.sep, "/")
    patterns = [p.strip() for p in pattern.split(",") if p.strip()]
    for item in patterns:
        if "/" in item or "**" in item:
            if fnmatch.fnmatch(relative, item) or fnmatch.fnmatch(
                relative, item.replace("**/", "")
            ):
                return True
        elif fnmatch.fnmatch(os.path.basename(relative), item):
            return True
    return False


def grep(
    arguments: dict,
    session_id: Optional[str],
    disable_sandbox: bool = False,
) -> str:
    arguments = arguments or {}
    pattern = str(arguments.get("pattern") or "")
    if not pattern:
        return "Error: 'pattern' is required."
    flags = re.IGNORECASE if arguments.get("ignore_case") is True else 0
    try:
        regex = re.compile(pattern, flags)
    except re.error as exc:
        return f"Error: invalid regular expression ({exc}). Escape special characters such as ( [ . with a backslash."
    root, error = _resolve(arguments.get("path") or ".", session_id, disable_sandbox)
    if error:
        return error
    if not os.path.exists(root):
        return _not_here(arguments.get("path"), "Leave 'path' out to search the whole folder.")
    include = str(arguments.get("glob") or "")
    broad = _too_broad(root, include, session_id)
    if broad:
        return broad
    context = _int(arguments.get("context"), 0, 0, 5)
    files_only = arguments.get("files_only") is True
    candidates = (
        [root]
        if os.path.isfile(root)
        else _walk(root, include_skipped = any(d in pattern + include for d in SKIPPED_DIRS))
    )
    base = root if os.path.isdir(root) else os.path.dirname(root)
    hits: list[str] = []
    matched_files: list[str] = []
    count = 0
    for path in candidates:
        relative = os.path.relpath(path, base)
        if include and not _matches_glob(relative, include):
            continue
        try:
            if os.path.getsize(path) > GREP_MAX_FILE_BYTES:
                continue
            with open(path, "rb") as handle:
                data = handle.read()
        except OSError:
            continue
        if b"\x00" in data[:8192]:
            continue
        lines = data.decode("utf-8", errors = "replace").splitlines()
        found = [i for i, line in enumerate(lines) if regex.search(line)]
        if not found:
            continue
        shown_path = _shown(path, session_id)
        matched_files.append(shown_path)
        if files_only:
            continue
        shown = set()
        for index in found:
            for j in range(max(0, index - context), min(len(lines), index + context + 1)):
                if j in shown:
                    continue
                shown.add(j)
                marker = ":" if j == index else "-"
                text = lines[j] if len(lines[j]) <= 300 else lines[j][:300] + " ..."
                hits.append(f"{shown_path}{marker}{j + 1}{marker}{text}")
            count += 1
            if count >= GREP_MAX_MATCHES:
                break
        if count >= GREP_MAX_MATCHES:
            break
    if not matched_files:
        return (
            f"No matches for /{pattern}/"
            + (f" in files matching {include}" if include else "")
            + "."
        )
    if files_only:
        return f"{len(matched_files)} file(s) match:\n" + "\n".join(matched_files)
    more = (
        f"\n(stopped at {GREP_MAX_MATCHES} matches; narrow the pattern or the glob)"
        if count >= GREP_MAX_MATCHES
        else ""
    )
    return f"{count} match(es) in {len(matched_files)} file(s):\n" + "\n".join(hits) + more


def glob(
    arguments: dict,
    session_id: Optional[str],
    disable_sandbox: bool = False,
) -> str:
    arguments = arguments or {}
    pattern = str(arguments.get("pattern") or "**/*").strip()
    root, error = _resolve(arguments.get("path") or ".", session_id, disable_sandbox)
    if error:
        return error
    if not os.path.isdir(root):
        return f"Error: {arguments.get('path')} is not a folder."
    broad = _too_broad(root, pattern, session_id)
    if broad:
        return broad
    found = []
    for path in _walk(root, include_skipped = any(d in pattern for d in SKIPPED_DIRS)):
        relative = os.path.relpath(path, root).replace(os.sep, "/")
        if _matches_glob(relative, pattern):
            try:
                found.append(
                    (os.path.getmtime(path), _shown(path, session_id), os.path.getsize(path))
                )
            except OSError:
                continue
    if not found:
        return f"No files match {pattern}."
    found.sort(key = lambda item: -item[0])
    shown = found[:GLOB_MAX_RESULTS]
    lines = [f"{relative} ({_size(size)})" for _, relative, size in shown]
    more = (
        f"\n... and {len(found) - len(shown)} more; narrow the pattern."
        if len(found) > len(shown)
        else ""
    )
    return f"{len(found)} file(s), newest first:\n" + "\n".join(lines) + more


_SYSTEM_TREES = ("/dev", "/proc", "/sys", "/run", "/etc", "/usr", "/var", "/boot", "/snap")
_BROAD_PATTERNS = frozenset({"", "*", "**", "**/*", "*/*", "**/*.*"})


def _too_broad(
    root: str,
    pattern: str,
    session_id = None,
) -> str:
    """Ganjalf: a search of the whole disk, a system tree or the whole home folder (one session
    listed ~20,000 files of /, the user's shell history among them) tells the agent nothing
    about its task. Returns the error to give, or ""."""
    try:
        real = os.path.realpath(root)
        home = os.path.realpath(os.path.expanduser("~"))
    except OSError:
        return ""
    try:
        from .tools import _get_workdir
        workdir = os.path.realpath(_get_workdir(session_id))
        if real == workdir or real.startswith(workdir.rstrip("/") + "/"):
            return ""  # the project itself, wherever it lives
    except Exception:  # noqa: BLE001 -- no workdir known: judge the path alone
        pass
    drive_root = os.path.dirname(real) == real
    system = any(real == tree or real.startswith(tree + "/") for tree in _SYSTEM_TREES)
    whole_home = real == home and pattern.strip() in _BROAD_PATTERNS
    if not (drive_root or system or whole_home):
        return ""
    return (
        f"Error: not searching {real}: that is the whole disk, a system folder or your whole home "
        "folder, and says nothing about the task. Work in the project (path '.'), or name the "
        "exact folder. To see what is installed, run `node -v` / `which python3` with terminal "
        "(not offered in plan mode: then plan without it)."
    )


def _size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / 1024 / 1024:.1f} MB"


# --- schemas -------------------------------------------------------------------------------

TODO_WRITE_TOOL = {
    "type": "function",
    "function": {
        "name": "todo_write",
        "description": (
            "Write or update your task list for this job; the user sees it as a checklist. Use it "
            "for any task with 3 or more steps: write the plan first (small steps that each end in "
            "something you can run or check), keep exactly one item in_progress, and mark each "
            "item completed as soon as it is done. Call it only when a status changes, never "
            "twice in a row: between two calls there must be real work (a file written, a "
            "command run). Send the whole list every time. Use blocked for a step that cannot go "
            "on without the user, cancelled for one no longer needed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {
                                "type": "string",
                                "description": "The step, imperative (e.g. 'Add the camera').",
                            },
                            "status": {"type": "string", "enum": list(TODO_STATUSES)},
                            "activeForm": {
                                "type": "string",
                                "description": "Present tense shown while in progress (e.g. 'Adding the camera').",
                            },
                        },
                        "required": ["content", "status"],
                    },
                }
            },
            "required": ["todos"],
        },
    },
}

READ_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": (
            "Read a text file with numbered lines. Without offset/limit it returns the first "
            f"{READ_DEFAULT_LINES} lines; for a big file read the part you need (find it with grep "
            "first). Also reads Jupyter notebooks (cells with their outputs) and PDFs (text, by "
            "pages). Use this instead of cat/sed/head in the terminal."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path, relative to the working directory.",
                },
                "offset": {"type": "integer", "description": "First line to read (1-based)."},
                "limit": {
                    "type": "integer",
                    "description": f"How many lines (max {READ_MAX_LINES}).",
                },
                "pages": {
                    "type": "string",
                    "description": f"PDF only: pages to read, e.g. '3' or '1-5' (max {PDF_MAX_PAGES}).",
                },
            },
            "required": ["path"],
        },
    },
}

GREP_TOOL = {
    "type": "function",
    "function": {
        "name": "grep",
        "description": (
            "Search file contents with a regular expression and get file:line:text matches. "
            "Skips node_modules, .git, dist and build unless named. Use it to find where something "
            "is defined or used before reading or editing."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regular expression (Python syntax)."},
                "path": {
                    "type": "string",
                    "description": "Folder or file to search (default: the working directory).",
                },
                "glob": {
                    "type": "string",
                    "description": "Only files matching this, e.g. '*.ts' or 'src/**/*.tsx'; comma-separate several.",
                },
                "ignore_case": {"type": "boolean"},
                "context": {
                    "type": "integer",
                    "description": "Lines of context around each match (0-5).",
                },
                "files_only": {"type": "boolean", "description": "Only list the files that match."},
            },
            "required": ["pattern"],
        },
    },
}

GLOB_TOOL = {
    "type": "function",
    "function": {
        "name": "glob",
        "description": (
            "List files matching a pattern (e.g. 'src/**/*.ts', '*.html'), newest first, with sizes. "
            "Use it to see a project's layout instead of ls/find."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob pattern; default '**/*'."},
                "path": {
                    "type": "string",
                    "description": "Folder to search (default: the working directory).",
                },
            },
        },
    },
}


ASK_USER_TOOL = {
    "type": "function",
    "function": {
        "name": "ask_user",
        "description": (
            "Ask the user one multiple-choice question when a decision is genuinely theirs and "
            "a wrong guess would cost real work (which of two designs, which file to change, "
            "whether to delete something). The user picks an option or types their own answer; "
            "your turn ends here and the answer is their next message. Do not use it for "
            "things you can find out with the tools, or to ask permission to continue."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "The question, ending with '?'."},
                "options": {
                    "type": "array",
                    "description": f"2 to {ASK_MAX_OPTIONS} distinct answers; put the one you recommend first.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string", "description": "The answer, 1-5 words."},
                            "description": {
                                "type": "string",
                                "description": "What choosing it leads to (optional).",
                            },
                        },
                        "required": ["label"],
                    },
                },
                "multi_select": {
                    "type": "boolean",
                    "description": "True when several answers can be picked together.",
                },
            },
            "required": ["question", "options"],
        },
    },
}

EXIT_PLAN_MODE_TOOL = {
    "type": "function",
    "function": {
        "name": "exit_plan_mode",
        "description": (
            "You are in PLAN MODE: the user wants to approve a plan before anything is changed. "
            "Explore with the read-only tools (read_file, grep, glob, web search) until you know "
            "what to do, then call this once with the plan: the goal, the files you will create "
            "or change, the steps in order with how each will be checked, and the risks or "
            "questions. Do not try to edit files or run commands in plan mode. After this call, "
            "end your turn and wait for the user's approval."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "plan": {"type": "string", "description": "The plan in Markdown."},
            },
            "required": ["plan"],
        },
    },
}

# What plan mode keeps: reading, searching, the web, pages, images, the task list, skills.
PLAN_MODE_TOOL_NAMES = frozenset(
    {
        "read_file",
        "grep",
        "glob",
        "web_search",
        # The user's documents and past chats: planning without them left a model saying it had none.
        "search_knowledge_base",
        "search_conversation",
        "view_document_page",
        "view_image",
        "check_page",
        "todo_write",
        "read_skill",
        "ask_user",
    }
)
PLAN_APPROVAL_TAG = "[awaiting_plan_approval]"

# Said in the system prompt, not only in the tool list: a model that sees no terminal or
# edit_file otherwise concludes it cannot write files and pastes the whole program as text.
PLAN_MODE_TIP = (
    "PLAN MODE IS ON (the user switched it on). This turn is for exploring and planning, not "
    "building: you have only read-only tools on purpose, and terminal, edit_file and the other "
    "editing tools come back as soon as the user approves the plan. Look at the project with "
    "glob, grep and read_file (an empty or new folder is fine: then plan from the request), "
    "then call exit_plan_mode with a concrete plan: the files you will create or change, the "
    "steps in order, and how you will check the result. Do not write the code or the contents "
    "of files in your reply and do not ask the user to copy code: after approval you create "
    "and run everything yourself. A plan names files and steps, it does not design the code: "
    "as soon as you know them, call exit_plan_mode instead of thinking further."
)


def plan_mode_on(tools) -> bool:
    return any(
        isinstance(tool, dict) and (tool.get("function") or {}).get("name") == "exit_plan_mode"
        for tool in tools or ()
    )


def apply_plan_mode(tools: list[dict]) -> list[dict]:
    """Read-only tools plus exit_plan_mode; read/grep/glob are added when terminal was offered."""
    names = {tool["function"]["name"] for tool in tools}
    from .page_check import CHECK_PAGE, read_only

    kept = [
        read_only(tool) if tool["function"]["name"] == CHECK_PAGE else tool
        for tool in tools
        if tool["function"]["name"] in PLAN_MODE_TOOL_NAMES
    ]
    if "terminal" in names or "edit_file" in names:
        have = {tool["function"]["name"] for tool in kept}
        kept += [
            tool
            for tool in (READ_FILE_TOOL, GREP_TOOL, GLOB_TOOL, TODO_WRITE_TOOL, ASK_USER_TOOL)
            if tool["function"]["name"] not in have
        ]
    return kept + [EXIT_PLAN_MODE_TOOL]


def _field(message, name: str):
    return message.get(name) if isinstance(message, dict) else getattr(message, name, None)


def plan_presented_last_turn(messages) -> bool:
    """Ganjalf: the turn before the user's latest message presented a plan. That message is the
    go-ahead, whatever it says ("vai avanti", "ok", a change to make): plan mode ends there
    even if the client still asks for it, so the user never has to switch it off by hand."""
    messages = list(messages or [])
    last_user = next(
        (i for i in range(len(messages) - 1, -1, -1) if _field(messages[i], "role") == "user"),
        None,
    )
    if last_user is None:
        return False
    for message in reversed(messages[:last_user]):
        role = _field(message, "role")
        if role == "user":
            return False
        for call in _field(message, "tool_calls") or ():
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict) and function.get("name") == "exit_plan_mode":
                return True
        content = _field(message, "content")
        if role == "tool" and isinstance(content, str) and content.startswith(PLAN_APPROVAL_TAG):
            return True
    return False


def exit_plan_mode(arguments: dict) -> str:
    plan = str((arguments or {}).get("plan") or "").strip()
    if not plan:
        return "Error: give the plan in 'plan'."
    return (
        f"{PLAN_APPROVAL_TAG} The user now sees this plan in a card. Plan mode ends here: the "
        "user's next message is the go-ahead, and you will then have all your tools back. End "
        "your turn with one short sentence: an open question if you have one, otherwise ask "
        "whether to proceed. Do not say the plan is approved, do not repeat or summarise it (it "
        "is already on screen) and do not start the work in this turn."
    )


def code_agent_tools() -> list[dict]:
    """The tools offered beside terminal (GANJALF_AGENT_TOOLS=0 leaves them out)."""
    if (os.environ.get("GANJALF_AGENT_TOOLS") or "").strip().lower() in ("0", "off", "no", "false"):
        return []
    from .background_jobs import TERMINAL_KILL_TOOL, TERMINAL_OUTPUT_TOOL

    return [
        TODO_WRITE_TOOL,
        READ_FILE_TOOL,
        GREP_TOOL,
        GLOB_TOOL,
        TERMINAL_OUTPUT_TOOL,
        TERMINAL_KILL_TOOL,
        ASK_USER_TOOL,
    ]


CODE_AGENT_TOOL_NAMES = frozenset(
    {"todo_write", "read_file", "grep", "glob", "terminal_output", "terminal_kill", "ask_user"}
)
