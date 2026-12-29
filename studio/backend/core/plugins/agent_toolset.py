# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the tools a sub-agent has beyond its own. Every tool in a prompt costs a small model
attention, so an agent gets only what its task is about:

* ``check_page`` where the project has a page and Chromium is installed.
* A tool of a connected MCP server only when the plan or the call gives it to the agent by name. That
  it is there is checked before anything starts. The agent may only read with it: a call that would
  ask the user in a chat is refused, for nobody is there to answer.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Iterable, Optional

from core.inference.page_check import CHECK_PAGE, CHECK_PAGE_TOOL, read_only

logger = logging.getLogger(__name__)

MCP_PREFIX = "mcp__"
MAX_ASSIGNED = 12
MAX_LISTED = 40
_PAGES = (".html", ".htm", ".jsx", ".tsx", ".vue", ".svelte", ".astro")


def mcp_tools(session_id: Optional[str]) -> dict[str, dict]:
    """The tools of the MCP servers this chat may use, by name; a server that does not answer has none."""
    from core.inference import tools

    async def listed() -> list[dict]:
        await tools.set_mcp_project_scope(session_id)
        await tools.get_enabled_mcp_tools()  # asks those whose tools are not known yet

        def specs() -> list[dict]:
            found = []
            for server in tools._enabled_mcp_servers(tools.mcp_servers_db.list_servers()):
                if tools._runs_local_mcp(server) and not tools.stdio_mcp_enabled():
                    continue
                known = [
                    tools.public_tool(server, tool)
                    for tool in tools.get_cached_tools(server["id"]) or []
                ]
                found += tools._mcp_specs_for_server(server, known)
            return found

        return await asyncio.to_thread(specs)

    return {spec["function"]["name"]: spec for spec in asyncio.run(listed())}


def available(session_id: Optional[str]) -> dict[str, dict]:
    """mcp_tools, or none with a line in the log: a plan without them still runs."""
    try:
        return mcp_tools(session_id)
    except Exception:  # noqa: BLE001
        logger.warning("the MCP tools could not be listed", exc_info = True)
        return {}


def wanted(names: Any) -> list[str]:
    """The MCP tools or servers in a task's ``tools``; an agent's own tools need no mention."""
    from .supervisor import _strings
    return [name for name in dict.fromkeys(_strings(names)) if name.startswith(MCP_PREFIX)]


def assigned(names: Iterable[str], offered: dict[str, dict]) -> "list[dict] | str":
    """The specs of ``names``: a tool, or all of ``mcp__server``. A str says what is not there."""
    found: list[dict] = []
    for name in names:
        one = offered.get(name)
        of_server = [
            spec for key, spec in offered.items() if key.startswith(f"{name.rstrip('_')}__")
        ]
        if one is None and not of_server:
            there = ", ".join(list(offered)[:MAX_LISTED]) or "none"
            return (
                f"Error: the tool {name!r} is not available: its server is off, not connected or does "
                f"not answer, or the name is wrong. Tools of connected servers: {there}."
            )
        found += [spec for spec in ([one] if one else of_server) if spec not in found]
    if len(found) > MAX_ASSIGNED:
        return (
            f"Error: {len(found)} tools for one agent are too many (at most {MAX_ASSIGNED}); name the "
            "single tools it needs."
        )
    return found


def listing(offered: dict[str, dict]) -> str:
    """For the planner: what it may give to a task."""
    if not offered:
        return ""
    lines = [
        f"- {name}: {' '.join(str(spec['function'].get('description') or '').split())[:140]}"
        for name, spec in list(offered.items())[:MAX_LISTED]
    ]
    return (
        "Tools of connected services; put those a task needs in its tools, most need none. Agents can "
        "only read with them:\n" + "\n".join(lines)
    )


def has_pages(workdir: str) -> bool:
    from core.inference.agent_tools import _walk
    return any(path.lower().endswith(_PAGES) for path in _walk(workdir, include_skipped = False))


def page_tool(agent: dict, task: str, workdir: str) -> list[dict]:
    """check_page for those who build or judge: a page has to be used to know that it works."""
    from core.inference.page_check import check_page_available

    from .supervisor import is_read_only

    if is_read_only(agent) or (agent.get("tools") and agent["id"] != "reviewer"):
        return []
    text = task.lower()
    about = any(word in text for word in (".html", "web page", "browser", "frontend", "pagina web"))
    if not (about or has_pages(workdir)) or not check_page_available():
        return []
    return [read_only(CHECK_PAGE_TOOL) if agent["id"] == "reviewer" else CHECK_PAGE_TOOL]


def media_tools(agent: dict, task: str, workdir: str) -> list[dict]:
    """check_media for those who judge, edit_media too for those who build, where the task is about it."""
    from core.media import tools as media

    from .supervisor import is_read_only

    if is_read_only(agent) or not media.pertinent(task, workdir) or not media.available():
        return []
    if agent["id"] == "reviewer":
        return [media.CHECK_MEDIA_TOOL]
    return [] if agent.get("tools") else list(media.TOOLS)


def creative_tools(agent: dict, workdir: str) -> list[dict]:
    """In a Creative Studio project: a specialist's own creative tools; creative_app, creative_generate
    and creative_check for the other agents that build."""
    from core.creative.apps import service, suite
    from core.creative.cad import service as cad
    from core.creative.generation import service as generation
    from core.creative.pipeline import qc, specialists

    from .agents import _TOOL_MAP
    from .supervisor import is_read_only

    if not service.offered(workdir):
        return []
    every = {
        t["function"]["name"]: t
        for t in (
            service.TOOL,
            suite.TOOL,
            cad.TOOL,
            generation.TOOL,
            qc.TOOL,
            specialists.TOOL,
        )
    }
    if agent.get("creative"):
        wanted = [
            m for name in agent.get("tools") or [] for m in _TOOL_MAP.get(str(name).lower(), ())
        ]
        return [every[name] for name in dict.fromkeys(wanted) if name in every]
    if is_read_only(agent) or agent.get("tools"):
        return []
    return [service.TOOL, suite.TOOL, cad.TOOL, generation.TOOL, qc.TOOL]


def engineering_tools(agent: dict, task: str, workdir: str) -> list[dict]:
    """The calculations, the simulators and the 3D models of an ordinary chat, for an agent whose task is about
    them. Without, a step of a plan wrote its own arithmetic in Python, with no units and no check. The reviewer
    gets ``calculate`` alone, to redo a figure instead of believing it: the others write in the project."""
    from core.creative.apps import service as creative
    from core.creative.cad import service as cad
    from core.engineering import service as engineering

    from .supervisor import is_read_only

    reviewer = agent["id"] == "reviewer"
    if not reviewer and (is_read_only(agent) or agent.get("tools")):
        return []

    def asked(about) -> bool:
        return bool(about(task))

    tools = engineering.offered(asked, workdir)
    if reviewer:
        return [engineering.calculate.TOOL] if tools else []
    if tools:
        tools = [engineering.catalogue.TOOL, *tools]
    # A creative project has them all already (creative_tools).
    return tools if creative.offered(workdir) else [*tools, *cad.offered(asked, workdir)]


def refuse(name: str, arguments: dict, given: Iterable[str]) -> Optional[str]:
    """Why this call of an assigned tool does not run; None lets it."""
    if not name.startswith(MCP_PREFIX) or name not in given:
        return None
    from core.inference.tools import is_potentially_unsafe_tool_call

    if not is_potentially_unsafe_tool_call(name, arguments):
        return None
    return (
        f"Error: not run. {name} with these arguments can change something outside the project, which "
        "needs the user's approval, and an agent cannot ask for it. Do the rest, and say in your report "
        "exactly which call is left for the chat to make."
    )


PAGE_HINT = (
    f"This project has pages. Opening one proves nothing: use {CHECK_PAGE} with steps that do what a "
    "user would, and expect what should then be there."
)


def page_hint(tools: list[dict]) -> str:
    return PAGE_HINT if any(tool["function"]["name"] == CHECK_PAGE for tool in tools) else ""


# --- a terminal that only reads (QA O-011) ---------------------------------------------------------

# explore runs without asking because it cannot change anything. Its terminal keeps that true: only
# these programs, no redirection into a file, no command substitution, no option that writes or runs
# another program. git is left out: a project's own .git/config can make it run commands.
READING_PROGRAMS = frozenset(
    {
        "wc",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "ls",
        "cat",
        "head",
        "tail",
        "sort",
        "uniq",
        "cut",
        "tr",
        "nl",
        "du",
        "df",
        "stat",
        "file",
        "tree",
        "pwd",
        "echo",
        "printf",
        "basename",
        "dirname",
        "realpath",
        "readlink",
        "diff",
        "cmp",
        "md5sum",
        "sha256sum",
        "true",
        "test",
        "column",
        "comm",
        "fold",
        "rev",
        "tac",
        "seq",
        "expr",
        "which",
        "find",
    }
)
# Options (or their prefixes) that write a file or run a program.
_WRITING_OPTIONS = {
    "find": ("-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fls"),
    "sort": ("-o", "--output", "--compress-program"),
    "rg": ("--pre",),
    "grep": ("--open-files-in-pager",),
    "tree": ("-o",),
    "file": ("-C", "--compile"),
    "diff": ("--to-file",),
}


def reads_only(command: str) -> bool:
    """Whether a terminal command only reads: every part of it is one of READING_PROGRAMS."""
    import re
    import shlex

    text = str(command or "").replace("2>&1", " ").replace("2>/dev/null", " ")
    # Redirection into a file, command and process substitution, background jobs, here-docs.
    if re.search(r">|\$\(|`|<\(|<<|(?<!&)&(?!&)", text):
        return False
    try:
        lexer = shlex.shlex(text, posix = True, punctuation_chars = ";&|")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return False
    parts: list[list[str]] = [[]]
    for token in tokens:
        if token in {";", "&&", "||", "|"}:
            parts.append([])
        elif set(token) <= set(";&|"):
            return False
        else:
            parts[-1].append(token)
    for part in parts:
        if not part:
            continue
        # cd moves within the sandbox and changes nothing.
        if part[0] == "cd" and len(part) <= 2:
            continue
        program = part[0].rsplit("/", 1)[-1]
        if program not in READING_PROGRAMS or "=" in part[0]:
            return False
        args = part[1:]
        if any(
            arg.startswith(option) for arg in args for option in _WRITING_OPTIONS.get(program, ())
        ):
            return False
        # uniq IN OUT writes OUT.
        if program == "uniq" and len([arg for arg in args if not arg.startswith("-")]) > 1:
            return False
    return True


READ_ONLY_TERMINAL_REFUSAL = (
    "Error: not run. You only read: your terminal runs commands that read (wc, grep, rg, find, ls, cat, "
    "head, tail, sort, uniq, du and the like) joined with pipes, without writing to a file and without "
    "git. Write the command that way, or use read_file, grep and glob."
)


def refuse_for_reader(agent: dict, name: str, arguments: dict) -> Optional[str]:
    """Why a read-only agent may not run this call; None lets it."""
    if not agent.get("read_only"):
        return None
    if name == "terminal":
        return (
            None
            if reads_only(str((arguments or {}).get("command") or ""))
            else READ_ONLY_TERMINAL_REFUSAL
        )
    if name in ("python", "edit_file"):
        return f"Error: not run. You only read, and {name} can change files."
    return None
