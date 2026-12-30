# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a command of several lines read as bash reads it, before the checks split it in words.

The checks turn every new line into ";" and let shlex split the rest, and shlex takes "#" for a comment up to the end of
the line: with one line left, that is the end of the command. "# tidy up" on the first line hid every command under it.
So the comments go before the lines are joined, each to the end of its own line, and shlex is told there are none left.

The text of a file written with ``cat > name << 'EOF'`` is no command either, and it is read for what it is: a
program in Python by the check of Python, one in C by its strings and directives, notes and pages not at all. A script,
and any file of another kind, is still read as commands. So is every file when the same command does anything with it but
show it, compile it or give it to Python: "cat > a.txt << 'EOF'" and then "bash a.txt" is a script whatever its name.
``None`` where this reading and bash's could part ways: the whole command is then checked as written, comments included.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

_COMPILED = frozenset({"c", "cc", "cpp", "cxx", "h", "hh", "hpp", "ino", "css", "java", "v", "sv"})
_NOTES = frozenset({"md", "txt", "csv", "tsv", "rst", "srt", "vtt"})
_PAGES = frozenset({"html", "htm", "svg"})
# What can be in the same command as the text of a file without running it as a script. Not what starts a program given to
# it (find, xargs, env), nor what gives a file another name or lets it be run (mv, cp, ln, chmod).
_HARMLESS = frozenset(
    "cat echo printf ls wc head tail mkdir grep file stat test true cd pwd sort uniq cut diff du date sleep set "
    "python python3 pip pip3 gcc g++ cc c++ clang clang++ avr-gcc avr-g++ javac iverilog verilator pio platformio".split()
)
_BUILT = re.compile(r"\./(?:[\w-]+/)*([\w-]+(?:\.out)?)", re.ASCII)
_SEPARATED = re.compile(r"[\n;&|()`{}]+|\$(?=\()")
_FILE = r"(?:[A-Za-z0-9_-][\w.-]*/)*[A-Za-z0-9_-][\w.-]*\.(\w+)"
_WORD = r"(?:'\w+'|\"\w+\")"
_TO_FILE = re.compile(
    rf"[ \t]*cat[ \t]*(?:>{{1,2}}[ \t]*{_FILE}[ \t]*<<[ \t]*{_WORD}|"
    rf"<<[ \t]*{_WORD}[ \t]*>{{1,2}}[ \t]*{_FILE})[ \t]*",
    re.ASCII,
)
# Its program is judged with the heredocs that feed an interpreter.
_TO_PYTHON = re.compile(rf"[ \t]*python3?[ \t]*(?:-[ \t]*)?<<[ \t]*{_WORD}[ \t]*", re.ASCII)
_DELIMITER = re.compile(r"[ \t]*(?:'([^'\n]+)'|\"([^\"\n$`\\]+)\"|([\w.-]+))(?=[\s;&|()<>]|$)")
# A substitution inside quotes that holds nothing this reading has to follow.
_PLAIN_INSIDE = re.compile(r"\$\([^()\"'#`\\]*\)|`[^\"'#`\\]*`")
_WORD_ENDS = frozenset(" \t\n;&|()<>")


@dataclass
class Reading:
    commands: str  # without comments and without the text of files
    paths: str  # as written, less what a compiled program cannot reach a file with
    programs: list[str] = field(default_factory = list)  # Python written to files
    apart: str | None = None  # the command without any text of files, when one was read by its kind
    written: frozenset[str] = frozenset()  # the names of those files


def _only_harmless(reading: Reading) -> bool:
    """Every command that is left, a quoted one too, is one of those that run no file they are given."""
    for part in _SEPARATED.split(re.sub(r"\d*>&\d|&>", " > ", reading.apart or "")):
        words = re.sub(r"^[ \t]*timeout[ \t]+\d+[smh]?[ \t]", "", part).split()
        if words and words[0] not in _HARMLESS:
            # What was just compiled: a name of its own, none of those written here.
            built = _BUILT.fullmatch(words[0])
            if built is None or built[1] in reading.written:
                return False
        # Python takes a file of any name, and a library that starts others.
        if (
            words
            and words[0].startswith("python")
            and not (len(words) > 1 and words[1].endswith(".py"))
        ):
            if words[1:2] not in (["-"], ["-m"], ["-c"], ["-V"], ["--version"]):
                return False
    return True


def read(command: str) -> Reading | None:
    reading = _read(command, True)
    if reading is None or reading.apart is None or _only_harmless(reading):
        return reading
    return _read(command, False)


def _read(command: str, known: bool) -> Reading | None:
    """``known``: the text of a file is read by the kind of the file."""
    if "\r" in command:
        command = command.replace("\r\n", "\n")
        if "\r" in command:
            return None
    if "#" not in command and "<<" not in command:
        return Reading(command, command)
    out: list[str] = []
    paths: list[str] = []
    apart: list[str] = []
    programs: list[str] = []
    written: set[str] = set()
    pending: list[tuple[str, bool, bool]] = []
    at, size, line, start, ticks = 0, len(command), 0, True, 0

    def keep(end: int) -> None:
        nonlocal at
        out.append(command[at:end])
        apart.append(command[at:end])
        paths.append(command[at:end])
        at = end

    while at < size:
        c = command[at]
        if c == "\n":
            header = command[line:at]
            keep(at + 1)
            for name, dash, quoted in pending:
                first = at
                while True:
                    if at >= size:
                        return None
                    end = command.find("\n", at)
                    end = size if end < 0 else end
                    text = command[at:end]
                    if (text.lstrip("\t") if dash else text) == name:
                        break
                    at = end + 1
                body = command[first:at]
                own = header if quoted and len(pending) == 1 else ""
                if _TO_FILE.fullmatch(own):
                    written.add(
                        re.split(r"[\s/>]+", own[own.index(">") :].partition("<<")[0].strip())[-1]
                    )
                as_commands, as_paths = _body(own, body, programs)
                if not known and written:
                    as_commands, as_paths = _body("", body, programs)
                out.append(as_commands)
                paths.append(as_paths)
                keep(min(end + 1, size))
                apart[-1] = "\n"
            pending = []
            line, start = at, True
        elif c == "#" and start:
            end = command.find("\n", at)
            end = size if end < 0 else end
            if ticks % 2 and "`" in command[at:end]:
                return None
            paths.append(command[at:end])
            at = end
        elif c == "\\":
            start = start and command[at + 1 : at + 2] == "\n"
            keep(min(at + 2, size))
        elif c == "'":
            ansi = at > 0 and command[at - 1] == "$"
            end = at + 1
            while end < size and command[end] != "'":
                end += 2 if ansi and command[end] == "\\" else 1
            if end >= size:
                return None
            keep(end + 1)
            start = False
        elif c == '"':
            end = at + 1
            while end < size and command[end] != '"':
                if command[end] == "`" or command.startswith("$(", end):
                    inside = _PLAIN_INSIDE.match(command, end)
                    if inside is None:
                        return None
                    end = inside.end()
                else:
                    end += 2 if command[end] == "\\" else 1
            if end >= size:
                return None
            keep(end + 1)
            start = False
        elif command.startswith("<<<", at):
            keep(at + 3)
            start = True
        elif command.startswith("<<", at):
            dash = command.startswith("<<-", at)
            word = _DELIMITER.match(command, at + 2 + dash)
            if word is None:
                return None
            pending.append((word[1] or word[2] or word[3], dash, word[3] is None))
            keep(word.end())
            start = False
        else:
            ticks += c == "`"
            start = c in _WORD_ENDS or c == "`"
            keep(at + 1)
    if pending:
        return None
    return Reading(
        "".join(out),
        "".join(paths),
        programs,
        "".join(apart) if written else None,
        frozenset(written),
    )


def _body(header: str, body: str, programs: list[str]) -> tuple[str, str]:
    """The text of a heredoc as the commands and the paths in it are to be read."""
    blank = "\n" * body.count("\n")
    if _TO_PYTHON.fullmatch(header):
        return blank, body
    file = _TO_FILE.fullmatch(header)
    kind = (file[1] or file[2]).lower() if file else ""
    if kind in _NOTES:
        return blank, body
    if kind in _PAGES:
        # A comment of its style or script is not the glob of the root.
        return blank, re.sub(r"/\*.*?\*/", lambda one: "\n" * one[0].count("\n"), body, flags = re.S)
    if kind == "py":
        programs.append(body)
        return blank, body
    if kind in _COMPILED:
        kept = _strings(body, kind)
        if kept is not None:
            return kept, kept
    # Read as commands, with the comments of its own lines out: nothing in one line hides the next. What bash fills in
    # where the name of the end is not quoted is run, in a comment too.
    return re.sub(r"(?m)(?:^|(?<=[ \t;&|()]))#[^$`\n]*$", "", body), body


# A source that starts other programs is read whole.
_RUNS = re.compile(
    r"system|popen|exec|fork|spawn|clone|syscall|dlopen|dlsym|asm|ProcessBuilder|Runtime|ProcessHandle|reflect|"
    r"LoadLibrary|CreateProcess",
    re.IGNORECASE,
)
# A raw string, a text block, a trigraph, an escape read before the comments, a name made a string, a joined line.
_UNSURE = re.compile(r"R\"|\"\"\"|\?\?|\\u|\\[ \t]*\n|(?m:^[ \t]*#[ \t]*define\b.*#)")


_LETTER_KIND = re.compile(r"(?<!\w)(?:L|U|u8?)\Z")


def _strings(source: str, kind: str) -> str | None:
    """``source`` with only its strings and directives: "/* wait */" is not the glob of the root, nor "a /b" a file."""
    letters = kind not in ("v", "sv")  # 8'hFF: there an apostrophe opens nothing
    if _RUNS.search(source) or _UNSURE.search(source):
        return None
    out = [c if c == "\n" else " " for c in source]
    at, size, first = 0, len(source), True
    while at < size:
        two, c = source[at : at + 2], source[at]
        stop = source.find("\n", at)
        stop = size if stop < 0 else stop
        if c == "\n":
            first, at = True, at + 1
            continue
        if c in " \t":
            at += 1
            continue
        if two == "/*":
            close = source.find("*/", at + 2)
            if close < 0:
                return None
            at = close + 2
            continue
        if two == "//":
            at = stop
            continue
        if c == "#" and first:
            comment = re.search(r"[ \t]/[/*]", source[at:stop])
            stop = at + comment.start() if comment else stop
            # Without its mark, a comment to the shell.
            out[at + 1 : stop] = source[at + 1 : stop]
            at = stop
        elif c == '"' or (c == "'" and letters):
            if (
                c == "'"
                and re.search(r"\w\Z", source[:at])
                and not _LETTER_KIND.search(source[:at])
            ):
                return None  # 1'000
            close = at + 1
            while close < size and source[close] != c:
                if source[close] == "\n":
                    return None
                close += 2 if source[close] == "\\" else 1
            if close >= size:
                return None
            if c == '"':  # '"' alone would open a string for the check
                out[at : close + 1] = source[at : close + 1]
            at = close + 1
        else:
            at += 1
        first = False
    return "".join(out)
