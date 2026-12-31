# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: looking at a project asked for permission because of "2>/dev/null" and of a left-out folder."""

import pytest

from core.inference import shell_noise, tools

asks = tools._terminal_is_potentially_unsafe


@pytest.mark.parametrize(
    "command",
    [
        "find . -type f -not -path './.git/*' | head -50 && echo \"---\" && ls -la src/ 2>/dev/null || ls -la",
        "find . -type f ! -path './node_modules/*' ! -name '*.pyc'",
        'find . -type f -not -path "*/dist/*"',
        r"find . \( -name '*.ts' -o -name '*.tsx' \) -not -path './node_modules/*'",
        "ls -la src/ 2>/dev/null",
        "ls missing >/dev/null 2>&1 || echo no",
        "ls missing &>/dev/null; echo done",
        "echo careful >&2",
        r"find . -type f -exec sha256sum {} \;",
        r"find . -type f -exec sha256sum {} \; -exec stat -c '%s' {} \;",
        "find . -name '*.py' -exec wc -l {} +",
    ],
)
def test_only_looking_does_not_ask(command):
    assert not asks(command)


@pytest.mark.parametrize(
    "command",
    [
        # What is started, removed or written is still seen.
        "rm -r src 2>/dev/null",
        "ls 2>/dev/null; rm -r src",
        "ls 2>/dev/null > list.txt",
        "ls 2>errors.txt",
        "ls >/dev/nullx",
        "ls >/dev/null/../sda",
        "ls >/dev/sda 2>&1",
        "ls >&2file",
        "ls 2>/dev/null$X",
        r"find . -type f -exec rm {} \;",
        r"find . -exec sha256sum {} \; -exec rm {} \;",
        r"find . -exec sh -c 'cat x' \;",
        r"find . -exec env rm {} \;",
        r"find . -exec ./cat {} \;",
        "find . -exec uniq {} +",
        "find . -exec sort -o {} {} +",
        r"find . -exec sha256sum -c {} \;",
        "find . -not -path './.git/*' -delete",
        r"find . \( -name a -exec rm {} \; \)",
        r"find . \( -name a \) ; rm a",
        "find . -not -path './.git/*' -fprint out.txt",
        # Private or outside: the same as without find's help.
        r"find . -exec cat ../other/file \;",
        r"find . -exec cat {} /etc/shadow \;",
        r"find . -exec grep key ~/.ssh/id_rsa \;",
        r"find / -type f -exec cat {} \;",
        "find ~ -not -path './.git/*'",
        "find . -path './.ssh/*'",
        "cat .env 2>/dev/null",
        # Leaving something out means nothing to another program.
        "cat ! -name '*/id_rsa*' .ssh/id_rsa",
        "cat 'a; find ! -path '*/.ssh/*' '",
        'cat "a; find ! -path "*/.ssh/*" "',
        r"cat \'; find ! -path '*/.ssh/*' -delete '",
        # Forms not read here stay as strict as they were.
        "ls $(rm x) 2>/dev/null",
        "ls `rm x` 2>/dev/null",
        "cat <(rm x) 2>/dev/null",
    ],
)
def test_what_can_do_something_still_asks(command):
    assert asks(command)


@pytest.mark.parametrize(
    "command",
    [
        "echo '2>/dev/null' x",
        'echo "a 2>&1 b"',
        r"echo a\ 2\>/dev/null",
        "cat > a.txt <<'E 2>/dev/null'\nx\nE 2>/dev/null",
        "echo 'open 2>/dev/null",
        "ls # 2>/dev/null",
        "echo $'a\\'b' 2>/dev/null",
    ],
)
def test_quoted_or_uncertain_text_is_left_as_written(command):
    assert shell_noise.without_noise(command) == (command, ())


def test_cmd_does_not_know_dev_null(monkeypatch):
    monkeypatch.setattr(tools, "_terminal_profile", lambda low: "cmd_fallback")
    assert asks("ls src 2>/dev/null")


def test_a_long_command_is_read_quickly():
    import time

    start = time.monotonic()
    shell_noise.without_noise("find ." + " -not -path './a/*'" * 5000 + " 2>/dev/null" * 5000)
    shell_noise.without_noise("find ." + " -exec" * 5000)
    shell_noise.without_noise("'" * 20001)
    assert time.monotonic() - start < 5
