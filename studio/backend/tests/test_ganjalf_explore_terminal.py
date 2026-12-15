"""Ganjalf (QA O-011): explore counts with a terminal that only reads, and stays read-only."""

import pytest

from core.plugins import agent_toolset, agents, supervisor


@pytest.mark.parametrize(
    "command",
    [
        "grep -rn foo . | wc -l",
        "find . -name '*.py' | wc -l",
        "cd src && ls -la",
        "cat a.py 2>/dev/null | grep x",
        "rg -c def -- src",
        "sort a.txt | uniq -c",
        "du -sh .",
        "grep -c 'a|b' x",
    ],
)
def test_commands_that_read_run(command):
    assert agent_toolset.reads_only(command)


@pytest.mark.parametrize(
    "command",
    [
        "echo hi > a.txt",
        "ls 1>a",
        "find . -delete",
        "find . -exec rm {} \;",
        "rm a",
        "sed -i s/a/b/ x",
        "python3 x.py",
        "sort -o out a",
        "sort --compress-program=sh a",
        "git status",  # a project's .git/config can make git run commands
        "cat a | tee b",
        "ls; touch x",
        "ls & rm x",
        "FOO=1 ls",
        "awk '{print}' a",
        "cat <(ls)",
        "ls `rm x`",
        "wc -l $(ls)",
        "rg --pre ./x foo",
        "uniq a b",
        "tree -o out",
        "cat << EOF",
    ],
)
def test_anything_that_writes_or_runs_a_program_does_not(command):
    assert not agent_toolset.reads_only(command)


def test_explore_has_the_terminal_and_is_still_read_only():
    explore = next(a for a in agents.BUILT_IN_AGENTS if a["id"] == "explore")
    offered = [
        {"type": "function", "function": {"name": n}}
        for n in ("terminal", "python", "edit_file", "read_file", "grep", "glob")
    ]
    names = [t["function"]["name"] for t in agents._agent_tools(explore, offered)]
    assert names == ["read_file", "grep", "glob", "terminal"]
    assert supervisor.is_read_only(explore)
    # A run_agent with explore alone still runs without asking, so its terminal must refuse writes.
    assert (
        agent_toolset.refuse_for_reader(explore, "terminal", {"command": "find . | wc -l"}) is None
    )
    assert "only read" in agent_toolset.refuse_for_reader(
        explore, "terminal", {"command": "rm -rf x"}
    )
    assert agent_toolset.refuse_for_reader(explore, "python", {"code": "1"})
    general = next(a for a in agents.BUILT_IN_AGENTS if a["id"] == "general-purpose")
    assert agent_toolset.refuse_for_reader(general, "terminal", {"command": "rm x"}) is None
