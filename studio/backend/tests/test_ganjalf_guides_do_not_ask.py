# SPDX-License-Identifier: AGPL-3.0-only

"""Reading Ganjalf's own guide to a tool asked for a permission and stopped the work until somebody answered."""

import pytest
from core.inference.tools import _TOOLS_WITH_A_GUIDE, is_potentially_unsafe_tool_call


@pytest.mark.parametrize("name", sorted(_TOOLS_WITH_A_GUIDE))
def test_only_the_guide_goes_without_asking(name):
    assert is_potentially_unsafe_tool_call(name, {"action": "guide"}) is False
    for call in (
        {"action": "build", "name": "x", "code": "print(1)"},
        {"action": "reference", "query": "thread"},
        {"action": "Guide"},
        {"action": ["guide"]},
        {},
    ):
        assert is_potentially_unsafe_tool_call(name, call) is True


def test_the_names_are_those_of_real_tools_that_have_a_guide():
    from core.creative.cad import service as cad
    from core.games import service as games

    names = set()
    for module in (cad, games):
        for value in vars(module).values():
            if isinstance(value, dict) and isinstance(value.get("function"), dict):
                names.add(value["function"]["name"])
    assert _TOOLS_WITH_A_GUIDE <= names


def test_another_tool_does_not_get_through_by_saying_guide():
    assert is_potentially_unsafe_tool_call(
        "python", {"action": "guide", "code": "import os; os.remove('a')"}
    )
    assert is_potentially_unsafe_tool_call("edit_file", {"action": "guide"})
