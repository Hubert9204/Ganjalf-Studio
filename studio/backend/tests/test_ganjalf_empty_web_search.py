# SPDX-License-Identifier: AGPL-3.0-only
"""Asked something about the user's own notes, Qwen called web_search with "none": five pages about nothing came
back, and stood under the answer as its sources."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from core.inference import tools


@pytest.mark.parametrize(
    "said", ["none", "None", " null ", '"none"', "N/A", "undefined", "'", "-", "..."]
)
def test_a_word_for_nothing_is_not_searched(said):
    with patch.object(tools, "_web_search") as search:
        assert tools.execute_tool("web_search", {"query": said}) == "No query provided."
        assert tools.execute_tool("web_search", {"query": said, "url": "null"}).startswith(
            "No query"
        )
        search.assert_not_called()


@pytest.mark.parametrize(
    "said", ["None in Python", "null hypothesis", "Nina Simone", "NaN != NaN", "-40 °C"]
)
def test_a_question_that_holds_such_a_word_is_searched(said):
    assert tools._resolve_web_search_args({"query": said}) == (said, "")
    # The next name a model gives to the same thing still counts.
    assert tools._resolve_web_search_args({"query": "none", "q": said}) == (said, "")
