# SPDX-License-Identifier: AGPL-3.0-only
"""Asked to open an address, Qwen searched for it three times and said that the site does not exist."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from core.inference import tools

FOUND = "Title: Drills\nURL: https://shop.example.org/drills\nSnippet: From 40 euros"


def _search(
    query,
    found = FOUND,
    **more,
):
    with patch.object(tools, "_web_search", return_value = found) as search:
        return tools.execute_tool("web_search", {"query": query, **more}), search


@pytest.mark.parametrize(
    "query, url",
    [
        ("www.negozio-inesistente.it", "https://www.negozio-inesistente.it"),
        ('"negozio-inesistente.it"', "https://negozio-inesistente.it"),
        ("www.negozio-inesistente.it trapano prezzo", "https://www.negozio-inesistente.it"),
        ("http://negozio-inesistente.it/trapani", "http://negozio-inesistente.it/trapani"),
    ],
)
def test_a_search_for_an_address_says_that_it_was_not_opened(query, url):
    for found in (FOUND, tools.EMPTY_SEARCH_RESULTS[0]):
        said, search = _search(query, found)
        assert said.startswith(found) and "not opened" in said and f'{{"url": "{url}"}}' in said
        # Opening asks for permission: the search does not do it in its place.
        assert search.call_count == 1 and search.call_args.kwargs["url"] is None


@pytest.mark.parametrize(
    "query",
    [
        "node.js",
        "readme.md",
        "drill price 12.5",
        "mail anna@example.com",
        "asp.net core",
        "trapano a batteria",
    ],
)
def test_words_that_are_no_address_are_searched_as_ever(query):
    assert _search(query)[0] == FOUND


def test_a_site_that_was_found_is_there_and_an_opened_one_was_opened():
    assert _search("www.example.org drills")[0] == FOUND
    assert _search("example.org")[0] == FOUND
    assert "not opened" in _search("ample.org")[0], "another site with the same ending"
    assert _search("www.example.com", url = "https://www.example.com")[0] == FOUND
