# SPDX-License-Identifier: AGPL-3.0-only
"""The schema of view_document_page, apart from core/rag/page_view.py so that the tool registry does not import the
knowledge base."""

VIEW_DOCUMENT_PAGE = "view_document_page"

VIEW_DOCUMENT_PAGE_TOOL = {
    "type": "function",
    "function": {
        "name": VIEW_DOCUMENT_PAGE,
        "description": (
            "Open one page of the user's documents as it is printed. Use it at once when the user names a file "
            "and a page, and before relying on a formula, a table, a chart or a circuit found with "
            "search_knowledge_base: their text is often read badly."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "document": {
                    "type": "string",
                    "description": "The document's name, as the user or the search gave it.",
                },
                "page": {"type": "integer", "description": "The page number, from 1."},
            },
            "required": ["document", "page"],
        },
    },
}
