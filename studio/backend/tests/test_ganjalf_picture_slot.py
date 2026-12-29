# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A picture read while nobody works must not push the open chats out of the engine's memory of prompts.

Seen on 29 December 2026: "making room for prompt cache entry, removing oldest entry" at every
page, about 217 MB each; two of the entries dropped were chats, by their size of 1,140 and 1,996 MB."""

import json
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from core.rag import captioner, page_reading


@pytest.fixture
def engine(monkeypatch):
    """A llama-server with the two answers that matter here: a completion, and the erasing of a slot."""
    asked: list[tuple[str, dict]] = []
    way = {"finish": "stop", "verbose": True}

    class Answer(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(size) or b"{}")
            asked.append((self.path, body))
            self.send_response(200)
            self.end_headers()
            if self.path.startswith("/slots/"):
                slot = int(self.path.split("/")[2].split("?")[0])
                self.wfile.write(json.dumps({"id_slot": slot, "n_erased": 1500}).encode())
                return
            says = {"__verbose": {"id_slot": 1}} if body.get("verbose") and way["verbose"] else {}
            if not body.get("stream"):
                choice = {"message": {"content": "a drawing"}, "finish_reason": way["finish"]}
                self.wfile.write(json.dumps({"choices": [choice], **says}).encode())
                return
            for piece in (
                {"choices": [{"delta": {"content": "Copper lines"}}]},
                {"choices": [{"delta": {}, "finish_reason": way["finish"]}], **says},
                {"choices": [], "usage": {}},
            ):
                self.wfile.write(f"data: {json.dumps(piece)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    backend = types.SimpleNamespace(
        base_url = url,
        _auth_headers = None,
        _slot_save_dir = "/tmp/slots",
        decode_slot_from_chunk = LlamaCppBackend.decode_slot_from_chunk,
    )
    backend.release_idle_chat_slot = types.MethodType(
        LlamaCppBackend.release_idle_chat_slot, backend
    )
    monkeypatch.setattr("routes.inference.get_llama_cpp_backend", lambda: backend)
    yield types.SimpleNamespace(url = url, asked = asked, way = way, backend = backend)
    server.shutdown()


def _emptied(engine):
    return [path for path, _ in engine.asked if path.startswith("/slots/")]


def test_a_page_read_at_rest_leaves_its_slot_empty(engine):
    answer = page_reading._ask((engine.url, "local"), "AA==", lambda: False)
    assert answer.complete and answer.text == "Copper lines"
    assert _emptied(engine) == ["/slots/1?action=erase"]


def test_so_does_a_picture_described_while_a_document_is_added(engine):
    assert captioner._ocr_one(engine.url, "local", b"png", 10.0) == "a drawing"
    assert _emptied(engine) == ["/slots/1?action=erase"]


def test_a_slot_that_is_not_known_is_left_alone(engine):
    engine.way["verbose"] = False
    assert page_reading._ask((engine.url, "local"), "AA==", lambda: False).complete
    assert captioner._ocr_one(engine.url, "local", b"png", 10.0) == "a drawing"
    assert _emptied(engine) == []


def test_nor_is_a_slot_of_an_engine_started_again_meanwhile(engine):
    engine.backend.base_url = "http://127.0.0.1:9"
    assert page_reading._ask((engine.url, "local"), "AA==", lambda: False).complete
    assert _emptied(engine) == []


def test_a_page_given_up_for_a_chat_empties_nothing(engine, monkeypatch):
    """The chat may already be in that slot."""

    async def slow(*_):
        import asyncio
        await asyncio.sleep(30)

    monkeypatch.setattr(page_reading, "_transcribe", slow)
    assert page_reading._ask((engine.url, "local"), "AA==", lambda: True) is None
    assert engine.asked == []
