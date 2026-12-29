# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: search results put in order by a second model (core/rag/rerank.py).

The engine is a stand-in, a small server that speaks as llama-server does and scores a passage by the number after
"worth": the process, its key, its death and its time are real, the judgement is not. How well the real model
orders real notes is measured on a computer that has it (docs/engineering-studio/COLLAUDO_PC.md)."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pytest

from core.inference import gpu_coordinator as gc
from core.rag import config, embeddings, rerank, retrieval, store, tool
from core.rag.chunking import Chunk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_stand_ins import Card, Models  # noqa: E402

SCOPE = "kb_a"
ENGINE = """#!{python}
import json, os, re, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv[1:]
if "--help" in args:
    print("--rerank --embedding --api-key-file"); raise SystemExit
said = os.environ["ENGINE_LOG"]
if os.path.exists(said + ".start"): time.sleep(float(open(said + ".start").read()))
open(said, "a").write(json.dumps({{"start": args, "cuda": os.environ.get("CUDA_VISIBLE_DEVICES")}}) + "\\n")
key = open(args[args.index("--api-key-file") + 1]).read().strip() if "--api-key-file" in args else None
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(data))); self.end_headers()
        self.wfile.write(data)
    def do_GET(self): self.send(200, {{"status": "ok"}})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if key and self.headers.get("Authorization") != "Bearer " + key: return self.send(401, {{}})
        how = open(said + ".how").read() if os.path.exists(said + ".how") else ""
        if how == "slow": time.sleep(0.4)
        if how == "broken": return self.send(500, {{"error": "no"}})
        texts = body["documents"]
        if how == "small" and max(map(len, texts)) > 1500: return self.send(500, {{"error": "input is too large to process"}})
        open(said, "a").write(json.dumps({{"read": len(texts), "query": body["query"], "first": texts[0]}}) + "\\n")
        worth = [float((re.findall(r"worth (-?[0-9.]+)", t) or [0])[0]) for t in texts]
        rows = [{{"index": n, "relevance_score": float("nan") if how == "nan" else w}} for n, w in enumerate(worth)]
        self.send(200, {{"results": sorted(rows, key=lambda r: -r["relevance_score"])}})
ThreadingHTTPServer((args[args.index("--host") + 1], int(args[args.index("--port") + 1])), H).serve_forever()
"""


@pytest.fixture
def card():
    card = Card()
    gc.reset_for_tests(gc.Coordinator(meter = card, residents = Models(card, chat = 7700)))
    yield card
    gc.reset_for_tests(None)


@pytest.fixture
def engine(tmp_path, monkeypatch, rag_home, card):
    """The model on disk, the engine, and what the engine was asked."""
    if sys.platform == "win32":
        pytest.skip("the stand-in engine is a script with a shebang")
    import json

    from core.inference.llama_cpp import LlamaCppBackend

    program = tmp_path / "llama-server"
    program.write_text(ENGINE.format(python = sys.executable))
    program.chmod(0o755)
    model = tmp_path / "order.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 2**20)
    log = tmp_path / "said"
    monkeypatch.setenv("ENGINE_LOG", str(log))
    monkeypatch.setattr(config, "RERANK_MODEL", str(model))
    monkeypatch.setattr(config, "RERANK_OFF", False)
    monkeypatch.setattr(LlamaCppBackend, "_find_llama_server_binary", lambda *_: str(program))
    monkeypatch.setattr(rerank, "_models_moving", lambda: False)
    monkeypatch.setattr(rerank, "_rest_until", 0.0)
    monkeypatch.setattr("utils.rerank_settings.rerank_enabled", lambda: True)

    class Engine:
        path = model

        def how(self, what: str) -> None:
            Path(str(log) + ".how").write_text(what)

        def starts_in(self, seconds: float) -> None:
            Path(str(log) + ".start").write_text(str(seconds))

        def said(self, what: str) -> list[dict]:
            rows = (
                [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            )
            return [row for row in rows if what in row]

    yield Engine()
    rerank.release()


def _library(
    conn,
    pages: list[tuple[str, int | None, str]],
    scope: str = SCOPE,
) -> None:
    """(document, page, text), found by meaning in this order."""
    index: dict[str, int] = {}
    for name, page, text in pages:
        if name not in index:
            index[name] = 0
            store.create_document(conn, scope = scope, filename = name, sha256 = name, document_id = name)
        chunk = Chunk(
            text = text,
            token_count = 10,
            page_number = page,
            source_page_index = 0,
            chunk_index = index[name],
            page_char_start = 0,
            page_char_end = len(text),
        )
        store.add_chunks(conn, scope, name, [chunk], [[1.0, 0.0]])
        index[name] += 1


@pytest.fixture
def found(monkeypatch):
    """The legs of the search find everything of the scope they are given, in the order it was written."""

    def dense(
        conn,
        scope,
        *_a,
        documents = None,
        **_k,
    ):
        rows = conn.execute(
            "SELECT c.id FROM chunks c JOIN documents d ON d.id=c.document_id WHERE d.scope=? "
            "ORDER BY c.rowid",
            (scope,),
        ).fetchall()
        keep = [r["id"] for r in rows if documents is None or r["id"].split(":")[0] in documents]
        return [
            retrieval.Hit(c, 1 - n / 1000, dense_score = 1 - n / 1000) for n, c in enumerate(keep)
        ]

    monkeypatch.setattr(retrieval, "retrieve_dense", dense)
    monkeypatch.setattr(retrieval, "retrieve_lexical", lambda *_a, **_k: [])


def _search(
    conn,
    k = 5,
    **options,
):
    report: dict = {}
    hits = retrieval.retrieve_hybrid(
        conn, SCOPE, "which one?", k = k, in_order = True, report = report, **options
    )
    return [h.chunk_id for h in hits], report, hits


def _notes(count: int, worth = lambda n: n) -> list[tuple[str, int | None, str]]:
    return [(f"d{n}", 1, f"note {n} worth {worth(n)}") for n in range(count)]


# ---- order -----------------------------------------------------------------------------------------------------------


def test_the_passage_that_answers_comes_first_from_far_down(engine, rag_conn, found):
    _library(rag_conn, _notes(30, lambda n: 9 if n == 27 else -n))

    ids, report, hits = _search(rag_conn)

    assert ids == ["d27:0", "d0:0", "d1:0", "d2:0", "d3:0"]
    assert hits[0].place_before == 28 and hits[0].rerank_score == 9
    assert (
        report["read"] == report["asked"] == 30
        and report["device"] == "cpu"
        and report["why"] is None
    )


def test_the_log_says_how_long_a_search_took_and_not_what_was_asked(
    engine, rag_conn, found, monkeypatch
):
    from core.rag import retrieval

    lines: list = []

    class Log:
        def info(self, event, **said):
            lines.append((event, said))

    monkeypatch.setattr(retrieval, "written_log", Log())
    _library(rag_conn, _notes(30, lambda n: 9 if n == 27 else -n))
    _search(rag_conn)
    [(event, said)] = lines
    assert event == "documents_search" and said["on"] == "cpu" and said["read"] == 30
    assert said["passages"] == 5 and min(said["found_ms"], said["ordered_ms"]) >= 0
    assert set(said) == {
        "found_ms",
        "ordered_ms",
        "on",
        "read",
        "passages",
        "why",
        "not_on_card",
    }


def test_the_order_there_was_is_kept_among_equals_and_by_those_not_read(
    engine, rag_conn, found, monkeypatch
):
    monkeypatch.setattr(config, "RERANK_CANDIDATES", 4)
    _library(rag_conn, _notes(9, lambda n: 1 if n == 3 else 0))

    ids, report, _ = _search(rag_conn, k = 8)

    assert ids == [f"d{n}:0" for n in (3, 0, 1, 2, 4, 5, 6, 7)]
    assert report["read"] == 4


def test_a_processor_reads_fewer(engine, rag_conn, found, card, monkeypatch):
    monkeypatch.setattr(config, "RERANK_CPU_CANDIDATES", 6)
    _library(rag_conn, _notes(20))
    ids, report, _ = _search(rag_conn, k = 8)
    assert report["read"] == 6 and report["device"] == "cpu"
    assert ids == [f"d{n}:0" for n in (5, 4, 3, 2, 1, 0, 6, 7)]
    card.used = 300
    assert _search(rag_conn)[1]["read"] == 20


def test_each_passage_is_read_beside_the_question_in_its_language(engine, rag_conn, found):
    italian = "Il filtro con la resistenza e il condensatore che si usa nella prova worth 1"
    english = "The filter with the resistor and the capacitor that is used in this test worth 2"
    _library(rag_conn, [("a", 1, italian), ("b", 1, english), ("c", 1, "R1 C2 worth 3")])
    asked, translated = (
        "Che cosa fa il filtro con la rete?",
        "What does the filter do with the net?",
    )

    hits = retrieval.retrieve_hybrid(
        rag_conn, SCOPE, asked, k = 3, in_order = True, translation = translated
    )

    assert [h.chunk_id for h in hits] == ["c:0", "b:0", "a:0"]
    read = {row["first"].split("\n")[0]: (row["query"], row["read"]) for row in engine.said("read")}
    assert read == {"a": (asked, 2), "b": (translated, 1)}


def test_the_model_reads_the_name_of_the_file_too(engine, rag_conn, found):
    _library(rag_conn, [("Filters.pdf", 1, "worth 1"), ("b", 1, "worth 0")])
    _search(rag_conn)
    assert engine.said("read")[0]["first"] == "Filters.pdf\nworth 1"


def test_one_page_does_not_take_every_place(engine, rag_conn, found):
    full = [("book", 7, f"part {n} worth {50 - n}") for n in range(6)]
    others = [(f"d{n}", 1, f"note {n} worth {9 - n}") for n in range(6)]
    _library(rag_conn, full + others)

    ids, _, _ = _search(rag_conn, k = 5)
    assert ids == ["book:0", "d0:0", "d1:0", "d2:0", "d3:0"]

    # Asked for more, the page may come back once; nothing found is lost when there is nothing else.
    ids, _, _ = _search(rag_conn, k = 12)
    assert ids[5] == "book:1" and ids[6:8] == ["d4:0", "d5:0"] and len(set(ids)) == 12


def test_a_text_without_pages_is_not_one_page(engine, rag_conn, found):
    _library(rag_conn, [("notes.md", None, f"part {n} worth {n}") for n in range(6)])
    assert _search(rag_conn, k = 3)[0] == ["notes.md:5", "notes.md:4", "notes.md:3"]


# ---- it can only order what the search may see -----------------------------------------------------------------------


def test_nothing_of_another_scope_is_read_or_returned(engine, rag_conn, found):
    _library(rag_conn, _notes(3))
    _library(rag_conn, [("secret", 1, "of another account worth 999")], scope = "kb_b")

    ids, _, _ = _search(rag_conn)

    assert set(ids) == {"d0:0", "d1:0", "d2:0"}
    assert engine.said("read")[0]["read"] == 3


def test_the_documents_asked_for_stay_the_only_ones(engine, rag_conn, found):
    _library(rag_conn, _notes(6))
    assert set(_search(rag_conn, documents = ["d1", "d2"])[0]) == {"d1:0", "d2:0"}


def test_the_citations_are_those_of_the_passages(engine, rag_conn, found, monkeypatch):
    _library(rag_conn, [("a.pdf", 3, "worth 1"), ("b.pdf", 8, "worth 2")], scope = "kb:a")
    monkeypatch.setattr(tool, "scope_to_search", lambda *_a: "kb:a")

    text, sources = tool.search_knowledge_base_with_sources(query = "which one?", scope_kb_id = "a")

    assert [(s["citationId"], s["filename"], s["page"], s["text"]) for s in sources] == [
        (1, "b.pdf", 8, "worth 2"),
        (2, "a.pdf", 3, "worth 1"),
    ]
    assert text.index('source="b.pdf" page="8"') < text.index('source="a.pdf" page="3"')


# ---- without it, the search there was --------------------------------------------------------------------------------


def _missing(engine, monkeypatch):
    engine.path.unlink()


def _off(engine, monkeypatch):
    monkeypatch.setattr("utils.rerank_settings.rerank_enabled", lambda: False)


def _off_for_all(engine, monkeypatch):
    monkeypatch.setattr(config, "RERANK_OFF", True)


@pytest.mark.parametrize(
    "without, why",
    [(_missing, "model not on this computer"), (_off, "off"), (_off_for_all, "off (RAG_RERANK)")],
)
def test_without_the_model_the_results_are_those_of_before(
    engine, rag_conn, found, monkeypatch, without, why
):
    _library(rag_conn, [("book", 7, f"part {n} worth {n}") for n in range(8)])
    before = [h.chunk_id for h in retrieval.retrieve_hybrid(rag_conn, SCOPE, "which one?", k = 5)]
    without(engine, monkeypatch)

    ids, report, _ = _search(rag_conn)

    assert ids == before and report["why"] == why and report["read"] == 0
    assert not engine.said("start")


@pytest.mark.parametrize("how", ["broken", "nan"])
def test_a_failure_leaves_the_search_as_it_was_and_is_not_tried_at_once(
    engine, rag_conn, found, how
):
    _library(rag_conn, _notes(6))
    engine.how(how)

    ids, report, _ = _search(rag_conn)
    assert ids == [f"d{n}:0" for n in range(5)] and report["why"].startswith("it failed")

    engine.how("")
    assert _search(rag_conn)[1]["why"] == "it has just failed"
    rerank._rest_until = 0.0
    assert _search(rag_conn)[0][0] == "d5:0"


def test_an_engine_that_does_not_start(engine, rag_conn, found, monkeypatch):
    monkeypatch.setattr(rerank._Reranker, "_resolve_binary", lambda self: "/nowhere/llama-server")
    _library(rag_conn, _notes(6))
    ids, report, _ = _search(rag_conn)
    assert ids == [f"d{n}:0" for n in range(5)] and report["why"].startswith("it failed")


def test_past_its_time_the_rest_keeps_its_order(engine, rag_conn, found, monkeypatch):
    monkeypatch.setattr(config, "RERANK_SECONDS", 60.0)
    _library(rag_conn, _notes(30))
    _search(rag_conn)  # started
    engine.how("slow")
    monkeypatch.setattr(config, "RERANK_SECONDS", 1.0)

    started = time.monotonic()
    monkeypatch.setattr(config, "RERANK_CPU_CANDIDATES", 100)
    ids, report, _ = _search(rag_conn, k = 30)

    assert time.monotonic() - started < 5
    read = report["read"]
    assert 4 <= read <= 12
    assert ids == [f"d{n}:0" for n in reversed(range(read))] + [f"d{n}:0" for n in range(read, 30)]


def test_a_passage_too_long_for_the_model_is_cut_and_read(engine, rag_conn, found):
    engine.how("small")
    _library(rag_conn, [("a", 1, "worth 1 " + "word " * 900), ("b", 1, "worth 2 " + "word " * 900)])
    assert _search(rag_conn)[0] == ["b:0", "a:0"]


@pytest.mark.parametrize("text", ["漢字" * 4000, "∑∫√" * 3000, "parola " * 3000, "x1=2;" * 3000])
def test_a_cut_is_within_the_tokens(text):
    cut = rerank._cut(text, 800)
    assert text.startswith(cut) and 800 <= len(cut) <= 3000


# ---- the process -----------------------------------------------------------------------------------------------------


def test_one_process_with_a_key_serves_every_search_and_comes_back_if_killed(
    engine, rag_conn, found
):
    _library(rag_conn, _notes(6))
    answers: list = []

    def search():
        from storage import rag_db
        conn = rag_db.get_connection()
        try:
            answers.append(_search(conn)[0][0])
        finally:
            conn.close()

    threads = [threading.Thread(target = search) for _ in range(5)]
    for one in threads:
        one.start()
    for one in threads:
        one.join()
    assert answers == ["d5:0"] * 5
    started = engine.said("start")
    assert len(started) == 1 and "--api-key-file" in started[0]["start"]
    assert "--rerank" in started[0]["start"]

    rerank._server._process.kill()
    rerank._server._process.wait()
    assert _search(rag_conn)[0][0] == "d5:0" and len(engine.said("start")) == 2


def test_unused_it_is_stopped(engine, rag_conn, found, monkeypatch):
    monkeypatch.setattr(rerank, "_IDLE_SECONDS", {True: 0.2, False: 0.2})
    _library(rag_conn, _notes(3))
    _search(rag_conn)
    process = rerank._server._process
    process.wait(timeout = 10)
    assert rerank.status()["loaded"] is False
    assert _search(rag_conn)[0][0] == "d2:0"


# ---- the card --------------------------------------------------------------------------------------------------------


def _on_card(engine) -> bool:
    start = engine.said("start")[-1]["start"]
    return start[start.index("-ngl") + 1] == "-1"


def test_beside_a_chat_that_fills_the_card_the_processor_does_it(engine, rag_conn, found, card):
    _library(rag_conn, _notes(6))
    ids, report, _ = _search(rag_conn)
    assert ids[0] == "d5:0" and report["device"] == "cpu" and not _on_card(engine)
    assert report["noRoom"] == [gc.get().meter.read().free_mib, 1 + 120 + 128]
    assert report["notOnCard"] == f"{report['noRoom'][0]} MiB free of the 249 it needs"
    assert gc.get().residents.log == [], "nothing was unloaded"


def test_room_on_the_card_is_used_and_given_back_to_whoever_needs_it(engine, rag_conn, found, card):
    card.used -= 5000
    _library(rag_conn, _notes(6))

    assert _search(rag_conn)[1]["device"] == "gpu" and _on_card(engine)
    process = rerank._server._process
    assert gc.get().idle(), "the reservation lasts as long as the search"

    with gc.get().reserve(gc.RENDER, "a render", need_mib = 100):
        assert process.poll() is not None
        assert (
            _search(rag_conn)[1]["device"] == "gpu"
        ), "a render that leaves room is not in the way"
        process = rerank._server._process

    with gc.model_load("chat", True):
        assert process.poll() is not None


def test_a_picture_being_made_keeps_the_card(engine, rag_conn, found, card):
    card.used = 300
    _library(rag_conn, _notes(6))
    with gc.get().reserve(gc.GENERATION, "a picture"):
        ids, report, _ = _search(rag_conn)
    assert ids[0] == "d5:0" and report["device"] == "cpu"


def test_a_model_on_its_way_to_the_card_or_the_owners_choice_keeps_it_free(
    engine, rag_conn, found, card, monkeypatch
):
    card.used = 300
    _library(rag_conn, _notes(6))
    monkeypatch.setattr(rerank, "_models_moving", lambda: True)
    assert _search(rag_conn)[1]["device"] == "cpu"
    monkeypatch.setattr(rerank, "_models_moving", lambda: False)
    monkeypatch.setattr(config, "embed_device_preference", lambda: "cpu")
    assert _search(rag_conn)[1]["device"] == "cpu"


def test_whoever_waits_for_the_card_comes_before_a_search(card):
    queue = gc.get()
    first = queue.begin(gc.RENDER, "one", exclusive = True)
    waiting = threading.Thread(target = lambda: queue.end(queue.begin(gc.RENDER, "two")))
    waiting.start()
    while not queue.status()["waiting"]:
        time.sleep(0.01)
    assert queue.take_beside(gc.SEARCH, "search", 0) is None
    queue.end(first)
    waiting.join()
    taken = queue.take_beside(gc.SEARCH, "search", 0)
    assert taken is not None and queue.take_beside(gc.SEARCH, "search", 5000) is None
    queue.end(taken)
    card.readable = False
    assert queue.take_beside(gc.SEARCH, "search", 0) is None


# ---- which model -----------------------------------------------------------------------------------------------------


def test_the_model_is_looked_for_on_this_disk_only(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RERANK_MODEL", "someone/order-GGUF:order-Q8_0.gguf")
    monkeypatch.setattr("utils.hf_cache_settings.active_hf_hub_cache", lambda: str(tmp_path))
    assert rerank.model_path() is None and rerank.status()["on_disk"] is False
    home = tmp_path / "models--someone--order-GGUF"
    (home / "refs").mkdir(parents = True)
    (home / "refs" / "main").write_text("abc")
    (home / "snapshots" / "abc").mkdir(parents = True)
    (home / "snapshots" / "abc" / "other.gguf").write_bytes(b"x")
    assert rerank.model_path() is None
    (home / "snapshots" / "abc" / "order-Q8_0.gguf").write_bytes(b"xy")
    assert rerank.model_path().endswith(os.path.join("abc", "order-Q8_0.gguf"))
    assert rerank.status()["size_bytes"] == 2


def test_the_table_of_words_is_not_counted_on_the_card(tmp_path):
    import numpy as np
    from gguf import GGUFWriter

    path = tmp_path / "m.gguf"
    writer = GGUFWriter(str(path), "bert")
    writer.add_token_list([f"w{n}" for n in range(500)])
    writer.add_token_scores([0.0] * 500)
    writer.add_tensor("token_embd.weight", np.zeros((3000, 1024), dtype = np.float32))
    writer.add_tensor("blk.0.ffn_up.weight", np.zeros((1024, 1024), dtype = np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    assert rerank._on_card_mib(str(path)) in (rerank._WORK_MIB + 4, rerank._WORK_MIB + 5)
    broken = tmp_path / "b.gguf"
    broken.write_bytes(b"GGUF" + b"\1" * 2**21)
    assert rerank._on_card_mib(str(broken)) == rerank._WORK_MIB + 2


def test_a_conversation_is_not_put_in_order(monkeypatch, rag_home):
    """Its turns are chosen by who said what last, not by how well they answer."""
    seen: dict = {}
    monkeypatch.setattr(retrieval, "retrieve_hybrid", lambda *_a, **k: seen.update(k) or [])
    tool.search_knowledge_base_with_sources(query = "q", scope_conversation_id = "t")
    assert seen["in_order"] is False
    tool.search_knowledge_base_with_sources(query = "q", scope_kb_id = "a")
    assert seen["in_order"] is True


def test_the_engine_outlives_the_search_that_started_it(engine, rag_conn, found):
    """Linux ends a child with the thread that forked it: every search from a thread of its own started the
    engine, this one and the embedder's, again."""
    _library(rag_conn, _notes(3))
    texts = ["worth 1", "worth 2"]
    for _ in range(2):
        one = threading.Thread(target = rerank.order, args = ([("which?", t) for t in texts],))
        one.start()
        one.join()
        time.sleep(0.2)
        assert rerank._server._process.poll() is None
    assert len(engine.said("start")) == 1


def test_it_is_no_model_for_a_chat_and_can_be_deleted_from_the_hub(monkeypatch):
    from utils.hidden_models import is_hidden_model, is_selected_embedder

    monkeypatch.setattr(config, "RERANK_MODEL", "Someone/order-GGUF:order-Q8_0.gguf")
    assert is_hidden_model("someone/order-GGUF") and is_selected_embedder("someone/order-gguf")
    from routes import models

    assert "someone/order-gguf" in models.hidden_model_matchers()[1]
    assert not is_hidden_model("someone/order") and not is_selected_embedder("someone/order")
    monkeypatch.setattr(config, "RERANK_MODEL", "/models/order.gguf")
    assert not is_hidden_model("someone/order-GGUF")


# ---- one budget ------------------------------------------------------------------------------------------------------


PAIRS = [("which?", f"worth {n}") for n in range(12)]


def _late(started: float, budget: float) -> float:
    return time.monotonic() - started - budget


def test_a_passage_asked_again_shorter_has_only_the_time_left(monkeypatch):
    """The second request was given all of the first one's time."""
    given: list[float] = []

    class Client:
        def post(self, *_a, timeout, **_k):
            given.append(timeout)
            time.sleep(0.3)
            return type(
                "Answer", (), {"status_code": 500, "text": "input is too large to process"}
            )()

    server = rerank._Reranker()
    monkeypatch.setattr(server, "_client", Client())
    server._port = 1
    try:
        server.scores([("which?", "a"), ("which?", "b")], time.monotonic() + 1.0)
    except Exception:  # noqa: BLE001 - what it does with a refusal is another test
        pass
    assert len(given) == 2 and 0.9 < given[0] <= 1.0 and given[1] <= 0.75


def test_no_request_is_given_more_than_the_time_left(engine, rag_conn, found, monkeypatch):
    """However little was left, a request had half a second."""
    given: list[float] = []
    assert rerank.order(PAIRS).scores
    post = rerank._server._client.post
    monkeypatch.setattr(
        rerank._server._client,
        "post",
        lambda *a, timeout, **k: given.append(timeout) or post(*a, timeout = timeout, **k),
    )
    rerank.order(PAIRS, seconds = 0.2)
    assert given and max(given) <= 0.2


def test_a_slow_start_costs_a_search_no_more_than_its_time(engine, rag_conn, found, monkeypatch):
    """It waited for the engine to start, up to thirty seconds, whatever its own time was."""
    engine.starts_in(6)
    _library(rag_conn, _notes(6))
    monkeypatch.setattr(config, "RERANK_SECONDS", 1.0)

    started = time.monotonic()
    ids, report, _ = _search(rag_conn)

    assert _late(started, 1.0) < 1.5
    assert ids == [f"d{n}:0" for n in range(5)]
    assert report["read"] == 0 and report["why"] == "it did not start in time"
    assert rerank.status()["loaded"] is False, "nothing half started is left behind"

    engine.starts_in(0)
    rerank._rest_until = 0.0
    monkeypatch.setattr(config, "RERANK_SECONDS", 12.0)
    assert _search(rag_conn)[0][0] == "d5:0"


def test_searches_that_wait_for_their_turn_keep_to_their_time(engine, rag_conn, found, monkeypatch):
    rerank.order(PAIRS)
    engine.how("slow")
    monkeypatch.setattr(config, "RERANK_CPU_CANDIDATES", 100)
    late, why = [], []

    def search():
        started = time.monotonic()
        outcome = rerank.order(PAIRS * 4, seconds = 1.0)
        late.append(_late(started, 1.0))
        why.append(outcome.why)

    threads = [threading.Thread(target = search) for _ in range(4)]
    for one in threads:
        one.start()
    for one in threads:
        one.join(20)
    assert len(late) == 4 and max(late) < 0.6
    assert set(why) <= {None, "other searches were using it", "no passage was read in time"}
    assert None in why


# ---- one process -----------------------------------------------------------------------------------------------------


@pytest.fixture
def alive(engine, monkeypatch):
    """The most engines there were at once, counted at every start."""
    processes: list = []
    seen: list[int] = []
    spawn = rerank._Reranker._spawn_once

    def counted(self, *args, **kwargs):
        seen.append(1 + sum(p.poll() is None for p in processes))
        try:
            return spawn(self, *args, **kwargs)
        finally:
            if self._process is not None:
                processes.append(self._process)

    monkeypatch.setattr(rerank._Reranker, "_spawn_once", counted)
    return type(
        "Alive", (), {"most": staticmethod(lambda: max(seen, default = 0)), "processes": processes}
    )


def test_no_second_engine_starts_while_the_first_is_being_stopped(engine, alive, monkeypatch):
    """The first was forgotten before it had ended: a search in between started another one beside it."""
    rerank.order(PAIRS)
    first = rerank._server._process
    stopping, go_on = threading.Event(), threading.Event()
    shutdown = rerank._Reranker._shutdown

    def slowly(self):
        stopping.set()
        go_on.wait(10)
        shutdown(self)

    monkeypatch.setattr(rerank._Reranker, "_shutdown", slowly)
    stop = threading.Thread(target = rerank.release)
    stop.start()
    assert stopping.wait(5)
    outcomes: list = []
    search = threading.Thread(target = lambda: outcomes.append(rerank.order(PAIRS, seconds = 8)))
    search.start()
    time.sleep(1.0)
    assert first.poll() is None and len(engine.said("start")) == 1, "it waits for the first to end"
    go_on.set()
    stop.join(10)
    search.join(10)
    assert outcomes[0].scores and alive.most() == 1 and len(engine.said("start")) == 2


def test_an_old_timer_stops_no_engine_but_its_own(engine, monkeypatch):
    """A timer that had already gone off when the next search began stopped the engine of that search."""
    rerank.order(PAIRS)
    old = rerank._timer
    rerank.order(PAIRS)
    process = rerank._server._process
    old.function(*old.args, **old.kwargs)
    assert process.poll() is None and rerank.status()["loaded"]
    rerank.release()
    rerank.order(PAIRS)
    old.function(*old.args, **old.kwargs)
    assert rerank.status()["loaded"], "nor one started after"


def test_no_timer_runs_while_a_search_is_at_work(engine, monkeypatch):
    monkeypatch.setattr(rerank, "_IDLE_SECONDS", {True: 0.5, False: 0.5})
    monkeypatch.setattr(config, "RERANK_CPU_CANDIDATES", 100)
    rerank.order(PAIRS)
    process = rerank._server._process
    engine.how("slow")
    search = threading.Thread(target = rerank.order, args = (PAIRS * 2,))
    search.start()
    time.sleep(0.2)
    assert not rerank._timer or rerank._timer.finished.is_set(), "cancelled when the search began"
    search.join(20)
    assert len(engine.said("start")) == 1
    process.wait(5)


def test_whoever_needs_the_card_does_not_wait_for_the_whole_search(
    engine, alive, card, monkeypatch
):
    """The search stops where it is and says how far it got; then the engine goes, before the other job looks at
    what is free."""
    card.used = 300
    rerank.order(PAIRS)
    engine.how("slow")
    process = rerank._server._process
    outcomes: list = []
    search = threading.Thread(target = lambda: outcomes.append(rerank.order(PAIRS * 10, seconds = 12)))
    search.start()
    time.sleep(0.6)

    started = time.monotonic()
    with gc.get().reserve(gc.RENDER, "a render", need_mib = 100, wait = 20):
        assert time.monotonic() - started < 2.5
        assert process.poll() is not None
    search.join(10)

    read = [score is not None for score in outcomes[0].scores]
    assert 0 < sum(read) < len(read) and read == sorted(read, reverse = True)
    assert outcomes[0].as_dict()["read"] == sum(read) < outcomes[0].as_dict()["asked"] == 120
    assert gc.get().residents.log == [], "no model of a chat was touched"


def test_searches_stops_and_other_jobs_together_never_make_two_engines_nor_stand_still(
    engine, alive, card, monkeypatch
):
    card.used = 300
    monkeypatch.setattr(rerank, "_IDLE_SECONDS", {True: 0.05, False: 0.05})
    monkeypatch.setattr(rerank, "_REST_SECONDS", 0.0)
    until = time.monotonic() + 6
    wrong: list = []
    done = {"search": 0, "job": 0, "stop": 0}

    def search():
        while time.monotonic() < until:
            outcome = rerank.order(PAIRS, seconds = 3)
            done["search"] += 1
            if (outcome.why or "").startswith("it failed"):
                wrong.append(outcome.why)

    def job():
        while time.monotonic() < until:
            with gc.get().reserve(gc.RENDER, "a render", need_mib = 100, wait = 20):
                if any(p.poll() is None for p in alive.processes) and rerank._server is not None:
                    if rerank._server._on_gpu and rerank._server._process_alive():
                        wrong.append("on the card beside a job that asked for it")
            done["job"] += 1
            time.sleep(0.05)

    def stop():
        while time.monotonic() < until:
            rerank.release()
            done["stop"] += 1
            time.sleep(0.11)

    threads = [threading.Thread(target = f) for f in (search, search, search, search, job, stop)]
    for one in threads:
        one.start()
    for one in threads:
        one.join(30)
    assert not any(one.is_alive() for one in threads), "nobody stands still"
    assert alive.most() == 1 and not wrong and min(done.values()) > 3, (done, wrong[:3])
    assert gc.get().idle() and gc.get().residents.log == []


def test_the_search_loads_without_numpy():
    """Importing the reranker brought numpy with it, and with it missing no route about documents was served."""
    import subprocess

    code = (
        "import sys; sys.modules['numpy'] = None\n"
        "from core.rag import retrieval, rerank\n"
        "assert rerank.order([]).why"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd = Path(__file__).resolve().parent.parent,
        capture_output = True,
        text = True,
        encoding = "utf-8",
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_a_processor_taken_by_other_work_is_given_up_early(engine, rag_conn, found, monkeypatch):
    """Seen live with two chats answering: twelve seconds, and not one passage read."""
    engine.how("slow")
    _library(rag_conn, _notes(30, lambda n: 9 if n == 27 else -n))
    monkeypatch.setattr(rerank, "_FIRST_READ_SECONDS", 0.1)
    ids, report, _ = _search(rag_conn)
    assert ids[0] == "d0:0" and report["read"] == 0
    assert report["why"] == "no passage was read in time" and report["seconds"] < 5
    # Slow, but at work: it has all of a search's time.
    monkeypatch.setattr(rerank, "_FIRST_READ_SECONDS", 3.0)
    ids, report, _ = _search(rag_conn)
    assert ids[0] == "d27:0" and report["read"] == 30


def test_a_chat_model_leaves_the_searches_their_room(engine, monkeypatch):
    from core.inference import llama_cpp

    needs = 1 + rerank._WORK_MIB + rerank._MARGIN_MIB
    assert rerank.room_mib() == needs + rerank._GROWTH_MIB
    assert llama_cpp._room_for_search_mib() == rerank.room_mib()
    monkeypatch.setattr(config, "embed_device_preference", lambda: "cpu")
    assert rerank.room_mib() == 0
    monkeypatch.undo()
    monkeypatch.setattr(config, "RERANK_OFF", True)
    assert llama_cpp._room_for_search_mib() == 0
