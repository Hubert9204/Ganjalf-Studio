#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""How Ganjalf indexes a large archive on this computer: time, memory, graphics memory, disk, stop and resume.

It writes an archive of made-up PDFs and indexes it with the search model of this installation, in a data folder of its
own: the real knowledge bases, settings and chats are only read, to know which model to use. Everything it makes is in
one folder, deleted at the end. scripts/ganjalf-archive-benchmark.sh runs it with Ganjalf off and starts it again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "studio" / "backend"
GB = 1000**3
PAGES = 60  # of one document
SPARE = 5 * GB  # never less than this left on the disk
WORDS = (
    "tensione corrente amplificatore resistenza condensatore filtro frequenza guadagno transistore segnale rumore "
    "impedenza circuito retroazione banda stabilità polo risposta gradino trasformata integrale derivata equazione "
    "matrice carico potenza temperatura giunzione diodo registro contatore memoria periferica antenna linea onda campo "
    "induttanza trave momento sezione tubo portata pressione calore conduzione the of and gate clock pipeline cache "
    "scheduler queue interrupt mutex synthesis placement routing leakage threshold oxide layer training gradient layer"
).split()


# ---- the archive -----------------------------------------------------------------------------------------------------


def _pictures() -> list[bytes]:
    """JPEGs of about 120 KB: they make the size of a real archive, and are not text."""
    import io

    from PIL import Image

    out = []
    for seed in range(12):
        noise = random.Random(seed).randbytes(300 * 220 * 3)
        image = Image.frombytes("RGB", (300, 220), noise).resize((560, 412))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality = 84)
        out.append(buffer.getvalue())
    return out


def _document(path: Path, number: int, pictures: list[bytes]) -> None:
    import pymupdf

    pick = random.Random(number)
    with pymupdf.open() as pdf:
        for page_number in range(1, PAGES + 1):
            page = pdf.new_page()
            words = " ".join(pick.choices(WORDS, k = 190))
            text = f"Scheda {number:05d}x{page_number:02d}. {words}."
            page.insert_textbox(pymupdf.Rect(50, 50, 545, 440), text, fontsize = 10.5)
            # Not shared between pages, as in scans and exported slides.
            page.insert_image(
                pymupdf.Rect(90, 460, 505, 780),
                stream = pictures[pick.randrange(len(pictures))] + pick.randbytes(16),
            )
        partial = path.with_suffix(".part")
        pdf.save(str(partial))
    os.replace(partial, path)


def grow_archive(folder: Path, target: int) -> int:
    folder.mkdir(parents = True, exist_ok = True)
    have = {p.name: p.stat().st_size for p in folder.rglob("*.pdf")}
    size, number, pictures = sum(have.values()), 0, _pictures()
    while size < target:
        number += 1
        path = folder / f"corso-{number % 20:02d}" / f"dispensa-{number:05d}.pdf"
        if path.name in have:
            continue
        path.parent.mkdir(exist_ok = True)
        check_room(folder)
        _document(path, number, pictures)
        size += path.stat().st_size
    return size


# ---- the indexing, in a process that can be killed --------------------------------------------------------------------


def _installed() -> dict:
    """Read from the real installation: which search model, where it was downloaded, which llama-server."""
    sys.path.insert(0, str(BACKEND))
    os.chdir(BACKEND)
    from core.inference.llama_cpp import LlamaCppBackend
    from core.rag import config
    from utils import embedding_model_settings as settings
    from utils.paths.storage_roots import setup_cache_env, studio_root

    setup_cache_env()
    from huggingface_hub import constants

    model = config.effective_embedding_model()
    return {
        "home": str(studio_root()),
        "model": model,
        "repo": settings.get_stored_gguf_repo(model),
        "files": settings.get_stored_gguf_files(model),
        "backend": settings.get_stored_backend(model),
        "device": settings.get_stored_embedding_device(),
        "cache": str(constants.HF_HUB_CACHE),
        "llama_server": LlamaCppBackend._find_llama_server_binary(),
    }


def _index(folder: str, made_up_vectors: bool) -> None:
    """Links the folder once, then syncs it to the end, saying how it goes as JSON lines."""
    sys.path.insert(0, str(BACKEND))
    os.chdir(BACKEND)
    if made_up_vectors:
        _use_made_up_vectors()
    from core.rag import folder_sync, store
    from storage import rag_db

    known = json.loads(os.environ["GANJALF_BENCH_MODEL"])
    if not made_up_vectors:
        from utils import embedding_model_settings as settings
        if settings.get_rag_embedding_model() != known["model"]:
            settings.set_rag_embedding_model(
                known["model"],
                gguf_repo = known["repo"],
                backend = known["backend"],
                gguf_files = known["files"],
            )
        if known["device"]:
            settings.set_embedding_device(known["device"])
    rag_db.reconcile_orphaned_ingestion_jobs()
    conn = rag_db.get_connection()
    bases = conn.execute("SELECT id FROM knowledge_bases").fetchall()
    base = bases[0]["id"] if bases else store.create_kb(conn, name = "Archivio di prova")
    base = base if isinstance(base, str) else base["id"]
    linked = folder_sync.list_folders(store.kb_scope(base))
    if linked:
        job = folder_sync.request_sync(linked[0]["id"])
    else:
        _, job = folder_sync.create_folder_with_sync(
            scope_type = "knowledge_base", scope_id = base, path = folder
        )
    folder_sync.start_auto_sync()
    while True:
        row = folder_sync.get_job(job)
        done = conn.execute("SELECT count(*) FROM documents WHERE status='completed'").fetchone()[0]
        print(
            json.dumps({"done": done, "status": row["status"], "error": row.get("error")}),
            flush = True,
        )
        if row["status"] in ("completed", "failed"):
            break
        time.sleep(1)
    print(json.dumps({"finished": row["status"]}), flush = True)


def _use_made_up_vectors() -> None:
    """For a computer without the model: everything but the vectors is measured."""
    from core.rag import config, embeddings

    config.EMBED_BACKEND = "sentence-transformers"

    def vector(text: str) -> list[float]:
        pick = random.Random(hashlib.md5(text.encode()).digest())
        return [pick.gauss(0, 1) / 32 for _ in range(1024)]

    embeddings.encode = lambda texts, **_: [vector(t) for t in texts]
    embeddings.encode_with_identity = lambda texts, **_: ([vector(t) for t in texts], "made-up")
    embeddings.dim = lambda *_: 1024
    embeddings.max_tokens = lambda *_: None
    embeddings.token_counter = lambda *_: lambda text: max(1, len(text) // 4)
    embeddings.warm = lambda *_: None


def _search(count: int, made_up_vectors: bool) -> None:
    sys.path.insert(0, str(BACKEND))
    os.chdir(BACKEND)
    if made_up_vectors:
        _use_made_up_vectors()
    from core.rag import retrieval, store
    from storage import rag_db

    conn = rag_db.get_connection()
    scope = store.kb_scope(conn.execute("SELECT id FROM knowledge_bases").fetchone()["id"])
    numbers = [
        int(row["filename"].rsplit("-", 1)[1][:5])
        for row in conn.execute("SELECT filename FROM documents WHERE status='completed'")
    ]
    pick, times, found = random.Random(7), [], 0
    for _ in range(count):
        number, page = pick.choice(numbers), pick.randint(1, PAGES)
        started = time.monotonic()
        hits = retrieval.retrieve_hybrid(conn, scope, f"scheda {number:05d}x{page:02d}", k = 5)
        times.append(time.monotonic() - started)
        rows = store.chunks_by_id(conn, [hit.chunk_id for hit in hits])
        found += any(
            f"{number:05d}.pdf" in rows[hit.chunk_id]["filename"]
            and rows[hit.chunk_id]["page_number"] == page
            for hit in hits
            if hit.chunk_id in rows
        )
    chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(
        json.dumps(
            {
                "median": sorted(times)[count // 2],
                "slowest": max(times),
                "found": found,
                "of": count,
                "chunks": chunks,
            }
        )
    )


# ---- the measurement -------------------------------------------------------------------------------------------------


class Watch:
    """Highest memory of the indexing process and its children, and the graphics memory in use above the start."""

    def __init__(self, pid: int):
        import psutil
        self.process, self.memory = psutil.Process(pid), 0
        self.graphics = 0

    def look(self) -> None:
        import psutil

        total = 0
        try:
            for process in [self.process, *self.process.children(recursive = True)]:
                total += process.memory_info().rss
        except psutil.Error:
            pass
        self.memory = max(self.memory, total)
        self.graphics = max(self.graphics, graphics_memory())


def graphics_memory() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output = True,
            text = True,
            timeout = 10,
        ).stdout
        return sum(int(line) for line in out.split()) * 1024**2
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


class NoRoom(Exception):
    pass


def check_room(folder: Path) -> None:
    """Somebody else may be filling the disk in these hours."""
    free = shutil.disk_usage(folder).free
    if free < SPARE:
        raise NoRoom(f"restano solo {free / GB:.1f} GB liberi")


def size_of(folder: Path) -> int:
    """Space on the disk: a "cloned-" document shares the blocks of its original and takes none."""
    return sum(
        p.stat().st_blocks * 512
        for p in folder.rglob("*")
        if p.is_file() and not p.is_symlink() and not p.name.startswith("cloned-")
    )


def fingerprint(folder: Path) -> dict[str, str]:
    out = {}
    for path in sorted(folder.rglob("*.pdf")):
        with path.open("rb") as handle:
            out[str(path.relative_to(folder))] = hashlib.file_digest(handle, "sha256").hexdigest()
    return out


def run_index(
    archive: Path,
    env: dict,
    flags: list[str],
    stop_at: int | None = None,
) -> dict:
    """One indexing to its end, or killed without warning once ``stop_at`` documents are done."""
    before = graphics_memory()
    started = time.monotonic()
    child = subprocess.Popen(
        [sys.executable, __file__, "--index", str(archive), *flags],
        env = env,
        stdout = subprocess.PIPE,
        stderr = open(archive.parent / "log.txt", "ab"),
        text = True,
        start_new_session = True,
    )
    watch, last, shown = Watch(child.pid), {}, 0.0
    try:
        for line in child.stdout:
            try:
                last.update(json.loads(line))
            except ValueError:
                continue
            watch.look()
            check_room(archive)
            if time.monotonic() - shown > 60:
                shown = time.monotonic()
                print(
                    f"    {last.get('done', 0)} documenti, {(shown - started) / 60:.0f} minuti",
                    flush = True,
                )
            if stop_at is not None and last.get("done", 0) >= stop_at:
                break
        else:
            child.wait()
    finally:
        # The cut on purpose, Ctrl+C and a full disk alike: it has a session of its own, so nobody else stops it.
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    return {
        # Of the process, whatever it said before: 0, -9 for the cut on purpose.
        "exit": child.returncode,
        "seconds": time.monotonic() - started,
        "memory": watch.memory,
        "graphics": max(0, watch.graphics - before),
        **last,
    }


def documents(home: Path) -> dict[str, str]:
    """Completed documents, by file name: the same id later means that it was not read again."""
    with sqlite3.connect(f"file:{home / 'rag' / 'rag.db'}?mode=ro", uri = True) as conn:
        return dict(conn.execute("SELECT filename, id FROM documents WHERE status='completed'"))


def verdict(report: dict, sizes: list[float] | None = None) -> list[str]:
    """What of the criteria is not shown by the measures, in words; empty when all of it is.

    It judges a report written before it existed too: what that one does not hold is said, not guessed."""
    wrong = []
    measured = report.get("sizes") or []
    if report.get("interrupted"):
        wrong.append(f"la misura e' stata interrotta: {report['interrupted']}")
    left = list(measured)
    for size in sorted(sizes or []):
        # Each size by a measure of its own: twenty gigabytes say nothing of how one went. The archive stops at the
        # first document past the size, so it is a little over it.
        mine = [one for one in left if 0.99 * size <= one["gb"] <= size + max(0.1 * size, 0.02)]
        if mine:
            left.remove(mine[0])
        else:
            wrong.append(f"{size:g} GB: non misurati")
    for one in measured:
        name = f"{one['gb']:.2f} GB"
        if one.get("status") != "completed":
            wrong.append(
                f"{name}: indicizzazione finita come {one.get('status')!r} ({one.get('error')})"
            )
        if one.get("indexed") != one.get("documents"):
            wrong.append(
                f"{name}: indicizzati {one.get('indexed')} documenti su {one.get('documents')}"
            )
        if one.get("read_again") != 0:
            wrong.append(f"{name}: riletti {one.get('read_again')} documenti gia' fatti, attesi 0")
        if one.get("exit") not in (0, None):
            wrong.append(f"{name}: il processo che indicizza e' uscito con codice {one['exit']}")
        if "killed_at" in one and not one.get("already", 0) < one["killed_at"] < one["documents"]:
            wrong.append(
                f"{name}: ucciso con {one['killed_at']} documenti su {one['documents']}: non prova la ripresa"
            )
        search = one.get("search") or {}
        if "median" not in search:
            wrong.append(
                f"{name}: la ricerca non ha risposto ({search.get('failed', 'nessun esito')})"
            )
    if measured and not any("killed_at" in one for one in measured):
        wrong.append("nessuna indicizzazione interrotta e ripresa")
    changed = report.get("changed")
    if changed is None:
        wrong.append("file cambiato e file tolto: non provati")
        return wrong
    if changed.get("read_again") != 1:
        wrong.append(
            f"dopo il cambio di un file ne sono stati riletti {changed.get('read_again')}, atteso 1"
        )
    if changed.get("gone") != 1:
        wrong.append(f"dopo averne tolto uno ne sono spariti {changed.get('gone')}, atteso 1")
    if changed.get("originals_identical") is not True:
        wrong.append("gli originali NON sono identici")
    if changed.get("status", "completed") != "completed" or changed.get("exit", 0) != 0:
        wrong.append(
            f"l'aggiornamento finale e' finito come {changed.get('status')!r}, codice {changed.get('exit')}"
        )
    if "indexed" in changed and changed["indexed"] != changed["documents"]:
        wrong.append(
            f"alla fine {changed['indexed']} documenti nell'indice e {changed['documents']} nella cartella"
        )
    return wrong


def judge(report: dict, sizes: list[float] | None = None) -> int:
    """Say it, and give the exit code: 0, or 2 when a criterion is not met by what was measured."""
    wrong = verdict(report, sizes)
    report["passed"], report["problems"] = not wrong, wrong
    if not wrong:
        print("CRITERI SUPERATI da tutte le misure.")
        return 0
    print("CRITERI NON SUPERATI (le misure restano nel rapporto):")
    for one in wrong:
        print(f"  - {one}")
    return 2


def show(one: dict) -> None:
    search = one["search"]
    print(
        f"   {one['gb']:.2f} GB, {one['pages']} pagine, {one['indexed']}/{one['documents']} documenti: "
        f"{one['hours']:.2f} ore | RAM {one['memory_gb']:.1f} GB | VRAM {one['graphics_gb']:.1f} GB | "
        f"indice {one['index_gb']:.2f} GB"
    )
    if "median" in search:
        print(
            f"   ricerca: meta' entro {search['median'] * 1000:.0f} ms, la piu' lenta {search['slowest']:.2f} s, "
            f"pagina giusta {search['found']}/{search['of']}"
        )
    if "killed_at" in one:
        print(
            f"   ucciso con {one['killed_at']} documenti fatti, riletti dopo: {one['read_again']} (atteso 0)",
            flush = True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sizes", default = "1,5,20", help = "GB, growing")
    parser.add_argument("--work", type = Path, default = Path.home() / "ganjalf-archivio-di-prova")
    parser.add_argument("--report", type = Path, default = Path.home() / "ganjalf-misura-archivio.json")
    parser.add_argument("--made-up-vectors", action = "store_true", help = "without the search model")
    parser.add_argument(
        "--only-check", action = "store_true", help = "say whether it can run, and stop"
    )
    parser.add_argument(
        "--judge", type = Path, help = "only say what a report already written shows; writes nothing"
    )
    parser.add_argument("--index", help = argparse.SUPPRESS)
    parser.add_argument("--search", type = int, help = argparse.SUPPRESS)
    options = parser.parse_args()
    if options.index:
        _index(options.index, options.made_up_vectors)
        return 0
    if options.search:
        _search(options.search, options.made_up_vectors)
        return 0

    sizes = [float(one) for one in options.sizes.split(",")]
    if options.judge:
        return judge(json.loads(options.judge.read_text()), sizes)
    work = options.work.expanduser().resolve()
    if work.exists():
        print(
            f"{work} c'e' gia': scegline un'altra con --work, o cancellala se e' di una prova interrotta."
        )
        return 1
    room = shutil.disk_usage(work.parent).free
    needed = int(max(sizes) * GB * 1.4) + 10 * GB
    if room < needed:
        print(f"Servono {needed / GB:.0f} GB liberi e ce ne sono {room / GB:.0f}: non comincio.")
        return 1

    known = {} if options.made_up_vectors else _installed()
    if options.only_check:
        print(f"{room / GB:.0f} GB liberi, modello {known.get('model', 'finto')}: si puo' fare.")
        return 0
    archive, home = work / "archivio", work / "dati"
    work.mkdir()
    env = {
        **os.environ,
        "UNSLOTH_STUDIO_HOME": str(home),
        "GANJALF_BENCH_MODEL": json.dumps(known),
        "HF_HUB_OFFLINE": "1",
        "RAG_VEC_ANN_AUTO_INSTALL": "0",
    }
    if known:
        env["HF_HUB_CACHE"] = known["cache"]
        if known["llama_server"]:
            env["LLAMA_SERVER_PATH"] = known["llama_server"]
    flags = ["--made-up-vectors"] if options.made_up_vectors else []
    report: dict = {"model": known.get("model", "vettori finti"), "sizes": []}
    if options.report.exists():
        os.replace(options.report, options.report.with_suffix(".precedente.json"))

    def stop(*_) -> None:
        raise KeyboardInterrupt

    # As Ctrl+C: what was measured is kept and the test folder goes.
    handlers = {one: signal.getsignal(one) for one in (signal.SIGTERM, signal.SIGINT)}
    signal.signal(signal.SIGTERM, stop)
    cuts = 0
    spent = 0.0
    try:
        # First a tiny one: a computer where it cannot work says so in a minute.
        for size in [0.05, *sizes]:
            print(f"== {size:g} GB: scrivo l'archivio", flush = True)
            written = grow_archive(archive, int(size * GB))
            before = documents(home) if (home / "rag" / "rag.db").exists() else {}
            total = sum(1 for _ in archive.rglob("*.pdf"))
            one: dict = {"gb": written / GB, "documents": total, "pages": total * PAGES}
            memory = graphics = 0
            if cuts < 2:
                # Killed at a third of the new ones, as by a power cut: in the rehearsal, and in the first real size.
                cuts += 1
                already = len(before)
                cut = run_index(
                    archive, env, flags, stop_at = already + max(1, (total - already) // 3)
                )
                spent += cut["seconds"]
                kept = documents(home)
                memory, graphics = cut["memory"], cut["graphics"]
                before = kept
                one["already"], one["killed_at"] = already, len(kept)
            result = run_index(archive, env, flags)
            spent += result["seconds"]
            after = documents(home)
            one.update(
                hours = spent / 3600,
                memory_gb = max(memory, result["memory"]) / GB,
                graphics_gb = max(graphics, result["graphics"]) / GB,
                index_gb = size_of(home) / GB,
                indexed = len(after),
                read_again = sum(1 for name, key in before.items() if after.get(name) != key),
                status = result.get("finished", result.get("status")),
                exit = result["exit"],
                error = result.get("error"),
            )
            found = subprocess.run(
                [sys.executable, __file__, "--search", "40", *flags],
                env = env,
                capture_output = True,
                text = True,
            )
            try:
                one["search"] = json.loads(found.stdout.splitlines()[-1])
            except (IndexError, ValueError):
                one["search"] = {"failed": found.stderr[-400:]}
            report["sizes"].append(one)
            options.report.write_text(json.dumps(report, indent = 1))
            show(one)
            if one["status"] != "completed":
                report["log"] = (work / "log.txt").read_text(errors = "replace")[-6000:]
                judge(report, sizes)
                options.report.write_text(json.dumps(report, indent = 1))
                print(
                    f"L'indicizzazione non e' riuscita: mi fermo. Il motivo e' in {options.report}."
                )
                return 1

        print("== un file cambiato, uno tolto, originali", flush = True)
        names = sorted(archive.rglob("*.pdf"))
        _document(names[0], 99_999, _pictures())
        names[1].unlink()
        before, prints = documents(home), fingerprint(archive)
        result = run_index(archive, env, flags)
        after = documents(home)
        report["changed"] = {
            "read_again": sum(1 for name, key in after.items() if before.get(name) != key),
            "gone": len(before.keys() - after.keys()),
            "originals_identical": fingerprint(archive) == prints,
            "status": result.get("finished", result.get("status")),
            "error": result.get("error"),
            "exit": result["exit"],
            "indexed": len(after),
            "documents": sum(1 for _ in archive.rglob("*.pdf")),
        }
        options.report.write_text(json.dumps(report, indent = 1))
        changed = report["changed"]
        print(
            f"   riletti {changed['read_again']} (atteso 1), tolti {changed['gone']} (atteso 1), "
            f"originali identici: {'si' if changed['originals_identical'] else 'NO'}"
        )
    except (KeyboardInterrupt, NoRoom) as cut:
        report["interrupted"] = str(cut) or "fermata a mano"
        report["passed"], report["problems"] = False, verdict(report, sizes)
        options.report.write_text(json.dumps(report, indent = 1))
        print(
            f"Misura interrotta ({report['interrupted']}): {len(report['sizes'])} dimensioni misurate, "
            f"in {options.report}."
        )
        return 130 if isinstance(cut, KeyboardInterrupt) else 1
    finally:
        # A second Ctrl+C must not leave twenty gigabytes behind.
        for one in handlers:
            signal.signal(one, signal.SIG_IGN)
        shutil.rmtree(work, ignore_errors = True)
        for one, handler in handlers.items():
            signal.signal(one, handler)
    code = judge(report, sizes)
    options.report.write_text(json.dumps(report, indent = 1))
    print(f"Finito. La misura e' in {options.report}; la cartella di prova e' stata cancellata.")
    return code


if __name__ == "__main__":
    sys.exit(main())
