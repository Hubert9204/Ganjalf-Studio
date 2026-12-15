"""M0 prototype of the desktop bridge (ponte desktop). Standard library only.

Three roles, the same topology as Ganjalf's device link:
  serve    runs where Ganjalf runs (host or container). Holds jobs; nothing else.
  desktop  runs on the desktop next to FilmCraft. Calls `serve` (outbound only),
           forwards each job to FilmCraft's loopback control channel, posts the reply.
  client   stands in for an agent: submits jobs to `serve` and measures round trips.

Every message between serve and desktop is signed with HMAC-SHA256 over
(timestamp, nonce, body); stale or repeated signatures are refused. The shared
secret comes from M0_BRIDGE_SECRET and the FilmCraft token from
FILMCRAFT_CONTROL_TOKEN; neither is printed or sent in clear.

The desktop refuses any method not in ALLOWED_METHODS: the real bridge (M3) will
take that list from Ganjalf's per-app permissions instead.

Examples:
  # where Ganjalf runs (port published to the LAN or to the host):
  M0_BRIDGE_SECRET=... python3 -I m0_relay.py serve --bind 0.0.0.0 --port 8899
  # on the desktop, with FilmCraft running with --control 9886:
  M0_BRIDGE_SECRET=... FILMCRAFT_CONTROL_TOKEN=... python3 -I m0_relay.py desktop --server http://HOST:8899
  # where Ganjalf runs:
  M0_BRIDGE_SECRET=... python3 -I m0_relay.py client --server http://127.0.0.1:8899 --clip /abs/clip.mp4
"""

import argparse
import hashlib
import hmac
import json
import os
import queue
import secrets
import socket
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_SKEW = 60
ALLOWED_METHODS = {"engine.execute", "engine.commands", "ui.inspect", "ui.screenshot"}


def secret():
    value = os.environ.get("M0_BRIDGE_SECRET", "")
    if len(value) < 32:
        sys.exit("M0_BRIDGE_SECRET must be at least 32 characters")
    return value.encode()


def sign(key, body):
    ts, nonce = str(int(time.time())), secrets.token_hex(12)
    mac = hmac.new(key, f"{ts}.{nonce}.".encode() + body, hashlib.sha256).hexdigest()
    return {"X-M0-Ts": ts, "X-M0-Nonce": nonce, "X-M0-Sig": mac}


class Verifier:
    def __init__(self, key):
        self.key, self.seen, self.lock = key, {}, threading.Lock()

    def ok(self, headers, body):
        ts, nonce, sig = (
            headers.get("X-M0-Ts", ""),
            headers.get("X-M0-Nonce", ""),
            headers.get("X-M0-Sig", ""),
        )
        if not ts.isdigit() or abs(time.time() - int(ts)) > MAX_SKEW or not nonce:
            return False
        want = hmac.new(self.key, f"{ts}.{nonce}.".encode() + body, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(want, sig):
            return False
        with self.lock:
            now = time.time()
            self.seen = {n: t for n, t in self.seen.items() if now - t < 2 * MAX_SKEW}
            if nonce in self.seen:
                return False
            self.seen[nonce] = now
        return True


def post(
    url,
    key,
    payload,
    timeout = 40,
):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data = body,
        method = "POST",
        headers = {"Content-Type": "application/json", **sign(key, body)},
    )
    with urllib.request.urlopen(req, timeout = timeout) as resp:
        raw = resp.read()
        verifier_headers = {
            k: resp.headers.get(k, "") for k in ("X-M0-Ts", "X-M0-Nonce", "X-M0-Sig")
        }
    return raw, verifier_headers


# ---------------------------------------------------------------- serve
def serve(args):
    key = secret()
    verifier = Verifier(key)
    jobs, results, waiters = queue.Queue(), {}, {}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for k, v in sign(key, body).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length > 4 << 20:
                return self.reply(413, {"error": "too large"})
            body = self.rfile.read(length)
            if not verifier.ok(self.headers, body):
                return self.reply(401, {"error": "bad signature"})
            msg = json.loads(body or b"{}")
            if self.path == "/job":  # the agent side
                if (
                    self.client_address[0] not in ("127.0.0.1", "::1")
                    and not args.allow_remote_jobs
                ):
                    return self.reply(403, {"error": "jobs only from loopback"})
                job_id = secrets.token_hex(8)
                event = threading.Event()
                with lock:
                    waiters[job_id] = event
                jobs.put({"job": job_id, "method": msg["method"], "params": msg.get("params", {})})
                if not event.wait(msg.get("timeout", 60)):
                    return self.reply(504, {"error": "desktop did not answer"})
                with lock:
                    waiters.pop(job_id, None)
                    return self.reply(200, results.pop(job_id))
            if self.path == "/poll":  # the desktop side, long poll
                try:
                    return self.reply(200, jobs.get(timeout = 25))
                except queue.Empty:
                    return self.reply(200, {"job": None})
            if self.path == "/result":
                with lock:
                    results[msg["job"]] = msg["reply"]
                    event = waiters.get(msg["job"])
                if event:
                    event.set()
                return self.reply(200, {"ok": True})
            return self.reply(404, {"error": "unknown path"})

    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    print(f"serve: listening on {args.bind}:{args.port}", flush = True)
    server.serve_forever()


# ---------------------------------------------------------------- desktop
def desktop(args):
    key = secret()
    verifier = Verifier(key)
    token = os.environ.get("FILMCRAFT_CONTROL_TOKEN", "")
    if len(token) != 64:
        sys.exit("FILMCRAFT_CONTROL_TOKEN missing")
    conn = {"file": None}

    def control(method, params):
        if method not in ALLOWED_METHODS:
            return {"ok": False, "error": f"method {method} is not allowed by the bridge"}
        for attempt in (1, 2):
            try:
                if conn["file"] is None:
                    sock = socket.create_connection(("127.0.0.1", args.port), timeout = 120)
                    conn["file"] = sock.makefile("rw", encoding = "utf-8")
                f = conn["file"]
                f.write(
                    json.dumps({"id": 1, "token": token, "method": method, "params": params}) + "\n"
                )
                f.flush()
                line = f.readline()
                if line:
                    return json.loads(line)
                raise ConnectionError("closed")
            except (OSError, ValueError):
                conn["file"] = None
        return {"ok": False, "error": "FilmCraft control channel unreachable"}

    print(f"desktop: polling {args.server}", flush = True)
    while True:
        try:
            raw, headers = post(args.server + "/poll", key, {"desktop": socket.gethostname()})
            if not verifier.ok(headers, raw):
                print("desktop: unsigned reply from server, ignored", file = sys.stderr)
                time.sleep(2)
                continue
            job = json.loads(raw)
            if not job.get("job"):
                continue
            reply = control(job["method"], job.get("params", {}))
            post(args.server + "/result", key, {"job": job["job"], "reply": reply})
        except OSError as error:
            print(f"desktop: {error}; retrying", file = sys.stderr)
            time.sleep(2)


# ---------------------------------------------------------------- client
def client(args):
    key = secret()
    verifier = Verifier(key)
    rows = []

    def job(method, params = None):
        t0 = time.monotonic()
        raw, headers = post(args.server + "/job", key, {"method": method, "params": params or {}})
        ms = round((time.monotonic() - t0) * 1000, 1)
        reply = json.loads(raw)
        rows.append(
            {
                "method": method,
                "ok": reply.get("ok"),
                "ms": ms,
                "signed": verifier.ok(headers, raw),
                "error": None if reply.get("ok") else str(reply)[:200],
            }
        )
        return reply

    job("ui.inspect")
    imported = job("engine.execute", {"command": "file.import", "params": {"paths": [args.clip]}})
    items = (imported.get("result") or {}).get("items") or []
    job(
        "engine.execute",
        {
            "command": "file.newSequence",
            "params": {"name": "M0 bridge", "width": 1280, "height": 720, "fps": 30},
        },
    )
    if items:
        job(
            "engine.execute",
            {
                "command": "timeline.place",
                "params": {"item": items[0], "track": "V1", "seconds": 0},
            },
        )
    job("app.quit")  # must be refused by the desktop side
    samples = []
    for _ in range(20):
        t0 = time.monotonic()
        post(args.server + "/job", key, {"method": "ui.inspect"})
        samples.append((time.monotonic() - t0) * 1000)
    samples.sort()
    # a forged request must be refused by serve
    body = json.dumps({"method": "ui.inspect"}).encode()
    forged = urllib.request.Request(
        args.server + "/job",
        data = body,
        method = "POST",
        headers = {"X-M0-Ts": str(int(time.time())), "X-M0-Nonce": "x", "X-M0-Sig": "0" * 64},
    )
    try:
        urllib.request.urlopen(forged, timeout = 10)
        forged_refused = False
    except urllib.error.HTTPError as error:
        forged_refused = error.code == 401
    result = {
        "steps": rows,
        "round_trip_ms": {
            "n": len(samples),
            "median": round(samples[10], 1),
            "max": round(samples[-1], 1),
        },
        "forged_refused": forged_refused,
    }
    print(json.dumps(result, indent = 2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent = 2)
    quit_refused = any(r["method"] == "app.quit" and r["ok"] is False for r in rows)
    others_ok = all(r["ok"] for r in rows if r["method"] != "app.quit")
    return 0 if quit_refused and others_ok and forged_refused else 1


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest = "role", required = True)
    s = sub.add_parser("serve")
    s.add_argument("--bind", default = "127.0.0.1")
    s.add_argument("--port", type = int, default = 8899)
    s.add_argument("--allow-remote-jobs", action = "store_true")
    d = sub.add_parser("desktop")
    d.add_argument("--server", required = True)
    d.add_argument("--port", type = int, default = 9886, help = "FilmCraft control port on this desktop")
    c = sub.add_parser("client")
    c.add_argument("--server", default = "http://127.0.0.1:8899")
    c.add_argument("--clip", required = True)
    c.add_argument("--out", default = "")
    args = parser.parse_args()
    return {"serve": serve, "desktop": desktop, "client": client}[args.role](args) or 0


if __name__ == "__main__":
    sys.exit(main())
