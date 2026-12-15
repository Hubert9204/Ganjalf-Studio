"""M0 feasibility test: drive a FilmCraft window through its control channel.

Run FilmCraft first, in the same shell environment:
  export FILMCRAFT_CONTROL_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
  filmcraft --control 9886 &
Then:
  python3 -I m0_desktop.py --host 127.0.0.1 --port 9886 --clip /abs/path/clip_a.mp4 --out DIR

--host lets the same test run from a container (host.docker.internal, the bridge
gateway, or a relay). The token is read from FILMCRAFT_CONTROL_TOKEN and never printed.
Results go to DIR/m0_desktop.json; the screenshot to DIR/m0_desktop.png when the
app can write it (the path is the app's, on the desktop side).
"""

import argparse
import json
import os
import socket
import sys
import time


class Control:
    def __init__(
        self,
        host,
        port,
        token,
        timeout = 30,
    ):
        self.sock = socket.create_connection((host, port), timeout = timeout)
        self.file = self.sock.makefile("rw", encoding = "utf-8")
        self.token = token
        self.next_id = 0

    def call(
        self,
        method,
        params = None,
    ):
        self.next_id += 1
        self.file.write(
            json.dumps(
                {"id": self.next_id, "token": self.token, "method": method, "params": params or {}}
            )
            + "\n"
        )
        self.file.flush()
        line = self.file.readline()
        if not line:
            raise ConnectionError("connection closed")
        return json.loads(line)

    def close(self):
        self.sock.close()


def timed(rows, name, fn):
    start = time.monotonic()
    try:
        reply = fn()
        ok = isinstance(reply, dict) and reply.get("ok") is True
        rows.append(
            {
                "step": name,
                "ok": ok,
                "ms": round((time.monotonic() - start) * 1000, 1),
                "error": None if ok else str(reply)[:300],
            }
        )
        return reply.get("result") if ok else None
    except Exception as error:
        rows.append(
            {
                "step": name,
                "ok": False,
                "ms": round((time.monotonic() - start) * 1000, 1),
                "error": str(error)[:300],
            }
        )
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default = "127.0.0.1")
    parser.add_argument("--port", type = int, default = 9886)
    parser.add_argument(
        "--clip", required = True, help = "absolute path of a clip, as the desktop sees it"
    )
    parser.add_argument("--out", required = True)
    parser.add_argument(
        "--desktop-out", default = "", help = "the --out folder as the desktop sees it (default: same)"
    )
    args = parser.parse_args()

    token = os.environ.get("FILMCRAFT_CONTROL_TOKEN", "")
    if len(token) != 64:
        print("FILMCRAFT_CONTROL_TOKEN is missing or not 64 hex characters", file = sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok = True)
    desktop_out = args.desktop_out or os.path.abspath(args.out)
    rows = []
    result = {"host": args.host, "port": args.port, "steps": rows}

    start = time.monotonic()
    try:
        control = Control(args.host, args.port, token)
    except OSError as error:
        result["connect_error"] = str(error)
        print(json.dumps(result, indent = 2))
        with open(os.path.join(args.out, "m0_desktop.json"), "w") as f:
            json.dump(result, f, indent = 2)
        return 1
    result["connect_ms"] = round((time.monotonic() - start) * 1000, 1)

    inspect = timed(rows, "ui.inspect", lambda: control.call("ui.inspect"))
    if inspect:
        result["control_state"] = inspect.get("control")
    commands = timed(rows, "engine.commands", lambda: control.call("engine.commands"))
    result["command_count"] = len(commands) if isinstance(commands, list) else None
    imported = timed(
        rows,
        "file.import",
        lambda: control.call(
            "engine.execute", {"command": "file.import", "params": {"paths": [args.clip]}}
        ),
    )
    items = (imported or {}).get("items") or []
    timed(
        rows,
        "file.newSequence",
        lambda: control.call(
            "engine.execute",
            {
                "command": "file.newSequence",
                "params": {"name": "M0 desktop", "width": 1280, "height": 720, "fps": 30},
            },
        ),
    )
    if items:
        timed(
            rows,
            "timeline.place",
            lambda: control.call(
                "engine.execute",
                {
                    "command": "timeline.place",
                    "params": {"item": items[0], "track": "V1", "seconds": 0},
                },
            ),
        )
    shot = os.path.join(desktop_out, "m0_desktop.png")
    timed(rows, "ui.screenshot", lambda: control.call("ui.screenshot", {"path": shot}))

    # latency of a cheap read, 20 times
    samples = []
    for _ in range(20):
        t0 = time.monotonic()
        reply = control.call("ui.inspect")
        if reply.get("ok"):
            samples.append((time.monotonic() - t0) * 1000)
    samples.sort()
    result["inspect_ms"] = {
        "n": len(samples),
        "median": round(samples[len(samples) // 2], 1) if samples else None,
        "max": round(samples[-1], 1) if samples else None,
    }
    control.close()

    # a wrong token must be refused
    try:
        bad = Control(args.host, args.port, "0" * 64)
        reply = bad.call("ui.inspect")
        result["wrong_token_refused"] = reply.get("ok") is False
        bad.close()
    except (OSError, ValueError) as error:
        result["wrong_token_refused"] = True
        result["wrong_token_note"] = str(error)[:200]

    with open(os.path.join(args.out, "m0_desktop.json"), "w") as f:
        json.dump(result, f, indent = 2)
    print(json.dumps(result, indent = 2))
    return 0 if all(r["ok"] for r in rows) and result.get("wrong_token_refused") else 1


if __name__ == "__main__":
    sys.exit(main())
