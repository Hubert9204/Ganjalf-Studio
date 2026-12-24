# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a minimal MCP client over the stdin and stdout of an app started in the sandbox (launch.py).

The app speaks MCP on stdio; this side writes one JSON-RPC request per line and reads the reply with the
same id. Images (a rendered frame) come back as base64 and are handed to the caller as bytes.
"""

from __future__ import annotations

import base64
import json
import os
import select
import threading
import time
from typing import Any, Optional

from .launch import Launched


class McpError(RuntimeError):
    pass


class Session:
    def __init__(
        self,
        launched: Launched,
        *,
        timeout: float = 60.0,
    ) -> None:
        self.launched = launched
        self.proc = launched.proc
        self.next_id = 0
        self._unread = bytearray()
        self._looked = 0  # how much of it is known to hold no end of line
        self.lock = threading.Lock()
        self.stderr: list[str] = []
        threading.Thread(target = self._drain, daemon = True).start()
        self.request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "ganjalf", "version": "1"},
            },
            timeout,
        )
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})

    def _drain(self) -> None:
        for line in iter(self.proc.stderr.readline, b""):
            if len(self.stderr) < 400:
                self.stderr.append(line.decode("utf-8", "replace").rstrip())

    def _send(self, message: dict) -> None:
        self.proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def _readline(self, deadline: float) -> bytes:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise McpError("the app did not answer in time")
            if hasattr(select, "poll") and hasattr(self.proc.stdout, "fileno"):
                # Read past Python's own buffer: two lines that came together would leave the second in
                # it, where poll cannot see it, and the wait would last until the deadline.
                end = self._unread.find(b"\n", self._looked)
                if end >= 0:
                    line = bytes(self._unread[:end])
                    del self._unread[: end + 1]
                    self._looked = 0
                    return line
                self._looked = len(self._unread)
                fd = self.proc.stdout.fileno()
                waiting = select.poll()
                waiting.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
                if not waiting.poll(min(left, 1.0) * 1000):
                    if self.proc.poll() is not None:
                        raise McpError(self._ended())
                    continue
                more = os.read(fd, 1 << 16)
                if not more:
                    raise McpError(self._ended())
                self._unread += more
                continue
            line = self.proc.stdout.readline()
            if not line:
                raise McpError(self._ended())
            return line

    def _ended(self) -> str:
        tail = " / ".join(self.stderr[-5:])
        return f"the app ended (exit {self.proc.poll()})" + (f": {tail}" if tail else "")

    def request(
        self,
        method: str,
        params: dict,
        timeout: float = 600.0,
    ) -> dict:
        with self.lock:
            self.next_id += 1
            rid = self.next_id
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            deadline = time.monotonic() + timeout
            while True:
                try:
                    message = json.loads(self._readline(deadline))
                except ValueError:
                    continue
                if message.get("id") != rid:
                    continue
                if "error" in message:
                    raise McpError(f"{method}: {message['error'].get('message', message['error'])}")
                return message.get("result") or {}

    def call(
        self,
        tool: str,
        arguments: dict,
        timeout: float = 600.0,
    ) -> tuple[Any, list[bytes]]:
        """(parsed text result, images). McpError when the tool reports an error."""
        result = self.request("tools/call", {"name": tool, "arguments": arguments}, timeout)
        texts, images = [], []
        for part in result.get("content") or []:
            if part.get("type") == "text":
                texts.append(part.get("text") or "")
            elif part.get("type") == "image" and part.get("data"):
                images.append(base64.b64decode(part["data"]))
        body = "\n".join(texts)
        if result.get("isError"):
            raise McpError(body[:600] or f"{tool} failed")
        try:
            parsed: Any = json.loads(body) if body else None
        except ValueError:
            parsed = body
        return parsed, images

    def tools(self) -> list[str]:
        return [tool.get("name") for tool in self.request("tools/list", {}, 60).get("tools") or []]

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        self.launched.close()


def stderr_tail(session: Optional[Session]) -> str:
    return " / ".join(session.stderr[-5:]) if session else ""
