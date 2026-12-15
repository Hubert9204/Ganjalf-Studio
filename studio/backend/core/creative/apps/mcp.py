# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a minimal MCP client over the stdin and stdout of an app started in the sandbox (launch.py).

The app speaks MCP on stdio; this side writes one JSON-RPC request per line and reads the reply with the
same id. Images (a rendered frame) come back as base64 and are handed to the caller as bytes.
"""

from __future__ import annotations

import base64
import json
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
                ready, _, _ = select.select([self.proc.stdout], [], [], min(left, 1.0))
                if not ready:
                    if self.proc.poll() is not None:
                        raise McpError(self._ended())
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
