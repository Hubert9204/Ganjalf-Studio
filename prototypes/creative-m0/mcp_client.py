"""Minimal MCP stdio client used by the M0 feasibility tests.

It starts a server command, does the MCP handshake and calls tools.
No third-party dependencies, so it runs inside Ganjalf's sandbox too.
"""

import json
import subprocess
import sys
import time


class McpClient:
    def __init__(
        self,
        argv,
        env = None,
        cwd = None,
        log = None,
        spawn = None,
        **popen_kwargs,
    ):
        popen = spawn or subprocess.Popen
        self.proc = popen(
            argv,
            stdin = subprocess.PIPE,
            stdout = subprocess.PIPE,
            stderr = log or subprocess.DEVNULL,
            env = env,
            cwd = cwd,
            text = True,
            bufsize = 1,
            **popen_kwargs,
        )
        self.next_id = 0
        self.request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "ganjalf-m0", "version": "0"},
            },
        )
        self.notify("notifications/initialized", {})

    def notify(self, method, params):
        self.proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"
        )
        self.proc.stdin.flush()

    def request(
        self,
        method,
        params,
        timeout = 600,
    ):
        self.next_id += 1
        rid = self.next_id
        self.proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n"
        )
        self.proc.stdin.flush()
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"server closed while waiting for {method}")
            msg = json.loads(line)
            if msg.get("id") == rid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg["result"]
        raise TimeoutError(method)

    def tools(self):
        return self.request("tools/list", {})["tools"]

    def call(
        self,
        name,
        arguments,
        timeout = 600,
        image_path = None,
    ):
        result = self.request("tools/call", {"name": name, "arguments": arguments}, timeout)
        if image_path:
            import base64
            for c in result.get("content", []):
                if c.get("type") == "image":
                    with open(image_path, "wb") as f:
                        f.write(base64.b64decode(c["data"]))
                    break
        texts = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
        body = "\n".join(texts)
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = body
        if result.get("isError"):
            raise RuntimeError(f"{name} failed: {body[:500]}")
        return parsed

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout = 20)
        except Exception:
            self.proc.kill()


if __name__ == "__main__":
    client = McpClient(sys.argv[1:])
    for tool in client.tools():
        print(tool["name"], "-", (tool.get("description") or "").split("\n")[0][:110])
    client.close()
