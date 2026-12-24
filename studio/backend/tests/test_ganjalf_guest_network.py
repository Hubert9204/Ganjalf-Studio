# SPDX-License-Identifier: AGPL-3.0-only
"""The tools of a managed account reach the internet through Ganjalf's proxy and nothing on this computer or its
network: a program compiled in the guest's terminal reached the router and every local service."""

from __future__ import annotations

import http.server
import json
import os
import re
import socket
import subprocess
import sys
import threading

import pytest

from core.inference import sandbox_egress, tool_confinement
from utils.account_context import AccountContext, run_as

GUEST = AccountContext("guest-net", "guest")

PROBE = r"""
import json, os, socket, sys, urllib.request
port, service = int(sys.argv[1]), int(sys.argv[2])
def attempt(name, step):
    try:
        out[name] = step() or "reached"
    except Exception as error:
        out[name] = type(error).__name__
out = {}
def tcp(where, family = socket.AF_INET, proto = 0):
    s = socket.socket(family, socket.SOCK_STREAM, proto); s.settimeout(3); s.connect(where)
def fast_open():
    s = socket.socket(); s.settimeout(3); s.sendto(b"x", 0x20000000, ("127.0.0.1", service))
def udp():
    socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("127.0.0.1", service))
def web(url):
    with urllib.request.build_opener(urllib.request.ProxyHandler({"http": f"http://127.0.0.1:{port}"})).open(url, timeout = 5) as r:
        return r.read().decode()
attempt("proxy", lambda: tcp(("127.0.0.1", port)))
attempt("service", lambda: tcp(("127.0.0.1", service)))
attempt("service_v6", lambda: tcp(("::1", service), socket.AF_INET6))
attempt("mptcp", lambda: tcp(("127.0.0.1", service), proto = 262))
attempt("fast_open", fast_open)
attempt("udp", udp)
attempt("raw", lambda: socket.socket(socket.AF_INET, socket.SOCK_RAW, 1) and None)
attempt("vsock", lambda: socket.socket(40, socket.SOCK_STREAM) and None)
attempt("unix", lambda: socket.socket(socket.AF_UNIX) and None)
attempt("listen", lambda: socket.socket().bind(("127.0.0.1", 0)))
attempt("netlink", lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0) and None)
attempt("pair", lambda: socket.socketpair() and None)
attempt("through_proxy", lambda: web(f"http://127.0.0.1:{service}/"))
attempt("through_proxy_lan", lambda: web("http://192.168.1.1/"))
print(json.dumps(out))
"""


@pytest.fixture
def service():
    """What another program of this computer answers."""

    class Answer(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"private")

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    yield server.server_address[1]
    server.shutdown()


@pytest.mark.skipif(sys.platform != "linux", reason = "Landlock")
def test_a_guests_program_reaches_only_the_proxy(service, tmp_path):
    if tool_confinement.landlock_abi() < tool_confinement._MIN_LANDLOCK_ABI:
        pytest.skip("this kernel refuses managed tools altogether")

    def run():
        confinement = tool_confinement.account_confinement(str(tmp_path))
        port = sandbox_egress.guest_proxy_port()
        assert dict(confinement.env)["https_proxy"] == f"http://127.0.0.1:{port}"
        done = subprocess.run(
            [sys.executable, "-c", PROBE, str(port), str(service)],
            preexec_fn = confinement.preexec,
            env = {"PATH": os.environ.get("PATH", "")},  # no no_proxy of this machine
            capture_output = True,
            text = True,
            encoding = "utf-8",
            timeout = 60,
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    out = run_as(GUEST, run)
    assert {name for name, result in out.items() if result == "reached"} == {
        "proxy",
        "netlink",
        "pair",
    }
    # The proxy is open to it, and refuses the same places.
    assert out["through_proxy"] == out["through_proxy_lan"] == "HTTPError"


@pytest.mark.parametrize(
    ("address", "local"),
    [
        ("192.168.1.1", True),
        ("10.0.0.5", True),
        ("172.16.3.4", True),
        ("100.64.1.2", True),  # Tailscale and carrier NAT
        ("fd00::1", True),
        ("::ffff:192.168.1.1", True),
        ("64:ff9b::c0a8:101", True),
        ("1.1.1.1", False),
        ("2606:4700:4700::1111", False),
        ("64:ff9b::101:101", False),
    ],
)
def test_what_counts_as_the_local_network(monkeypatch, address, local):
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **k: [(family, socket.SOCK_STREAM, 6, "", (address, 443))]
    )
    if local:
        with pytest.raises(sandbox_egress.EgressRefused):
            sandbox_egress.resolve_allowed("name.example", 443, internet_only = True)
    else:
        assert sandbox_egress.resolve_allowed("name.example", 443, internet_only = True)
    if address == "192.168.1.1":
        # The owner's own downloads still reach a mirror at home.
        assert sandbox_egress.resolve_allowed("nas.home", 443)


def test_the_macos_profile_leaves_a_guest_only_the_proxy():
    paths = dict(read_roots = [], hidden_roots = [], writable_roots = [])
    guest = tool_confinement.macos_profile(**paths, proxy_port = 4321)
    assert '(allow network-outbound (remote ip "localhost:4321"))' in guest
    assert 'remote ip "*:*"' not in guest and "network-inbound" not in guest


def test_check_page_opens_no_local_service_for_a_guest(service, tmp_path, monkeypatch):
    """The page is opened by the server, outside the guest's sandbox: it read a local service aloud."""
    from core.inference import browser_agent, page_check

    pytest.importorskip("playwright")
    if not page_check.check_page_available():
        pytest.skip("no browser here")
    # The port of the test's server can fall where Ganjalf's own are.
    monkeypatch.setattr(browser_agent, "_studio_port_problem", lambda url: None)
    (tmp_path / "index.html").write_text(
        f"""<p id=said>-</p><iframe src="http://127.0.0.1:{service}/"></iframe><script>
        const say = (text) => document.getElementById("said").textContent += text;
        fetch("http://localhost:{service}/").then(() => say("FETCHED"), () => say("fetch refused"));
        const socket = new WebSocket("ws://127.0.0.1:{service}/");
        socket.onclose = (event) => say(" socket " + event.code);
        </script>""",
        encoding = "utf-8",
    )

    def look(path):
        return str(page_check.check_page({"path": path, "wait_seconds": 1}, str(tmp_path)))

    assert "private" in look(f"http://127.0.0.1:{service}/")  # the owner's own server
    direct = run_as(GUEST, look, f"http://127.0.0.1:{service}/")
    assert direct.startswith("Error") and "private" not in direct
    page = run_as(GUEST, look, "index.html")
    # A recent Chromium refuses these by itself (1006); an older one leaves it to Ganjalf (1008).
    assert "fetch refused" in page and re.search("socket 100[68]", page)
    said = page.split("Visible text:")[1].split("</untrusted")[0]
    assert "private" not in said and "FETCHED" not in said
