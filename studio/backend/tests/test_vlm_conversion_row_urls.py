# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Row image URLs decoded through datasets go through the SSRF guard, never to private addresses."""

import io
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from datasets import Dataset
from PIL import Image

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from utils.datasets import remote_images  # noqa: E402,F401 -- installs the guarded image decode


def _png() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(out, format = "PNG")
    return out.getvalue()


@pytest.fixture
def loopback_server():
    hits = []
    body = _png()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", hits
    server.shutdown()
    server.server_close()


def _typed_image_dataset(url):
    from datasets import Image as ImageFeature
    ds = Dataset.from_dict({"image": [url], "text": ["a red square"]})
    return ds.cast_column("image", ImageFeature())


def _recording_fetch(monkeypatch, body = None):
    from core.inference import tools

    calls = []

    def fake_fetch(url, **kwargs):
        calls.append(url)
        if body is None:
            return "Blocked: refusing to fetch non-public address 10.0.0.1.", b"", ""
        return None, body, "image/png"

    monkeypatch.setattr(tools, "_fetch_url_raw", fake_fetch)
    return calls


def test_nested_and_streamed_image_features_are_guarded(loopback_server):
    from datasets import Image as ImageFeature
    from datasets import Sequence

    base, hits = loopback_server
    nested = Dataset.from_dict({"images": [[f"{base}/n.png"]]}).cast_column(
        "images", Sequence(ImageFeature())
    )
    with pytest.raises(OSError):
        nested[0]
    with pytest.raises(OSError):
        next(iter(_typed_image_dataset(f"{base}/s.png").to_iterable_dataset()))
    assert hits == []


def test_guarded_decode_is_installed_once():
    from datasets.features import image as hf_image

    from utils.datasets import remote_images

    before = hf_image.Image.decode_example
    remote_images.install_guarded_image_decode()
    assert hf_image.Image.decode_example is before
    assert getattr(before, "_unsloth_guarded", False)


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co.attacker.example/a.png",
        "https://huggingface.co@attacker.example/a.png",
    ],
)
def test_lookalike_hub_hosts_still_go_through_the_guard(monkeypatch, url):
    calls = _recording_fetch(monkeypatch)
    with pytest.raises(OSError):
        _typed_image_dataset(url)[0]
    assert calls == [url]


@pytest.mark.parametrize(
    "url", ["ftp://127.0.0.1/a.png", "sftp://10.0.0.1/a.png", "smb://host/share/a.png"]
)
def test_other_remote_schemes_are_refused_before_fsspec(monkeypatch, url):
    import fsspec

    def no_open(*args, **kwargs):
        raise AssertionError("refused scheme reached fsspec")

    monkeypatch.setattr(fsspec, "open", no_open)
    with pytest.raises(OSError, match = "unsupported scheme"):
        _typed_image_dataset(url)[0]


def _decode_without_io(monkeypatch, path):
    """Decode one bytes-less cell; any open that slips past the guard raises AssertionError."""
    from datasets import Image as ImageFeature
    from datasets.features import image as hf_image

    def no_open(*args, **kwargs):
        raise AssertionError(f"reached fsspec / PIL with {args[:1]}")

    monkeypatch.setattr(hf_image, "xopen", no_open)
    import PIL.Image

    monkeypatch.setattr(PIL.Image, "open", no_open)
    return ImageFeature().decode_example({"path": path, "bytes": None})


@pytest.mark.parametrize(
    "path",
    [
        "ftp://10.0.0.5/image.png::/tmp/x",
        "zip://a.png::ftp://10.0.0.5/x.zip",
        "zip://a.png::smb://host/share/x.zip",
    ],
)
def test_every_chained_hop_is_checked(monkeypatch, path):
    with pytest.raises(OSError, match = "unsupported scheme"):
        _decode_without_io(monkeypatch, path)


@pytest.mark.parametrize(
    "path",
    ["https://attacker.example/x.zip::/tmp/x", "zip://a.png::https://attacker.example/x.zip"],
)
def test_chained_non_hub_urls_are_refused(monkeypatch, path):
    calls = _recording_fetch(monkeypatch, _png())
    with pytest.raises(OSError, match = "remote archive"):
        _decode_without_io(monkeypatch, path)
    assert calls == []


@pytest.mark.parametrize(
    "path",
    [
        "\\\\attacker\\share\\a.png",
        "//attacker/share/a.png",
        "file:////attacker/share/a.png",
        "file://attacker/share/a.png",
        "\\\\?\\UNC\\attacker\\share\\a.png",
        "zip://a.png::\\\\attacker\\share\\x.zip",
    ],
)
def test_network_share_paths_are_refused(monkeypatch, path):
    from utils.datasets import remote_images
    monkeypatch.setattr(remote_images, "_WINDOWS", True)
    with pytest.raises(OSError, match = "network share"):
        _decode_without_io(monkeypatch, path)


@pytest.mark.parametrize(
    "path",
    [
        "/data/images/a.png",
        "C:\\data\\a.png",
        "file:///data/a.png",
        "file://localhost/data/a.png",
        "zip://a.png::https://huggingface.co/datasets/o/r/resolve/main/a.zip",
        "gzip://a.png::hf://datasets/o/r/a.png.gz",
    ],
)
def test_local_and_hub_paths_still_reach_datasets(monkeypatch, path):
    with pytest.raises(AssertionError, match = "reached"):
        _decode_without_io(monkeypatch, path)


def test_guard_applies_when_datasets_loads_after_this_module():
    """Startup imports this module without datasets; the guard must still land on first use."""
    import subprocess
    import sys
    from pathlib import Path

    snippet = (
        "import sys\n"
        "import utils.datasets.remote_images\n"
        "assert 'datasets' not in sys.modules, 'importing remote_images loaded datasets'\n"
        "from datasets.features import image\n"
        "assert getattr(image.Image.decode_example, '_unsloth_guarded', False)\n"
        "print('GUARDED_LAZILY')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd = Path(__file__).resolve().parents[1],
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "GUARDED_LAZILY" in result.stdout


@pytest.mark.parametrize(
    "path",
    [
        "\\\\wsl$\\Ubuntu\\home\\u\\a.png",
        "\\\\wsl.localhost\\Ubuntu\\home\\u\\a.png",
        "file://wsl.localhost/Ubuntu/home/u/a.png",
        "\\\\?\\C:\\data\\a.png",
    ],
)
def test_wsl_and_drive_paths_are_local_on_windows(monkeypatch, path):
    from utils.datasets import remote_images
    monkeypatch.setattr(remote_images, "_WINDOWS", True)
    with pytest.raises(AssertionError, match = "reached"):
        _decode_without_io(monkeypatch, path)


def test_double_slash_paths_are_ordinary_paths_off_windows(monkeypatch):
    from utils.datasets import remote_images
    monkeypatch.setattr(remote_images, "_WINDOWS", False)
    with pytest.raises(AssertionError, match = "reached"):
        _decode_without_io(monkeypatch, "//data/images/a.png")


def test_refusals_name_the_opt_in(monkeypatch):
    with pytest.raises(OSError, match = "UNSLOTH_ALLOW_PRIVATE_URL_FETCH=1"):
        _decode_without_io(monkeypatch, "zip://a.png::https://attacker.example/x.zip")


def _single_user(monkeypatch, single = True):
    from auth import policy
    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: not single)


def test_opted_in_requests_are_quoted_idna_encoded_and_time_bounded(monkeypatch):
    import urllib.request

    from utils.datasets.remote_images import open_opted_in_url

    seen = []

    def fake_urlopen(request, timeout):
        seen.append((request.full_url, request.get_method(), timeout))
        raise OSError("stop")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    for kwargs in ({}, {"method": "HEAD", "timeout": 3}):
        with pytest.raises(OSError, match = "stop"):
            open_opted_in_url("https://u@例子.测试:8443/my images/a.png", **kwargs)
    assert seen == [
        ("https://u@xn--fsqu00a.xn--0zwm56d:8443/my%20images/a.png", "GET", 30),
        ("https://u@xn--fsqu00a.xn--0zwm56d:8443/my%20images/a.png", "HEAD", 3),
    ]


def test_unencoded_spaces_are_quoted_before_the_guard(monkeypatch):
    calls = _recording_fetch(monkeypatch, _png())
    _typed_image_dataset("https://example.com/my images/a b.png")[0]
    assert calls == ["https://example.com/my%20images/a%20b.png"]


def test_the_opt_in_is_ignored_once_managed_accounts_exist(monkeypatch, loopback_server):
    # A managed account's row must not reach the owner's LAN through the owner's opt-in.
    base, hits = loopback_server
    monkeypatch.setenv("UNSLOTH_ALLOW_PRIVATE_URL_FETCH", "1")
    _single_user(monkeypatch, single = False)
    with pytest.raises(OSError):
        _typed_image_dataset(f"{base}/typed.png")[0]
    assert hits == []


def test_an_internationalized_host_is_not_percent_encoded():
    from utils.datasets.remote_images import guard_url
    assert guard_url("https://例子.测试/my images/a.png") == "https://例子.测试/my%20images/a.png"
    assert (
        guard_url("https://example.com/a.png?x[]=1&b=c d")
        == "https://example.com/a.png?x[]=1&b=c%20d"
    )


def test_only_private_refusals_suggest_the_opt_in(monkeypatch):
    from core.inference import tools
    from utils.datasets.remote_images import fetch_untrusted_image_bytes
    for error, hinted in (
        ("Blocked: refusing to fetch non-public address 10.0.0.1.", True),
        ("Failed to fetch URL: HTTP 404", False),
    ):
        monkeypatch.setattr(
            tools, "_fetch_url_raw", lambda url, error = error, **kwargs: (error, b"", "")
        )
        with pytest.raises(OSError) as refused:
            fetch_untrusted_image_bytes("https://example.com/a.png")
        assert ("UNSLOTH_ALLOW_PRIVATE_URL_FETCH" in str(refused.value)) is hinted
