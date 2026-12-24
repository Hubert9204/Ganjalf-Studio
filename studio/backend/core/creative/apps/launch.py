# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: every creative app process starts in the OS sandbox, as an agent's terminal does.

Through ``os_sandbox.prepare_tool_launch`` in ``required`` mode, never a plain subprocess and never the
MCP stdio path (which runs outside the sandbox): the project folder is the only writable one, its
originals read-only (core/creative/protect.py), the app's own folder read-only, and the GPU's devices
present only when the user granted the GPU to this app. No sandbox on this host: the app does not start.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Optional

APP_ENV_DIR = ".ganjalf/apps"


@dataclass
class Launched:
    proc: subprocess.Popen
    prepared: object
    gpu: bool
    limitations: tuple[str, ...]

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout = 10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
        finally:
            try:
                self.prepared.cleanup()
            except Exception:  # noqa: BLE001 - cleanup is best effort
                pass


def _env(
    workdir: str,
    app: str,
    extra: Optional[dict] = None,
) -> dict[str, str]:
    """A small environment: the app's settings and caches live in the project, under .ganjalf/apps/<app>."""
    state = os.path.join(workdir, *APP_ENV_DIR.split("/"), app)
    for sub in ("config", "data", "cache"):
        os.makedirs(os.path.join(state, sub), exist_ok = True)
    env = {
        "PATH": os.pathsep.join(
            p for p in ("/usr/local/bin", "/usr/bin", "/bin") if os.path.isdir(p)
        )
        or os.environ.get("PATH", ""),
        "LANG": "C.UTF-8",
        "XDG_CONFIG_HOME": os.path.join(state, "config"),
        "XDG_DATA_HOME": os.path.join(state, "data"),
        "XDG_CACHE_HOME": os.path.join(state, "cache"),
    }
    if os.name == "nt":
        for name in ("SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "TEMP", "TMP"):
            if os.environ.get(name):
                env[name] = os.environ[name]
    env.update(extra or {})
    return env


def start(
    argv: list[str],
    workdir: str,
    *,
    app: str,
    read_only: tuple[str, ...] = (),
    gpu: bool = False,
    timeout: Optional[int] = None,
    pipes: bool = True,
    offline: bool = False,
) -> Launched:
    """Start ``argv`` in the sandbox. Raises os_sandbox.SandboxUnavailableError where none can run."""
    from core.inference import os_sandbox, tools

    plan = os_sandbox.ToolLaunchPlan(
        argv = tuple(argv),
        workdir = workdir,
        env = _env(workdir, app),
        requested_mode = "required",
        timeout_seconds = timeout,
        read_only_paths = tuple(read_only),
        gpu = gpu,
        offline = offline,
    )
    prepared = os_sandbox.prepare_tool_launch(plan)
    if offline and not prepared.offline:
        prepared.cleanup()
        raise os_sandbox.SandboxUnavailableError(
            "this app runs only without a network, which this sandbox cannot provide"
        )
    kwargs: dict = {}
    if pipes:
        kwargs.update(stdin = subprocess.PIPE, stdout = subprocess.PIPE, stderr = subprocess.PIPE)
    proc = os_sandbox.spawn_prepared_launch(
        prepared, **tools._apply_prepared_launch(prepared, kwargs)
    )
    return Launched(proc, prepared, gpu, tuple(getattr(prepared, "launch_limitations", ()) or ()))


def run(
    argv: list[str],
    workdir: str,
    *,
    app: str,
    read_only: tuple[str, ...] = (),
    gpu: bool = False,
    timeout: int = 600,
) -> tuple[int, str, str]:
    """Run to the end in the sandbox: (exit code, stdout, stderr). Exit 124 when it ran too long."""
    launched = start(argv, workdir, app = app, read_only = read_only, gpu = gpu, timeout = timeout)
    try:
        out, err = launched.proc.communicate(timeout = timeout)
        return (
            launched.proc.returncode,
            out.decode("utf-8", "replace"),
            err.decode("utf-8", "replace"),
        )
    except subprocess.TimeoutExpired:
        launched.proc.kill()
        try:
            out, err = launched.proc.communicate(timeout = 10)
        except subprocess.TimeoutExpired:  # what it had started still holds its output open
            out, err = b"", b""
        return 124, out.decode("utf-8", "replace"), err.decode("utf-8", "replace") + "\n(timed out)"
    finally:
        launched.close()
