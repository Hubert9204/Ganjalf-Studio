# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Kernel fast paths (causal-conv1d, FLA/TileLang guards) for models that need them at load time,
such as the System One Clef runtime. Moved unchanged out of the removed training worker."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess as _sp
import sys
import time
from typing import Any, Callable

from loggers import get_logger
from utils.child_stdio import utf8_child_env
from utils.kernel_install import (
    CAUSAL_CONV1D,
    PinnedKernel,
    hipcc_gcc_install_dir,
    install_prebuilt,
    source_build_command,
    source_build_run_kwargs,
    uninstall_command,
)
from utils.ssm_runtime import model_wants_causal_conv1d as _model_wants_causal_conv1d
from utils.wheel_utils import (
    direct_wheel_url,
    install_wheel,
    is_windows_wheel_env,
    pinned_source_build_supported,
    probe_torch_wheel_env,
    url_exists,
)

logger = get_logger(__name__)


def _package_installs_offline() -> bool:
    # UV_OFFLINE too: uv would refuse the index and install_wheel's pip fallback would not.
    try:
        from utils.utils import package_installs_offline
        return package_installs_offline()
    except Exception:
        return os.environ.get("UV_OFFLINE", "").strip().lower() in {
            "1",
            "true",
            "t",
            "yes",
            "y",
            "on",
        }


def _model_offline_mode_enabled() -> bool:
    try:
        from utils.utils import hf_env_offline
        return hf_env_offline()
    except Exception:
        pass
    return any(
        str(os.environ.get(name, "")).strip().lower() in {"1", "true", "yes", "on"}
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


_FAST_PATH_HOOKS_SKIP_ENV = "UNSLOTH_STUDIO_SKIP_FAST_PATH_HOOKS"


_hipcc_gcc_install_dir = hipcc_gcc_install_dir


def _is_importable(import_name: str) -> bool:
    # Invalidate finder caches so a package installed earlier in this process is seen.
    importlib.invalidate_caches()
    try:
        __import__(import_name)
        return True
    except Exception as exc:
        # Wrong-arch wheels raise OSError/RuntimeError, not ImportError.
        logger.debug("%s is not importable (%s: %s)", import_name, type(exc).__name__, exc)
        return False


# Kept in step with install_python_stack._FLASH_ATTN_IMPORT_PROBE_TIMEOUT.
_IMPORT_PROBE_TIMEOUT = 300


def _is_importable_isolated(import_name: str) -> bool:
    """Probe the import in a child: a wrong-arch wheel can abort or segfault, killing this worker."""
    return _import_probe_isolated(
        import_name, "import importlib, sys; importlib.import_module(sys.argv[1])"
    )


def _extension_importable_isolated(extension: str) -> bool:
    """_is_importable_isolated for a bare torch extension (selective_scan_cuda), which needs
    torch's libraries loaded first."""
    return _import_probe_isolated(
        extension, "import torch, importlib, sys; importlib.import_module(sys.argv[1])"
    )


def _import_probe_isolated(import_name: str, code: str) -> bool:
    try:
        result = _sp.run(
            [sys.executable, "-c", code, import_name],
            stdout = _sp.DEVNULL,
            stderr = _sp.DEVNULL,
            timeout = _IMPORT_PROBE_TIMEOUT,
            # No env override: the probe must see what the real in-process import will.
        )
    except (OSError, _sp.TimeoutExpired) as exc:
        logger.debug("%s import probe did not complete (%s)", import_name, exc)
        return False
    if result.returncode != 0:
        logger.debug("%s import probe exited %s", import_name, result.returncode)
    return result.returncode == 0


def _uninstall_package(pypi_name: str, display_name: str) -> bool:
    """Remove a distribution. True iff it is gone afterwards."""
    result = _sp.run(
        uninstall_command(pypi_name, use_uv = bool(shutil.which("uv"))),
        stdout = _sp.PIPE,
        stderr = _sp.STDOUT,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        env = utf8_child_env(),
    )
    if result.returncode != 0:
        logger.warning("Could not remove the rejected %s install:\n%s", display_name, result.stdout)
        return False
    return True


def _distribution_present(pypi_name: str) -> bool:
    """Metadata alone decides: leftover metadata makes unsloth import a native module that may abort."""
    importlib.invalidate_caches()
    try:
        importlib.metadata.distribution(pypi_name)
        return True
    except Exception:
        return False


def _reject_install(event_queue: Any, pypi_name: str, display_name: str, reason: str) -> None:
    """A rejected install left in place is still imported by the metadata gate, so remove it."""
    if not _distribution_present(pypi_name):
        return
    logger.warning("%s %s", display_name, reason)
    if _uninstall_package(pypi_name, display_name):
        _send_status(event_queue, f"{display_name} is not usable on this GPU; removed it")
    else:
        _send_status(
            event_queue,
            f"{display_name} is not usable on this GPU and could not be removed; "
            f"uninstall {pypi_name} manually before training",
        )


def _install_package_wheel_first(
    *,
    event_queue: Any,
    import_name: str,
    display_name: str,
    pypi_name: str,
    required: bool = False,
    extension: str | None = None,
    **kwargs: Any,
) -> bool:
    """Install a wheel-first fast-path package; any unsuccessful exit discards what it left; offline
    changes nothing; with extension, an extension-free copy is replaced, not accepted."""
    from utils.ssm_runtime import _unblock_import, forget_imported_modules

    _unblock_import(import_name)  # an earlier in-process block; this call probes afresh

    def kernel_usable() -> bool:
        return _is_importable(import_name) and (extension is None or _is_importable(extension))

    if kernel_usable():
        logger.info("%s already installed", display_name)
        return True

    def drop_extension_free_copy() -> None:
        # CUDA route cannot keep an extension-free mamba_ssm (transformers takes its fast path and
        # fails); removal is allowed offline and runs under the same per-env lock as installs.
        if extension is None or not _is_importable(import_name):
            return
        from utils.kernel_install import OPTIONAL_KERNEL_LOCK_WAIT, kernel_install_lock
        with kernel_install_lock(import_name, wait_seconds = OPTIONAL_KERNEL_LOCK_WAIT) as held:
            if not _is_importable(import_name) or _is_importable(extension):
                return
            if not held:
                # Cannot uninstall without the lock: hide it from this process instead.
                from utils.ssm_runtime import block_import, refresh_transformers_kernel_gates

                logger.info(
                    "Hiding the extension-free %s from this run: its install lock is busy",
                    display_name,
                )
                block_import(import_name, extension)
                refresh_transformers_kernel_gates(removed = True)
                return
            logger.info(
                "Removing the extension-free %s: this run needs its CUDA kernels", display_name
            )
            _uninstall_package(pypi_name, display_name)
            forget_imported_modules(import_name, extension)
            if _is_importable(import_name) and not _is_importable(extension):
                # Uninstall failed (read-only env, locked files): hide it from this process.
                from utils.ssm_runtime import block_import, refresh_transformers_kernel_gates
                block_import(import_name, extension)
                refresh_transformers_kernel_gates(removed = True)

    if _model_offline_mode_enabled() or _package_installs_offline():
        logger.info("Skipping %s installation while offline", display_name)
        drop_extension_free_copy()
        return False

    # The runtime's failed-attempt memo (same key): the eager install and the fast-path hook, or a
    # chat load in the same process, never repeat a failed (possibly half-hour) build.
    from utils.ssm_runtime import _FAILED_INSTALLS, _failure_key

    failure_key = _failure_key(import_name, kwargs.get("wheel_url_builder"))
    if failure_key in _FAILED_INSTALLS:
        logger.info("%s already failed to install in this process; not retrying", display_name)
        drop_extension_free_copy()
        return False

    from utils.kernel_install import (
        KERNEL_LOCK_WAIT,
        OPTIONAL_KERNEL_LOCK_WAIT,
        kernel_install_lock,
    )

    # One install per package and env across workers: precheck, install, verify and cleanup are one
    # transaction; an optional acceleration does not hold a run for a peer's build.
    with kernel_install_lock(
        import_name,
        on_wait = lambda: _send_status(
            event_queue, f"Waiting for another process installing {display_name}..."
        ),
        wait_seconds = KERNEL_LOCK_WAIT if required else OPTIONAL_KERNEL_LOCK_WAIT,
    ) as held:
        if not held:
            _send_status(
                event_queue,
                f"Could not take the {display_name} install lock (another process is installing "
                "it, or the lock is unavailable); continuing without it",
            )
            if (
                extension is not None
                and _is_importable(import_name)
                and not _is_importable(extension)
            ):
                # Not ours to uninstall without the lock, but this run must not use it: hidden from
                # this process, transformers takes its torch path instead of selective_scan_fn.
                from utils.ssm_runtime import block_import, refresh_transformers_kernel_gates
                block_import(import_name, extension)
                refresh_transformers_kernel_gates(removed = True)
            return False
        if kernel_usable():
            logger.info("%s installed by another process", display_name)
            if extension is not None:
                forget_imported_modules(import_name, extension)
            return True
        # Importable but without the compiled module: the extension-free wheel, replaced here.
        replacing = extension is not None and _is_importable(import_name)
        if replacing:
            _send_status(
                event_queue, f"Replacing the extension-free {display_name} with its CUDA kernels..."
            )
        installed = False
        try:
            installed = _attempt_package_install(
                event_queue = event_queue,
                import_name = import_name,
                display_name = display_name,
                pypi_name = pypi_name,
                extension = extension,
                replacing = replacing,
                **kwargs,
            )
            return installed
        finally:
            if replacing:
                # The process imported the extension-free copy: the next import must load what is
                # installed now (or nothing, after a failed replacement removes it).
                forget_imported_modules(import_name, extension)
            if not installed:
                _FAILED_INSTALLS.add(failure_key)
                _reject_install(event_queue, pypi_name, display_name, "will not import")
                if extension is not None and _is_importable(import_name):
                    # The extension-free copy could not be removed: hide it from this process.
                    from utils.ssm_runtime import block_import, refresh_transformers_kernel_gates
                    block_import(import_name, extension)
                    refresh_transformers_kernel_gates(removed = True)


def _attempt_package_install(
    *,
    event_queue: Any,
    import_name: str,
    display_name: str,
    pypi_name: str,
    pypi_version: str | None = None,
    filename_prefix: str | None = None,
    release_tag: str | None = None,
    release_base_url: str | None = None,
    wheel_url_builder: Callable[[dict[str, str] | None], str | None] | None = None,
    pypi_spec: str | None = None,
    pypi_status_message: str | None = None,
    allow_source_build: bool = True,
    extension: str | None = None,
    replacing: bool = False,
) -> bool:
    """The install itself. Call it through _install_package_wheel_first, never directly."""

    def _verify() -> bool:
        # Out of process: a bad wheel can take the worker down with it.
        if not _is_importable_isolated(import_name):
            return False
        return extension is None or _extension_importable_isolated(extension)

    # Set when a wheel installed but would not import; see the uninstall before the fallback.
    wheel_rejected = False

    env = probe_torch_wheel_env(timeout = 30, include_windows = True)
    if not env or not (env.get("cuda_version") or env.get("cuda_major") or env.get("hip_version")):
        # These are CUDA / ROCm extensions: CPU-only, XPU, MPS or an unreadable torch builds none.
        _send_status(
            event_queue, f"{display_name} needs a CUDA or ROCm build of torch; skipping it"
        )
        return False
    # Windows is wheel-only: a PyPI fallback there is a source build needing MSVC + the CUDA toolkit.
    wheel_only = sys.platform == "win32" or is_windows_wheel_env(env)
    if wheel_url_builder is not None:
        wheel_url = wheel_url_builder(env)
    else:
        wheel_url = direct_wheel_url(
            filename_prefix = filename_prefix,
            package_version = pypi_version,
            release_tag = release_tag,
            release_base_url = release_base_url,
            env = env,
        )

    wheel_available = url_exists(wheel_url) if wheel_url else False
    if wheel_url is None:
        logger.info("No compatible %s wheel candidate", display_name)
    elif wheel_available is not False:
        # Only a 404 proves nothing is published: an unanswered HEAD (a proxy refusing HEAD but
        # serving the download) still tries the wheel, and falls back only if that fails.
        if wheel_available is None:
            _send_status(
                event_queue,
                f"Could not check the {display_name} prebuilt wheel; trying to download it.",
            )
        _send_status(event_queue, f"Installing {display_name} for faster training...")
        outcome = install_prebuilt(
            wheel_url,
            install = install_wheel,
            verify = _verify,
            on_failed = lambda installer, result: logger.warning(
                "%s failed to install %s wheel:\n%s",
                installer,
                display_name,
                result.stdout,
            ),
            use_uv = bool(shutil.which("uv")),
            run = _sp.run,
            # Over the extension-free copy of the same version, which uv / pip would keep.
            **({"reinstall": True} if replacing else {}),
        )
        if outcome == "installed":
            logger.info("Installed prebuilt %s wheel successfully", display_name)
            return True
        if outcome == "rejected":
            logger.warning(
                "%s wheel installed but is not importable; %s",
                display_name,
                "removing it" if wheel_only or not allow_source_build else "falling back to PyPI",
            )
            wheel_rejected = True
    else:
        logger.info("No published %s wheel found: %s", display_name, wheel_url)

    if wheel_only:
        logger.info("%s: no usable prebuilt wheel for Windows; skipping", display_name)
        return False
    if not allow_source_build:
        _send_status(event_queue, f"No usable prebuilt {display_name} for this torch; skipping it")
        return False
    if pypi_version is not None and not pinned_source_build_supported(env):
        # The pinned causal-conv1d / mamba-ssm sources build at C++17 and torch 2.13+ needs
        # C++20: a certain failure after minutes of compiling.
        _send_status(
            event_queue,
            f"No prebuilt {display_name} for torch {env.get('torch_mm')}, and it cannot be built "
            "from source for it; skipping it",
        )
        return False

    is_hip = env and env.get("hip_version")
    if is_hip and not shutil.which("hipcc"):
        logger.error(
            "%s requires hipcc for source compilation on ROCm. "
            "Install the ROCm HIP SDK: https://rocm.docs.amd.com",
            display_name,
        )
        _send_status(
            event_queue,
            f"{display_name}: hipcc not found (ROCm HIP SDK required)",
        )
        return False

    if pypi_spec is None:
        pypi_spec = f"{pypi_name}=={pypi_version}"

    if pypi_status_message is None:
        if is_hip:
            pypi_status_message = (
                f"Compiling {display_name} from source for ROCm (this may take several minutes)..."
            )
        else:
            pypi_status_message = f"Installing {display_name} from PyPI for faster training..."

    if wheel_rejected or replacing:
        # Remove it rather than install over it (a broken wheel, or the extension-free copy being
        # replaced): pip/uv would report the broken distribution as already satisfying the
        # spec and do nothing. --force-reinstall is not the answer either, since both scope it to the whole resolved
        # transaction, which for flash-attn means torch and the running CUDA stack. A failure here is caught by the
        # _reject_install in the finally below, which is reached from every exit.
        _uninstall_package(pypi_name, display_name)

    _send_status(event_queue, pypi_status_message)

    plain_pypi_install = pypi_version is None
    if plain_pypi_install:
        if shutil.which("uv"):
            pypi_cmd = [
                "uv",
                "pip",
                "install",
                "--python",
                sys.executable,
                pypi_spec,
            ]
        else:
            pypi_cmd = [sys.executable, "-m", "pip", "install", pypi_spec]
    else:
        pypi_cmd = source_build_command(
            pypi_spec, use_uv = bool(shutil.which("uv")), is_hip = bool(is_hip), reinstall = False
        )

    _run_kwargs, _gcc_dir = source_build_run_kwargs(
        is_hip = bool(is_hip), gcc_install_dir = _hipcc_gcc_install_dir
    )
    if _gcc_dir is not None:
        logger.info(
            "HIP source build for %s: appended --gcc-install-dir=%s to HIPCC_COMPILE_FLAGS_APPEND",
            display_name,
            _gcc_dir,
        )

    from utils.kernel_install import run_process_tree

    try:
        # Bounded, and a timeout stops the compilers pip / uv started too.
        result = run_process_tree(pypi_cmd, run = _sp.run, **_run_kwargs)
    except _sp.TimeoutExpired:
        logger.error(
            "%s installation timed out after %ds",
            display_name,
            _run_kwargs.get("timeout"),
        )
        _send_status(
            event_queue,
            f"{display_name} installation timed out after {_run_kwargs.get('timeout')}s",
        )
        return False

    if result.returncode != 0:
        if is_hip:
            error_lines = (result.stdout or "").strip().splitlines()
            snippet = "\n".join(error_lines[-5:]) if error_lines else "(no output)"
            logger.error(
                "Failed to compile %s for ROCm:\n%s",
                display_name,
                result.stdout,
            )
            _send_status(
                event_queue,
                f"Failed to compile {display_name} for ROCm. "
                "Check that hipcc and ROCm development headers are installed.\n"
                f"{snippet}",
            )
        else:
            logger.error(
                "Failed to install %s from PyPI:\n%s",
                display_name,
                result.stdout,
            )
        return False

    # rc=0 is not proof again here: pip/uv exit 0 on "Requirement already satisfied" without installing anything.
    # Returning False is enough; the caller's finally discards it.
    if not _verify():
        logger.warning("%s installed from PyPI but will not import", display_name)
        return False

    if is_hip:
        logger.info("Compiled and installed %s from source for ROCm", display_name)
    else:
        logger.info("Installed %s from PyPI", display_name)
    return True


def _pinned_kernel_kwargs(kernel: PinnedKernel) -> dict[str, str]:
    """_install_package_wheel_first arguments for a pinned kernel release."""
    return {
        "import_name": kernel.import_name,
        "display_name": kernel.display_name,
        "pypi_name": kernel.pypi_name,
        "pypi_version": kernel.package_version,
        "filename_prefix": kernel.import_name,
        "release_tag": kernel.release_tag,
        "release_base_url": kernel.release_base_url,
    }


def _ensure_causal_conv1d_fast_path(
    event_queue: Any,
    model_name: str,
    *,
    required: bool | None = None,
) -> None:
    if required is None:
        required = _model_wants_causal_conv1d(model_name)
    if not required:
        return

    _install_package_wheel_first(event_queue = event_queue, **_pinned_kernel_kwargs(CAUSAL_CONV1D))


def _rebind_in_already_imported_modules(*, attr_name: str, old_obj: Any, new_obj: Any) -> int:
    """Rebind `attr_name -> new_obj` in every module that imported `old_obj`. `from X import Y`
    creates a local binding that reassigning X.Y won't reach. Uses `__dict__.get` to skip lazy
    `__getattr__` aliases."""
    count = 0
    missing = object()
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        module_dict = getattr(mod, "__dict__", None)
        if not isinstance(module_dict, dict):
            continue
        existing = module_dict.get(attr_name, missing)
        if existing is old_obj:
            try:
                setattr(mod, attr_name, new_obj)
                count += 1
            except Exception as exc:
                logger.debug("Could not rebind %s in %s: %s", attr_name, mod_name, exc)
    return count


_TVM_FFI_BROKEN_VERSIONS = ("0.1.10", "0.1.11")


def _guard_fla_tilelang() -> None:
    """Default FLA_TILELANG to 0 on ROCm torch and on an apache-tvm-ffi that faults on sm_100."""
    try:
        import torch as _torch_for_fla
        if (
            getattr(_torch_for_fla.version, "hip", None)
            or "rocm" in getattr(_torch_for_fla, "__version__", "").lower()
        ):
            os.environ.setdefault("FLA_TILELANG", "0")
    except Exception as exc:
        logger.debug("FLA_TILELANG guard skipped: %s", exc)

    # A leftover TileLang plus a broken tvm-ffi crashes the run; steer off it instead of installing.
    try:
        if importlib.util.find_spec("tilelang") is not None:
            tvm_ffi_version = importlib.metadata.version("apache-tvm-ffi")
            if tvm_ffi_version in _TVM_FFI_BROKEN_VERSIONS:
                before = os.environ.get("FLA_TILELANG")
                os.environ.setdefault("FLA_TILELANG", "0")
                # setdefault is a no-op under an override, so only claim what actually happened.
                if before is None:
                    logger.info(
                        "Disabling TileLang: apache-tvm-ffi %s faults under it; FLA_TILELANG is now %s",
                        tvm_ffi_version,
                        os.environ.get("FLA_TILELANG"),
                    )
                else:
                    logger.info(
                        "Keeping FLA_TILELANG=%s set by the environment despite apache-tvm-ffi %s",
                        before,
                        tvm_ffi_version,
                    )
    except Exception as exc:
        logger.debug("FLA_TILELANG guard skipped: %s", exc)


def _install_fast_path_hooks(
    event_queue: Any,
    model_name: str,
    *,
    install_causal_conv1d: bool | None = None,
) -> None:
    """First gate call drives the install; UNSLOTH_STUDIO_SKIP_FAST_PATH_HOOKS=1 uses the substring gate."""
    _guard_fla_tilelang()

    if os.getenv(_FAST_PATH_HOOKS_SKIP_ENV) == "1":
        logger.info("Fast-path hooks disabled via env; using substring fallback")
        return

    try:
        from transformers.utils import import_utils as _iu
    except Exception as exc:
        logger.warning(
            "transformers.utils.import_utils not importable; skipping fast-path hooks: %s",
            exc,
        )
        return

    def _make_wrapper(
        original: Callable[[], bool], install_fn: Callable[[Any], bool], gate_name: str
    ) -> Callable[[], bool]:
        state = {"installed": False}

        def wrapper() -> bool:
            if state["installed"]:
                return original()
            try:
                original.cache_clear()  # defensive; worker subprocess is fresh
            except AttributeError:
                pass
            ok = original()
            if not ok:
                logger.info("Hook fired for %s; triggering install", gate_name)
                try:
                    ok = bool(install_fn(event_queue))
                except Exception as exc:
                    logger.warning("%s install raised: %s; falling back to torch", gate_name, exc)
                    ok = False
                logger.info("%s hook done; available=%s", gate_name, ok)
            state["installed"] = True
            return ok

        wrapper.__wrapped__ = original  # type: ignore[attr-defined]
        wrapper.cache_clear = getattr(original, "cache_clear", lambda: None)  # type: ignore[attr-defined]
        return wrapper

    def _causal_conv1d_install(eq: Any) -> bool:
        ok = _install_package_wheel_first(event_queue = eq, **_pinned_kernel_kwargs(CAUSAL_CONV1D))
        return bool(ok)

    hooks: list[tuple[str, Callable[[Any], bool]]] = []
    if install_causal_conv1d is None:
        install_causal_conv1d = _model_wants_causal_conv1d(model_name)
    if install_causal_conv1d:
        hooks.append(("is_causal_conv1d_available", _causal_conv1d_install))

    for gate_name, install_fn in hooks:
        original = getattr(_iu, gate_name, None)
        if original is None:
            logger.info(
                "%s missing on transformers.utils.import_utils; skipping hook",
                gate_name,
            )
            continue
        wrapped = _make_wrapper(original, install_fn, gate_name)
        setattr(_iu, gate_name, wrapped)
        rebound = _rebind_in_already_imported_modules(
            attr_name = gate_name, old_obj = original, new_obj = wrapped
        )
        logger.info("Installed fast-path hook on %s (rebound %d modules)", gate_name, rebound)


def _send_status(event_queue: Any, message: str) -> None:
    """Send a status update to the parent process."""
    event_queue.put(
        {
            "type": "status",
            "message": message,
            "ts": time.time(),
        }
    )
