# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Whether the GPU computes bf16 natively. Moved unchanged out of the removed training code."""

from __future__ import annotations

import re
from typing import Optional


def native_bf16_supported() -> bool:
    """Checks NVIDIA compute capability >= 8 (torch counts emulated bf16 pre-Ampere); ROCm by gfx arch. Never raises."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        from core.inference.rocm_bf16 import is_rocm_torch, rocm_bf16_supported

        if is_rocm_torch(torch):
            return rocm_bf16_supported(torch)
        return torch.cuda.get_device_capability()[0] >= 8
    except Exception:  # noqa: BLE001 -- no torch / probe failure -> treat as unsupported
        return False


def xpu_native_bf16_probe() -> Optional[bool]:
    """Ask with including_emulation=False (default says True for every XPU); None means unknown, never False, which would refuse hosts. Never raises."""
    import torch  # noqa: PLC0415

    fn = getattr(getattr(torch, "xpu", None), "is_bf16_supported", None)
    if not callable(fn):
        return None
    try:
        return bool(fn(including_emulation = False)) or _xpu_is_known_bf16_part(torch)
    except TypeError:
        # A torch predating the including_emulation parameter: its answer is the only one there is.
        try:
            return bool(fn())
        except Exception:  # noqa: BLE001 -- unprobeable
            return None
    except Exception:  # noqa: BLE001 -- unprobeable
        return None


def _xpu_is_known_bf16_part(torch) -> bool:
    """Whether the current XPU is an Arc / Data Center part, read from its PCI id. Never raises.

    The SYCL runtime answers ``has_bfloat16_conversions`` through libocloc (the intel-ocloc
    package, which the torch-xpu wheels do not ship), so without it the strict probe is False on
    every device, BMG and PVC included; with it, True on every device. The PCI id does not depend
    on the install."""
    try:
        props = torch.xpu.get_device_properties()
        device_id = getattr(props, "device_id", None)
        if isinstance(device_id, int) and device_id > 0:
            from utils.hardware.hardware import _is_intel_xpu_pci_id
            return _is_intel_xpu_pci_id(device_id)
        # A torch without device_id: the marketing name is the only signal left.
        return bool(re.search(r"\bArc\b|Data Center GPU", str(getattr(props, "name", "") or "")))
    except Exception:  # noqa: BLE001 -- unprobeable keeps the strict answer
        return False


def native_bf16_supported_xpu() -> bool:
    """``xpu_native_bf16_probe`` collapsed for the trainer child, which runs ON the device: there an
    unprobeable capability is a refusal, matching ``native_bf16_supported`` on the CUDA side."""
    return xpu_native_bf16_probe() is True
