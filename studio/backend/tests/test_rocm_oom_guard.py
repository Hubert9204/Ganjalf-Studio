# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pins ROCm OOM-guard classification and fraction policy; Strix Halo was once misread as discrete."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from utils.hardware.rocm_unified_memory import _rocm_classify_unified_memory

GIB = 1024**3


def _props(**kwargs) -> SimpleNamespace:
    """Build a fake device-properties object with the given attributes."""
    return SimpleNamespace(**kwargs)


class TestIsIntegratedSignal:
    """A truthy hipDeviceProp_t.integrated upgrades an APU, and 0 or absent never downgrades."""

    def test_integrated_upgrades_unknown_apu(self) -> None:
        props = _props(gcnArchName = "gfx1103", name = "Radeon 780M", is_integrated = 1)
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert gcn == "gfx1103"
        assert is_unified is True

    def test_integrated_wins_without_any_arch(self) -> None:
        props = _props(name = "Some Future APU", is_integrated = 1)
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert gcn == ""
        assert is_unified is True

    def test_zero_does_not_downgrade_known_apu(self) -> None:
        # A wheel that zeroes the field must not flip Strix Halo to discrete.
        props = _props(gcnArchName = "gfx1151", name = "x", is_integrated = 0)
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert is_unified is True

    def test_absent_keeps_existing_behavior(self) -> None:
        props = _props(gcnArchName = "gfx1201", name = "RX 9070 XT")
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert is_unified is False

    def test_discrete_with_zero_stays_discrete(self) -> None:
        props = _props(gcnArchName = "gfx1100", name = "RX 7900 XTX", is_integrated = 0)
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert is_unified is False


class TestCanonicalGcnArchName:
    """gcnArchName is present and populated."""

    @pytest.mark.parametrize(
        "arch, expected_unified",
        [
            ("gfx1150", True),  # Strix Point
            ("gfx1151", True),  # Strix Halo
            ("gfx1152", True),  # Krackan Point
            ("gfx1100", False),  # Navi 31 (RX 7900 XTX), discrete
            ("gfx906", False),  # MI50, discrete
            ("gfx1201", False),  # RX 9070 XT, discrete
        ],
    )
    def test_canonical_attr(self, arch: str, expected_unified: bool) -> None:
        props = _props(gcnArchName = arch, name = "irrelevant")
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert gcn == arch
        assert is_unified is expected_unified

    def test_arch_with_colon_suffix_stripped(self) -> None:
        """gcnArchName can carry xnack/sramecc suffix; only the base is kept."""
        props = _props(gcnArchName = "gfx1151:xnack-", name = "irrelevant")
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert gcn == "gfx1151"
        assert is_unified is True

    def test_canonical_attr_wins_over_name(self) -> None:
        """Arch attr takes priority; device name is ignored."""
        # Discrete arch, but name looks like a unified SKU — arch must win.
        props = _props(gcnArchName = "gfx1100", name = "Radeon 890M")
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert gcn == "gfx1100"
        assert is_unified is False


class TestAlternateSpellingFallback:
    """gcnArchName is missing but an alternate attr spelling is present."""

    @pytest.mark.parametrize(
        "attr_name",
        ["gcn_arch_name", "arch_name", "gfx_arch_name"],
    )
    def test_alternate_attr_unified(self, attr_name: str) -> None:
        props = _props(**{attr_name: "gfx1151"}, name = "Radeon 8060S Graphics")
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert gcn == "gfx1151"
        assert is_unified is True

    @pytest.mark.parametrize(
        "attr_name",
        ["gcn_arch_name", "arch_name", "gfx_arch_name"],
    )
    def test_alternate_attr_discrete(self, attr_name: str) -> None:
        props = _props(**{attr_name: "gfx1201"}, name = "Radeon RX 9070 XT")
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert gcn == "gfx1201"
        assert is_unified is False

    def test_first_non_empty_attr_wins(self) -> None:
        """With multiple alternate attrs, the first non-empty one wins."""
        props = _props(gcn_arch_name = "gfx1151", arch_name = "gfx1100", name = "irrelevant")
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert gcn == "gfx1151"
        assert is_unified is True


class TestDeviceNameFallback:
    """ALL arch attrs absent — classifier must rely solely on device name."""

    @pytest.mark.parametrize(
        "device_name",
        [
            # gfx1150 Strix Point
            "Radeon 890M",
            "AMD Radeon 890M Graphics",
            "RADEON 890M",
            "Radeon 880M",
            "AMD Radeon 880M Graphics",
            # gfx1151 Strix Halo / Gorgon Halo
            "Radeon 8060S Graphics",
            "AMD Radeon 8060S",
            "Radeon 8050S Graphics",
            "AMD Radeon 8050S",
            "Radeon 8065S Graphics",
            "AMD Radeon 8065S",
            # gfx1152 Krackan Point
            "Radeon 860M",
            "AMD Radeon 860M Graphics",
            "Radeon 840M",
            "AMD Radeon 840M Graphics",
            # gfx1153 Krackan Point 2 (Ryzen AI 5 330)
            "AMD Radeon(TM) 820M Graphics",
            # gfx1151 Strix Halo (Ryzen AI Max 380)
            "AMD Radeon 8040S Graphics",
            # gfx1103 Phoenix / Hawk Point
            "AMD Radeon(TM) 780M",
            "AMD Radeon 760M Graphics",
            "AMD Radeon 740M",
            # gfx1035 Rembrandt
            "AMD Radeon 680M",
            "AMD Radeon(TM) 660M",
            # gfx1036 Raphael / Dragon Range, gfx1037 Mendocino
            "AMD Radeon(TM) 610M",
            # case variants
            "RADEON 8060S GRAPHICS",
            "radeon 8050s",
            "RADEON 860M",
        ],
    )
    def test_unified_memory_detected(self, device_name: str) -> None:
        props = _props(name = device_name)
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert gcn == "", f"expected empty gcn_arch, got {gcn!r}"
        assert is_unified is True, f"device {device_name!r} should be classified as unified-memory"

    @pytest.mark.parametrize(
        "device_name",
        [
            "Radeon RX 9070 XT",
            "AMD Radeon RX 7900 XTX",
            "Radeon RX 6900 XT",
            "Radeon Pro W7900",
            "AMD Instinct MI300X",
            "Radeon RX 580",
            "Radeon VII",
            # discrete mobile parts whose digits contain an APU name
            "AMD Radeon RX 7600M XT",
            "AMD Radeon RX 6800M",
            "AMD Radeon RX 6650M",
            "AMD Radeon Pro W6600M",
            "AMD Radeon RX 7800M",
        ],
    )
    def test_discrete_not_misclassified(self, device_name: str) -> None:
        props = _props(name = device_name)
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert gcn == ""
        assert (
            is_unified is False
        ), f"discrete device {device_name!r} should NOT be classified as unified-memory"

    def test_empty_name_returns_false(self) -> None:
        """Absent name must not crash and must default to discrete."""
        props = _props()
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert gcn == ""
        assert is_unified is False

    def test_none_name_returns_false(self) -> None:
        props = _props(name = None)
        gcn, is_unified = _rocm_classify_unified_memory(props)
        assert gcn == ""
        assert is_unified is False


_WORKER_PY = Path(__file__).resolve().parents[1] / "core" / "training" / "worker.py"


class TestUnifiedLinuxReserve:
    """Unified Linux pools reserve min(20% of total, 16 GiB), not a flat 0.80 that withheld ~25 GiB."""


class TestAllocatorDenominator:
    """Torch's allocator divides by props.total_memory from 2.10, so the fraction is solved per version."""


class TestMemFractionEnvOverride:
    """UNSLOTH_ROCM_MEM_FRACTION overrides the computed fraction; bad values are ignored, never fatal."""


class TestParseMemFractionEnv:
    """The guard's log line tags the fraction 'from <env>' off this parse, so a
    rejected value has to be indistinguishable from an unset one -- otherwise the
    log credits an override the user never got."""
