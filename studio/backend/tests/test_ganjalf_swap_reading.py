# SPDX-License-Identifier: AGPL-3.0-only

"""Ganjalf: swap written to a disk is told apart from zram, which is compressed RAM."""

from __future__ import annotations

from core.plugins import resources

SWAPS = (
    "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n"
    "/dev/zram0 partition 8388604 3145728 100\n"
    "/dev/nvme0n1p4 partition 72061432 524288 -1\n"
    "/var/swapfile file 1000000 524288 -2\n"
)


def test_zram_and_disk_swap_are_summed_apart(tmp_path):
    path = tmp_path / "swaps"
    path.write_text(SWAPS, encoding = "utf-8")
    assert resources._swap(str(path)) == {"diskUsedGb": 1.0, "zramUsedGb": 3.0}


def test_no_reading_where_the_file_is_missing(tmp_path):
    assert resources._swap(str(tmp_path / "absent")) is None
