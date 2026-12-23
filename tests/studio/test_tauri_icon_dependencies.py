# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Prevent downgrading the Windows executable-resource and ICO-selection fixes."""

import hashlib
import json
from pathlib import Path
import re

import pytest


TAURI = Path(__file__).resolve().parents[2] / "studio/src-tauri"


@pytest.mark.parametrize(
    "crate,minimum",
    [("tauri", (2, 12, 0)), ("tauri-codegen", (2, 7, 0))],
)
def test_windows_icons_use_resource_aware_tauri(crate, minimum) -> None:
    # tauri #15241 (ICO entry selection), #15274 (exe icon resource).
    entry = re.search(
        rf'\[\[package\]\]\s+name = "{crate}"\s+version = "([^"]+)"',
        (TAURI / "Cargo.lock").read_text(encoding = "utf-8"),
    )
    assert entry is not None, f"{crate} is absent from Cargo.lock"
    assert (
        tuple(map(int, entry.group(1).split("."))) >= minimum
    ), f"{crate} {entry.group(1)} predates the Windows icon fixes"


def test_supplied_icons_are_not_regenerated() -> None:
    # SHA-256 of Ganjalf's icons, drawn from public/favicon.svg; artwork must stay byte-for-byte.
    expected = {
        "32x32.png": "b8223c4930e237f2bc0f4f523f4b9b1cef7bd774d71bd34b2da1312e50840f58",
        "128x128.png": "f4464ac3e493007c710463eeb2a3c8840a4ec10aebde104c05c62cb708225f32",
        "128x128@2x.png": "bafa32c571b5a3ea61eb907598de2cd95c31a2221e579b2fb77c4b53fe4908c3",
        "icon.png": "3529ccefb25917fdfa66340af49b0cd1feedf126593d8d18cec026247a4dd843",
        "icon.ico": "8c5d24d60256ccc4beecbf85a5386acef90d0ba9ab93c4de157b43c77e3cc33a",
        "linux/16x16.png": "3e720085056dc8d0481bc9a6a2fb82ffa5d5eed4a8187ada9d63c63d200b81f8",
        "linux/22x22.png": "f3040d2c7f7ba89160da2e337bc57ed7df21cbe861b1546d1cd4feaf9d43fa0c",
        "linux/24x24.png": "bef01449a09d4e8c304cd9807666bd37288ef1cb0f67d276f4617e1735b9b02c",
        "linux/32x32.png": "b8223c4930e237f2bc0f4f523f4b9b1cef7bd774d71bd34b2da1312e50840f58",
        "linux/48x48.png": "380616be422372fb3826a5ab47e6d2a0cfd943636d491b6dd0ca12f0775574c7",
        "linux/64x64.png": "e787192ae525d16536cae1685c52f730dc5897e36ad810f3d09302a047edbe80",
        "linux/96x96.png": "a9bae9320b5bb212cd676039aac3729d7ef7cf658824864071b99adb82bdfaa0",
        "linux/128x128.png": "f4464ac3e493007c710463eeb2a3c8840a4ec10aebde104c05c62cb708225f32",
        "linux/256x256.png": "bafa32c571b5a3ea61eb907598de2cd95c31a2221e579b2fb77c4b53fe4908c3",
        "linux/512x512.png": "a6c3c27b26948ab1fbbc363565971ade2dfb85e29c7b61b92e6234282876d0ae",
    }
    for name, digest in expected.items():
        assert hashlib.sha256((TAURI / "icons" / name).read_bytes()).hexdigest() == digest, name


def test_macos_and_color_trays_keep_original_artwork() -> None:
    expected = {
        "macos/32x32.png": "b8223c4930e237f2bc0f4f523f4b9b1cef7bd774d71bd34b2da1312e50840f58",
        "macos/128x128.png": "f4464ac3e493007c710463eeb2a3c8840a4ec10aebde104c05c62cb708225f32",
        "tray-icon-color.png": "b8223c4930e237f2bc0f4f523f4b9b1cef7bd774d71bd34b2da1312e50840f58",
        "icon.icns": "298895b016811cfd64baacbc4c1f55a9befbdde3636eb1ab9e1097c2c9c9c2e3",
        "tray-icon@2x.png": "99f151f9bd7a18d7c63e3a6a9162932dbf99a362fe6afec3ea8636979581f2a9",
    }
    for name, digest in expected.items():
        assert hashlib.sha256((TAURI / "icons" / name).read_bytes()).hexdigest() == digest, name
    macos = json.loads((TAURI / "tauri.macos.conf.json").read_text(encoding = "utf-8"))
    assert macos["bundle"]["icon"] == [
        "icons/macos/32x32.png",
        "icons/macos/128x128.png",
        "icons/icon.icns",
    ]
    linux = json.loads((TAURI / "tauri.linux.conf.json").read_text(encoding = "utf-8"))
    assert linux["bundle"]["icon"][0] == "icons/linux/512x512.png"
    assert len(linux["bundle"]["icon"]) == 10
    source = (TAURI / "src/main.rs").read_text(encoding = "utf-8")
    assert 'let tray_icon = tauri::include_image!("./icons/tray-icon-color.png");' in source
    assert "let tray_icon = app.default_window_icon()" not in source
