// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what the user is told to type on a device.

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  connectCommand,
  isOnlyThisComputer,
  serverAddress,
} from "../src/features/devices/connect-command.ts";

test("an address is taken as typed, without its path, and nothing a shell would run", () => {
  assert.equal(serverAddress(" 192.168.1.7:8888/chat?x=1 "), "http://192.168.1.7:8888");
  assert.equal(serverAddress("https://pc.local"), "https://pc.local");
  assert.equal(serverAddress("http://[fd00::1]:8888"), "http://[fd00::1]:8888");
  for (const bad of ["", "   ", "http://a b", "http://x$(id)", "http://x;id", "http://`id`"]) {
    const address = serverAddress(bad);
    assert.ok(address === null || /^https?:\/\/[a-z0-9.\-[\]:]+$/i.test(address), bad);
  }
});

test("an address that only this computer has is told apart", () => {
  for (const local of ["http://127.0.0.1:8888", "http://localhost:8888", "http://[::1]:8888"]) {
    assert.equal(isOnlyThisComputer(local), true, local);
  }
  assert.equal(isOnlyThisComputer("http://192.168.1.7:8888"), false);
});

test("the command fetches the program from Ganjalf and pairs with the same address", () => {
  assert.equal(
    connectCommand("unix", "http://192.168.1.7:8888", "ABCD"),
    "curl -fsSo ganjalf-device.py http://192.168.1.7:8888/api/devices/ganjalf-device.py && python3 ganjalf-device.py connect http://192.168.1.7:8888 ABCD",
  );
  assert.match(connectCommand("windows", "http://pc", "ABCD"), /^iwr http:\/\/pc\/.*; py ganjalf-device\.py connect http:\/\/pc ABCD$/);
});
