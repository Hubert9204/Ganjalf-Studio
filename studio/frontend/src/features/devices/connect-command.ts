// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what the user types on a device to connect it. Free of imports for the tests.

export type DeviceSystem = "unix" | "windows";

/** The address without a path, or null when it is not one a command may contain. */
export function serverAddress(typed: string): string | null {
  const text = typed.trim();
  try {
    const url = new URL(/^https?:\/\//i.test(text) ? text : `http://${text}`);
    if (!/^[a-z0-9.\-[\]:]+$/i.test(url.host)) return null;
    return url.origin;
  } catch {
    return null;
  }
}

export function isOnlyThisComputer(address: string): boolean {
  const host = new URL(address).hostname;
  return host === "localhost" || host === "[::1]" || /^127\./.test(host) || host === "0.0.0.0";
}

/** The program is fetched from Ganjalf, then pairs with it; it asks for the folder itself. */
export function connectCommand(system: DeviceSystem, address: string, code: string): string {
  const file = "ganjalf-device.py";
  const source = `${address}/api/devices/${file}`;
  return system === "windows"
    ? `iwr ${source} -OutFile ${file}; py ${file} connect ${address} ${code}`
    : `curl -fsSo ${file} ${source} && python3 ${file} connect ${address} ${code}`;
}

/** The system of the computer this page is on, for the first choice. */
export function likelySystem(userAgent: string): DeviceSystem {
  return /windows/i.test(userAgent) ? "windows" : "unix";
}
