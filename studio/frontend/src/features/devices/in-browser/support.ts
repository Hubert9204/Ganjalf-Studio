// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: whether this browser lets a page use a folder, and why not. Kept small: it is loaded with every page.

export type FolderSupport = "yes" | "brave" | "secure" | "no";

type Picker = (options: { id: string; mode: "readwrite" }) => Promise<FileSystemDirectoryHandle>;
type PickerWindow = Window & { showDirectoryPicker?: Picker };

export function folderSupport(): FolderSupport {
  if (typeof (window as PickerWindow).showDirectoryPicker === "function") return "yes";
  // Before the browser is blamed: over plain http no browser offers it.
  if (!window.isSecureContext) return "secure";
  return "brave" in navigator ? "brave" : "no";
}

/** The system's own window, where a new folder can be made too. Null when it was closed. Call it from a click. */
export async function pickFolder(): Promise<FileSystemDirectoryHandle | null> {
  try {
    return (await (window as PickerWindow).showDirectoryPicker?.({ id: "ganjalf", mode: "readwrite" })) ?? null;
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") return null;
    throw error;
  }
}

/** What the user sees in the list of devices: "Chrome", "Windows". */
export function browserName(agent: string, brave: boolean): { browser: string; system: string } {
  const browser = brave ? "Brave" : /Edg\//.test(agent) ? "Edge" : /OPR\//.test(agent) ? "Opera" : "Chrome";
  const system = /Windows/.test(agent)
    ? "Windows"
    : /CrOS/.test(agent)
      ? "ChromeOS"
      : /Android/.test(agent)
        ? "Android"
        : /Mac OS X/.test(agent)
          ? "macOS"
          : "Linux";
  return { browser, system };
}
