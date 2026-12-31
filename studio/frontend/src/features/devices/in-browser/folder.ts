// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: a folder of the user's computer that the user opened to this page. The rules are those of the program for
// the other browsers (core/devices/ganjalf_device.py): nothing outside the folder, nothing over a file that was changed
// meanwhile, Git's hooks and settings never written, and what is replaced or deleted kept for a week.

import { type Bytes, joined, sha256 } from "./messages.ts";

export const BUNDLE_BYTES = 8 * 1024 * 1024;
export const MAX_FILE_BYTES = 100 * 1024 * 1024;
export const MAX_ENTRIES = 60_000;
const MAX_PATH_CHARS = 1024;
const IGNORE_FILE = ".ganjalfignore";
/** In the folder itself, where its user can take a file back without Ganjalf. */
export const TRASH = ".ganjalf-trash";
const TRASH_DAYS = 7;
const TRASH_BYTES = 1024 * 1024 * 1024;

const SKIP_DIRS = new Set(
  (
    "node_modules .venv venv __pycache__ .pytest_cache .mypy_cache .ruff_cache .tox .nox .gradle " +
    ".parcel-cache .turbo .next .nuxt .svelte-kit .terraform unsloth-tmp .unsloth_tool_output " +
    `.unsloth_attachments .ganjalf-copy $recycle.bin .trash .spotlight-v100 .fseventsd ${TRASH}`
  ).split(" "),
);
const SKIP_FILES = new Set([".ds_store", "thumbs.db", "desktop.ini"]);
const WINDOWS_NAMES = /^(con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³])(\..*)?$/i;

/** [sha256, size, may be run]. A page is not told whether a file may be run: -1, as on Windows. */
export type Entry = [kind: string, size: number, runs: number];
export const DIRECTORY: Entry = ["d", 0, 0];
const isFolder = (entry: Entry | null): boolean => entry?.[0] === "d";

/** An operation this page does not do. */
export class Refused extends Error {}
/** The file is not what the other side thought it was. */
export class Changed extends Error {}

const encoder = new TextEncoder();

/** What could make a later command of the user run something. */
function isProtected(parts: readonly string[]): boolean {
  const names = parts.map((part) => part.toLowerCase().replace(/[ .]+$/, ""));
  if (names.length === 1 && names[0] === IGNORE_FILE) return true;
  if (!names.includes(".git")) return false;
  const inside = names.slice(names.indexOf(".git") + 1);
  const last = inside.at(-1);
  return (
    last === undefined ||
    inside.slice(0, -1).includes("hooks") ||
    ["config", "config.worktree", "hooks"].includes(last)
  );
}

export function checkPath(path: unknown, { writing = false, windows = false } = {}): string {
  if (typeof path !== "string" || !path || [...path].length > MAX_PATH_CHARS) throw new Refused("not a usable path");
  if (path.startsWith("/") || path.includes("\\")) throw new Refused("the path must be relative");
  const parts = path.split("/");
  for (const part of parts) {
    if (part === "" || part === "." || part === "..") throw new Refused("the path leaves the folder");
    if (/[\p{Cc}\p{Cf}\p{Cs}]/u.test(part)) throw new Refused("the path has characters that cannot be seen");
    if (encoder.encode(part).length > 255) throw new Refused("a name in the path is too long");
    if (/^git~\d+$/i.test(part)) throw new Refused("the path names .git in another way");
    if (windows && (WINDOWS_NAMES.test(part) || /[ .]$|[<>:"|?*]/.test(part)))
      throw new Refused("Windows does not allow this name");
  }
  if (parts[0].toLowerCase() === TRASH) throw new Refused("that folder is only yours");
  if (writing && isProtected(parts))
    throw new Refused("Git hooks and settings, and the ignore list, are only changed by you");
  return path;
}

const named = (error: unknown, ...names: string[]): boolean =>
  error instanceof Error && names.includes(error.name);

/** `name` anywhere, `a/b` from the folder itself; `*`, `?` and `[abc]` as in the program. */
function ignoring(text: string): (path: string) => boolean {
  const patterns = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line && !line.startsWith("#"))
    .map((line) => line.replace(/\/+$/, ""))
    .filter(Boolean)
    .map((line) => {
      const source = line.replace(/^\/+/, "").replace(/\[(!?)([^\]]+)\]|\*|\?|[.+^${}()|[\]\\]/g, (found, not, set) =>
        found === "*" ? ".*" : found === "?" ? "." : set ? `[${not ? "^" : ""}${set.replace(/[\\\]^]/g, "\\$&")}]` : `\\${found}`,
      );
      return { whole: line.includes("/"), is: new RegExp(`^${source}$`, "su") };
    });
  return (path) => patterns.some(({ whole, is }) => is.test(whole ? path : (path.split("/").at(-1) as string)));
}

interface Known {
  size: number;
  modified: number;
  digest: string;
  settled: boolean;
}

export class BrowserFolder {
  private hashes = new Map<string, Known>();
  private readonly root: FileSystemDirectoryHandle;
  private readonly windows: boolean;
  /** The folder the user opened, where what is replaced is kept, and where this one is in it. */
  private readonly outer: { root: FileSystemDirectoryHandle; inside: string };

  constructor(
    root: FileSystemDirectoryHandle,
    { windows = false, outer }: { windows?: boolean; outer?: { root: FileSystemDirectoryHandle; inside: string } } = {},
  ) {
    this.root = root;
    this.windows = windows;
    this.outer = outer ?? { root, inside: "" };
  }

  private check(path: unknown, writing = false): string {
    return checkPath(path, { writing, windows: this.windows });
  }

  private async parent(path: string, create = false): Promise<{ folder: FileSystemDirectoryHandle; name: string }> {
    const parts = path.split("/");
    const name = parts.pop() as string;
    let folder = this.root;
    for (const part of parts) folder = await folder.getDirectoryHandle(part, { create });
    return { folder, name };
  }

  async open(path: string): Promise<FileSystemDirectoryHandle> {
    let folder = this.root;
    if (path) for (const part of this.check(path).split("/")) folder = await folder.getDirectoryHandle(part);
    return folder;
  }

  async read(path: string, offset = 0, length = Number.POSITIVE_INFINITY): Promise<Bytes> {
    const { folder, name } = await this.parent(this.check(path));
    const file = await (await folder.getFileHandle(name)).getFile();
    return new Uint8Array(await file.slice(offset, Math.min(file.size, offset + length)).arrayBuffer());
  }

  /** What is there now; null for nothing. */
  async entry(path: string): Promise<Entry | null> {
    this.check(path);
    try {
      const { folder, name } = await this.parent(path);
      try {
        return await this.fileEntry(path, await folder.getFileHandle(name));
      } catch (error) {
        if (!named(error, "TypeMismatchError")) throw error;
        return DIRECTORY;
      }
    } catch (error) {
      if (named(error, "NotFoundError")) return null;
      throw error;
    }
  }

  private async fileEntry(path: string, handle: FileSystemFileHandle): Promise<Entry> {
    const file = await handle.getFile();
    const known = this.hashes.get(path);
    if (known?.settled && known.size === file.size && known.modified === file.lastModified)
      return [known.digest, file.size, -1];
    if (file.size > MAX_FILE_BYTES) throw new Refused("the file is too large");
    // Changed within the clock's grain of this look: the time cannot tell the next change from this one.
    const settled = Date.now() - file.lastModified > 2_000;
    const digest = await sha256(new Uint8Array(await file.arrayBuffer()));
    this.hashes.set(path, { size: file.size, modified: file.lastModified, digest, settled });
    return [digest, file.size, -1];
  }

  /** Every file and folder, and what is left out of it for a reason worth telling. */
  async scan(): Promise<{ found: Map<string, Entry>; leftOut: string[] }> {
    const found = new Map<string, Entry>();
    const leftOut: string[] = [];
    let ignored = (_path: string): boolean => false;
    try {
      ignored = ignoring(new TextDecoder().decode(await (async () => {
        const file = await (await this.root.getFileHandle(IGNORE_FILE)).getFile();
        return file.slice(0, 100_000).arrayBuffer();
      })()));
    } catch (error) {
      if (!named(error, "NotFoundError", "TypeMismatchError")) throw error;
    }
    const waiting: [base: string, folder: FileSystemDirectoryHandle][] = [["", this.root]];
    const look = async (base: string, item: FileSystemHandle): Promise<void> => {
      const path = base ? `${base}/${item.name}` : item.name;
      const lower = item.name.toLowerCase();
      const folder = item.kind === "directory";
      if ((folder ? SKIP_DIRS : SKIP_FILES).has(lower) || ignored(path)) return;
      // Neither side runs the other's hooks.
      if (folder && lower === "hooks" && `/${base.toLowerCase()}/`.includes("/.git/")) return;
      try {
        this.check(path);
        if (folder) {
          const inside = item as FileSystemDirectoryHandle;
          const cache = await inside.getFileHandle("CACHEDIR.TAG").then(
            () => true,
            () => false,
          );
          if (cache) return;
          found.set(path, DIRECTORY);
          waiting.push([path, inside]);
        } else {
          const handle = item as FileSystemFileHandle;
          if ((await handle.getFile()).size > MAX_FILE_BYTES)
            leftOut.push(`${path} (over ${MAX_FILE_BYTES / 2 ** 20} MB)`);
          else found.set(path, await this.fileEntry(path, handle));
        }
      } catch (error) {
        if (named(error, "NotFoundError")) return; // gone since the listing
        leftOut.push(`${path} (${error instanceof Error ? error.message : "not readable"})`);
      }
    };
    for (let next = waiting.pop(); next; next = waiting.pop()) {
      const [base, folder] = next;
      let group: FileSystemHandle[] = [];
      for await (const item of folder.values()) {
        group.push(item);
        if (group.length === 16) {
          await Promise.all(group.map((one) => look(base, one)));
          group = [];
        }
      }
      await Promise.all(group.map((one) => look(base, one)));
      if (found.size > MAX_ENTRIES)
        throw new Refused(
          `the folder has more than ${MAX_ENTRIES} files: choose a smaller one, or leave parts out with ${IGNORE_FILE}`,
        );
    }
    for (const path of this.hashes.keys()) if (!found.has(path)) this.hashes.delete(path);
    return { found, leftOut };
  }

  // -- changing -----------------------------------------------------------------------------------

  /** Refuses when the file is not what the other side thinks: somebody changed it meanwhile. */
  private async expect(path: string, expected: Entry | null): Promise<Entry | null> {
    const now = await this.entry(path);
    if ((now === null || expected === null) ? now === expected : now[0] === expected[0]) return now;
    throw new Changed(path);
  }

  private async put(folder: FileSystemDirectoryHandle, name: string, data: Bytes | Blob): Promise<void> {
    // The browser writes beside the file and puts it in place whole when it is closed.
    const stream = await (await folder.getFileHandle(name, { create: true })).createWritable();
    try {
      await stream.write(data);
      await stream.close();
    } catch (error) {
      await stream.abort().catch(() => undefined);
      throw error;
    }
  }

  private async keep(path: string): Promise<void> {
    if (`/${path}`.includes("/.git/")) return; // Git keeps its own history
    const { folder, name } = await this.parent(path);
    const file = await (await folder.getFileHandle(name)).getFile();
    const now = new Date().toISOString();
    let to = await this.outer.root.getDirectoryHandle(TRASH, { create: true });
    // The folder may be a Git repository: this is nothing of it.
    await to.getFileHandle(".gitignore").catch(() => this.put(to, ".gitignore", encoder.encode("*\n")));
    const parts = [now.slice(0, 10), now.slice(11, 23).replace(/[:.]/g, "-"), ...this.outer.inside.split("/"), ...path.split("/")];
    parts.pop();
    for (const part of parts.filter(Boolean)) to = await to.getDirectoryHandle(part, { create: true });
    await this.put(to, name, file);
  }

  async write(path: string, pieces: AsyncIterable<Bytes>, entry: Entry, expected: Entry | null): Promise<void> {
    this.check(path, true);
    const [digest, size] = entry;
    if (size > MAX_FILE_BYTES) throw new Refused("the file is too large");
    await this.expect(path, expected);
    const parts: Bytes[] = [];
    let written = 0;
    for await (const piece of pieces) {
      written += piece.length;
      if (written > size) throw new Refused("more came than was announced");
      parts.push(piece);
    }
    const whole = joined(parts);
    if ((await sha256(whole)) !== digest) throw new Changed(path); // it changed on the way: the next round brings it
    if (await this.expect(path, expected)) await this.keep(path);
    const { folder, name } = await this.parent(path, true);
    await this.put(folder, name, whole);
    this.hashes.delete(path);
  }

  async makeFolder(path: string): Promise<void> {
    this.check(path, true);
    const now = await this.entry(path);
    if (isFolder(now)) return;
    if (now) throw new Changed(path);
    const { folder, name } = await this.parent(path, true);
    await folder.getDirectoryHandle(name, { create: true });
  }

  /** A file only when it is the expected one; a folder only when nothing is left in it. */
  async delete(path: string, expected: Entry | null): Promise<void> {
    this.check(path, true);
    const now = await this.entry(path);
    if (!now) return;
    if (now[0] !== expected?.[0]) throw new Changed(path);
    const { folder, name } = await this.parent(path);
    if (isFolder(now)) {
      await folder.removeEntry(name).catch((error: unknown) => {
        // Something this side leaves out is still in it.
        if (!named(error, "InvalidModificationError")) throw error;
      });
      return;
    }
    await this.keep(path);
    await folder.removeEntry(name);
    this.hashes.delete(path);
  }

  async move(source: string, path: string, expected: Entry | null): Promise<void> {
    this.check(source, true);
    this.check(path, true);
    await this.expect(source, expected);
    await this.expect(path, null);
    if (isFolder(expected)) throw new Refused("a folder is moved file by file");
    const from = await this.parent(source);
    const file = await (await from.folder.getFileHandle(from.name)).getFile();
    const to = await this.parent(path, true);
    await this.put(to.folder, to.name, file);
    await from.folder.removeEntry(from.name);
    this.hashes.delete(source);
  }
}

/** What was kept is let go after a week, or when it is too much, the oldest first. */
export async function cleanTrash(root: FileSystemDirectoryHandle, now = Date.now()): Promise<void> {
  let trash: FileSystemDirectoryHandle;
  try {
    trash = await root.getDirectoryHandle(TRASH);
  } catch {
    return;
  }
  const size = async (folder: FileSystemDirectoryHandle): Promise<number> => {
    let sum = 0;
    for await (const item of folder.values())
      sum +=
        item.kind === "directory"
          ? await size(item as FileSystemDirectoryHandle)
          : (await (item as FileSystemFileHandle).getFile()).size;
    return sum;
  };
  const days: string[] = [];
  for await (const item of trash.values())
    if (item.kind === "directory" && /^\d{4}-\d\d-\d\d$/.test(item.name)) days.push(item.name);
  let room = TRASH_BYTES;
  for (const day of days.sort().reverse()) {
    if (room >= 0 && now - Date.parse(day) <= (TRASH_DAYS + 1) * 86_400_000)
      room -= await size(await trash.getDirectoryHandle(day));
    if (room < 0 || now - Date.parse(day) > (TRASH_DAYS + 1) * 86_400_000)
      await trash.removeEntry(day, { recursive: true });
  }
}
