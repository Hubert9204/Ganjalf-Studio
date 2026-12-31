// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: a folder of the user's computer that the user opened to this page. The rules are those of the program for
// the other browsers (core/devices/ganjalf_device.py): nothing outside the folder, nothing over a file that is seen to
// have changed, Git's hooks and settings never written, and what is replaced or deleted kept for a week.
//
// One promise of the program a page cannot make. The program takes a file away from its name in one step of the system
// and only then looks at it, so a save of the user is never replaced. A browser offers no such step, nor a write that
// happens only if the file is still the same: between the last look and the browser putting the new file in place there
// is a moment. Everything slow is done before that look, and it is taken again after, but a save that falls right in
// that moment is lost; the version before it is in the trash. docs/GANJALF_DEVICES.md says so to the user.

import { type Bytes, joined, randomHex, sha256 } from "./messages.ts";

export const BUNDLE_BYTES = 8 * 1024 * 1024;
export const MAX_FILE_BYTES = 100 * 1024 * 1024;
export const MAX_ENTRIES = 60_000;
const MAX_PATH_CHARS = 1024;
const IGNORE_FILE = ".ganjalfignore";
/** In the folder itself, where its user can take a file back without Ganjalf. */
export const TRASH = ".ganjalf-trash";
const TRASH_DAYS = 7;
const TRASH_BYTES = 1024 * 1024 * 1024;
/** What the browser calls the file it writes beside the one it will replace. */
const PART = ".crswap";
/** Read again at each look, though size and date say that nothing changed: both can be the same for another content. */
const LOOK_AGAIN_BYTES = 16 * 1024 * 1024;

const SKIP_DIRS = new Set(
  (
    "node_modules .venv venv __pycache__ .pytest_cache .mypy_cache .ruff_cache .tox .nox .gradle " +
    ".parcel-cache .turbo .next .nuxt .svelte-kit .terraform unsloth-tmp .unsloth_tool_output " +
    `.unsloth-packages .cache .npm .unsloth_attachments .ganjalf-copy $recycle.bin .trash .spotlight-v100 .fseventsd ${TRASH}`
  ).split(" "),
);
const SKIP_FILES = new Set([
  ".ds_store",
  "thumbs.db",
  "desktop.ini",
  // Ganjalf's own marks in the folder of a project: never the user's, and never sent.
  ".unsloth_sandbox",
  ".unsloth_sandbox_remap.json",
]);
// Files on their way in or out, and the scripts Ganjalf runs a command from.
const SCRATCH = [".ganjalf-part-", ".ganjalf-aside-", ".studio_cmd_", "studio_exec_"];
const WINDOWS_NAMES = /^(con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³])(\..*)?$/i;

/** [sha256, size, may be run]. A page is not told whether a file may be run: -1, as on Windows. */
export type Entry = [kind: string, size: number, runs: number];
export const DIRECTORY: Entry = ["d", 0, 0];
const isFolder = (entry: Entry | null): boolean => entry?.[0] === "d";

/** An operation this page does not do. */
export class Refused extends Error {}
/** The file is not what the other side thought it was. */
export class Changed extends Error {}
/** What is about to be replaced cannot be kept, so it is not replaced. The words are NO_ROOM of the program. */
export class NoRoom extends Error {
  constructor() {
    super("no room to keep the version before: the copies of the last 7 days fill their space");
  }
}

/** A new file that was being made: to write one, a browser first puts an empty file under its name. */
export interface Begun {
  path: string;
  /** When it was begun, by the clock of this computer. */
  at: number;
  /** The date of the empty file, as soon as it is known: what tells it from an empty file of the user. */
  made: number | null;
}

/** What was being made when the page was closed. Kept outside the folder, for the next page. */
export interface Unfinished {
  read: () => Begun[];
  write: (begun: Begun[]) => void;
}

/** Between the note and the empty file nothing slow happens; some disks keep dates to two seconds. */
const BEGUN_BEFORE = 2_000;
const BEGUN_AFTER = 10_000;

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

async function put(folder: FileSystemDirectoryHandle, name: string, data: Bytes | Blob): Promise<void> {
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

/** The versions Ganjalf replaced or deleted. A copy goes after a week and never before: when they fill their space
 *  nothing more is replaced, and whoever asked is told. */
export class Trash {
  private used: number | null = null;
  private readonly root: FileSystemDirectoryHandle;
  private readonly room: number;

  constructor(root: FileSystemDirectoryHandle, room = TRASH_BYTES) {
    this.root = root;
    this.room = room;
  }

  async keep(path: string, content: Bytes): Promise<void> {
    if (`/${path}`.includes("/.git/")) return; // Git keeps its own history
    this.used ??= await this.clean();
    if (this.used + content.length > this.room) {
      this.used = null; // the user may make room: look again the next time
      throw new NoRoom();
    }
    const now = new Date().toISOString();
    let to = await this.root.getDirectoryHandle(TRASH, { create: true });
    // The folder may be a Git repository: this is nothing of it.
    const mark = to;
    await mark.getFileHandle(".gitignore").catch(() => put(mark, ".gitignore", encoder.encode("*\n")));
    const at = `${now.slice(11, 23).replace(/[:.]/g, "-")}-${randomHex(2)}`;
    const parts = [now.slice(0, 10), at, ...path.split("/")];
    const name = parts.pop() as string;
    for (const part of parts) to = await to.getDirectoryHandle(part, { create: true });
    await put(to, name, content);
    this.used += content.length;
  }

  /** Lets go of what is older than a week, and says how much the rest takes. */
  async clean(now = Date.now()): Promise<number> {
    let trash: FileSystemDirectoryHandle;
    try {
      trash = await this.root.getDirectoryHandle(TRASH);
    } catch (error) {
      if (named(error, "NotFoundError")) return 0;
      throw error;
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
    let used = 0;
    for (const day of days)
      // The day is that of Greenwich: one more, so that it is a whole week everywhere.
      if (now - Date.parse(day) > (TRASH_DAYS + 1) * 86_400_000) await trash.removeEntry(day, { recursive: true });
      else used += await size(await trash.getDirectoryHandle(day));
    return used;
  }
}

interface Known {
  /** At which look its content was last read. */
  read: number;
  size: number;
  modified: number;
  digest: string;
  settled: boolean;
}

export class BrowserFolder {
  private hashes = new Map<string, Known>();
  private looks = 0;
  private readonly root: FileSystemDirectoryHandle;
  private readonly windows: boolean;
  private readonly trash: Trash;
  /** Where this folder is in the one the user opened, which has the trash. */
  private readonly inside: string;
  private readonly unfinished: Unfinished | null;
  private readonly begun: Map<string, Begun>;

  constructor(
    root: FileSystemDirectoryHandle,
    options: { windows?: boolean; trash?: Trash; inside?: string; unfinished?: Unfinished } = {},
  ) {
    this.root = root;
    this.windows = options.windows ?? false;
    this.trash = options.trash ?? new Trash(root);
    this.inside = options.inside ? `${options.inside}/` : "";
    this.unfinished = options.unfinished ?? null;
    // Notes of an earlier version have no dates: they prove nothing, and are let go.
    this.begun = new Map(
      (this.unfinished?.read() ?? []).filter((one) => typeof one?.at === "number").map((one) => [one.path, one]),
    );
  }

  private note(path: string, begun: Begun | null): void {
    if (begun) this.begun.set(path, begun);
    else if (!this.begun.delete(path)) return;
    this.unfinished?.write([...this.begun.values()]);
  }

  /** Whose an empty file is, where this page or the one before was making one. It is never deleted, whatever this says:
   *  between a look and the deletion the user can have written in it. One of ours is filled by the next exchange. */
  private whose(path: string, file: { size: number; lastModified: number }): "ours" | "unsure" | "theirs" {
    const begun = this.begun.get(path);
    if (!begun || file.size > 0) return "theirs";
    if (begun.made !== null) return file.lastModified === begun.made ? "ours" : "theirs";
    // Closed before it could see the date.
    const after = file.lastModified - begun.at;
    return after >= -BEGUN_BEFORE && after <= BEGUN_AFTER ? "unsure" : "theirs";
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

  /** What is there now, read again; null for nothing. */
  async entry(path: string): Promise<Entry | null> {
    return (await this.now(path))?.entry ?? null;
  }

  private async now(path: string): Promise<{ entry: Entry; content: Bytes; modified: number } | null> {
    this.check(path);
    try {
      const { folder, name } = await this.parent(path);
      let handle: FileSystemFileHandle;
      try {
        handle = await folder.getFileHandle(name);
      } catch (error) {
        if (!named(error, "TypeMismatchError")) throw error;
        return { entry: DIRECTORY, content: new Uint8Array(), modified: 0 };
      }
      const file = await handle.getFile();
      if (file.size > MAX_FILE_BYTES) throw new Refused("the file is too large");
      const content = new Uint8Array(await file.arrayBuffer());
      return { entry: [await sha256(content), content.length, -1], content, modified: file.lastModified };
    } catch (error) {
      if (named(error, "NotFoundError")) return null;
      // The browser gives no content of a file that changed while it was read.
      if (named(error, "NotReadableError")) throw new Changed(path);
      throw error;
    }
  }

  private async fileEntry(path: string, handle: FileSystemFileHandle, again = false): Promise<Entry> {
    const file = await handle.getFile();
    const known = this.hashes.get(path);
    if (!again && known?.settled && known.size === file.size && known.modified === file.lastModified)
      return [known.digest, file.size, -1];
    if (file.size > MAX_FILE_BYTES) throw new Refused("the file is too large");
    // Changed within the clock's grain of this look: the time cannot tell the next change from this one.
    const settled = Date.now() - file.lastModified > 2_000;
    const digest = await sha256(new Uint8Array(await file.arrayBuffer()));
    this.hashes.set(path, { read: this.looks, size: file.size, modified: file.lastModified, digest, settled });
    return [digest, file.size, -1];
  }

  /** Every file and folder, and what is left out of it for a reason worth telling. */
  async scan(): Promise<{ found: Map<string, Entry>; leftOut: string[] }> {
    this.looks += 1;
    const waited = new Set<string>();
    const files: [path: string, handle: FileSystemFileHandle][] = [];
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
      if (lower.endsWith(PART)) {
        leftOut.push(`${path} (the browser's half of a file, from a write that is going on or was cut short)`);
        return;
      }
      if (SCRATCH.some((start) => lower.startsWith(start))) return;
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
          const file = await handle.getFile();
          const whose = this.whose(path, file);
          if (whose !== "theirs") {
            waited.add(path);
            leftOut.push(
              whose === "ours"
                ? `${path} (empty: Ganjalf was cut short while making it, and finishes it if it is still wanted)`
                : `${path} (empty, and it cannot be told whether the user made it or a page of Ganjalf that was closed: it stays as it is until the user writes in it or deletes it)`,
            );
          } else if (file.size > MAX_FILE_BYTES)
            leftOut.push(`${path} (over ${MAX_FILE_BYTES / 2 ** 20} MB)`);
          else {
            found.set(path, await this.fileEntry(path, handle));
            files.push([path, handle]);
          }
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
    for (const path of [...this.begun.keys()]) if (!waited.has(path)) this.note(path, null);
    // A file can be another with the same size and date, and a page is told nothing else about it. A small project is
    // read whole each time, a large one in turns.
    const readAt = (path: string): number => this.hashes.get(path)?.read ?? 0;
    let room = LOOK_AGAIN_BYTES;
    for (const [path, handle] of files.sort(([one], [other]) => readAt(one) - readAt(other))) {
      if (readAt(path) === this.looks) break;
      room -= this.hashes.get(path)?.size ?? 0;
      if (room < 0) break;
      try {
        found.set(path, await this.fileEntry(path, handle, true));
      } catch (error) {
        if (!named(error, "NotFoundError", "NotReadableError")) throw error; // it is changing: the next look has it
      }
    }
    return { found, leftOut };
  }

  // -- changing -----------------------------------------------------------------------------------

  /** Refuses when the file is not what the other side thinks: somebody changed it meanwhile. */
  private async expect(path: string, expected: Entry | null) {
    const now = await this.now(path);
    // The empty file of a write that was cut short is where that write goes on.
    if (now && !expected && !isFolder(now.entry) && this.whose(path, { size: now.content.length, lastModified: now.modified }) === "ours")
      return null;
    if (now === null || expected === null ? now === expected : now.entry[0] === expected[0]) return now;
    throw new Changed(path);
  }

  /** The last look before a file is replaced or deleted, with nothing slow after it. */
  private async stillThere(path: string, expected: Entry): Promise<void> {
    const seen = await this.expect(path, expected);
    const { folder, name } = await this.parent(path);
    const file = await (await folder.getFileHandle(name)).getFile();
    if (file.size !== seen?.content.length || file.lastModified !== seen.modified) throw new Changed(path);
  }

  /** The empty file a browser wants under the name of a new one: the one a write that was cut short left, or another. */
  private async begin(path: string, folder: FileSystemDirectoryHandle, name: string): Promise<FileSystemFileHandle> {
    const there = await folder.getFileHandle(name).catch((error: unknown) => {
      if (named(error, "NotFoundError")) return null;
      throw error;
    });
    if (there) {
      if (this.whose(path, await there.getFile()) === "ours") return there;
      throw new Changed(path);
    }
    const at = Date.now();
    this.note(path, { path, at, made: null });
    const handle = await folder.getFileHandle(name, { create: true });
    const { size, lastModified } = await handle.getFile();
    if (size > 0) throw new Changed(path); // the user made it in that moment
    this.note(path, { path, at, made: lastModified });
    return handle;
  }

  /** `expected`: what is replaced, null for a new file. */
  private async place(path: string, content: Bytes, expected: Entry | null): Promise<void> {
    const digest = await sha256(content);
    const { folder, name } = await this.parent(path, expected === null);
    const handle = expected ? await folder.getFileHandle(name) : await this.begin(path, folder, name);
    let stream: FileSystemWritableFileStream | null = null;
    try {
      stream = await handle.createWritable();
      await stream.write(content);
      if (expected) await this.stillThere(path, expected);
      else if (this.whose(path, await handle.getFile()) !== "ours") throw new Changed(path);
      await stream.close();
      this.note(path, null);
    } catch (error) {
      await stream?.abort().catch(() => undefined);
      throw named(error, "NotFoundError") ? new Changed(path) : error;
    } finally {
      this.hashes.delete(path);
    }
    // Saved again by the user right after: it is theirs that counts, and the other side has to hear it.
    if ((await this.now(path))?.entry[0] !== digest) throw new Changed(path);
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
    const before = await this.expect(path, expected);
    if (before) await this.trash.keep(this.inside + path, before.content);
    await this.place(path, whole, expected);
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
    const now = await this.now(path);
    if (!now) return;
    if (!expected || now.entry[0] !== expected[0]) throw new Changed(path);
    const { folder, name } = await this.parent(path);
    if (isFolder(now.entry)) {
      await folder.removeEntry(name).catch((error: unknown) => {
        // Something this side leaves out is still in it.
        if (!named(error, "InvalidModificationError")) throw error;
      });
      return;
    }
    await this.trash.keep(this.inside + path, now.content);
    await this.stillThere(path, expected);
    await folder.removeEntry(name);
    this.hashes.delete(path);
  }

  async move(source: string, path: string, expected: Entry | null): Promise<void> {
    this.check(source, true);
    this.check(path, true);
    if (!expected || isFolder(expected)) throw new Refused("a folder is moved file by file");
    const file = await this.expect(source, expected);
    if (source.toLowerCase() === path.toLowerCase() && (await this.now(path)))
      throw new Refused("a page cannot change only the capitals of a name here");
    await this.expect(path, null);
    await this.place(path, file?.content ?? new Uint8Array(), null);
    // Where the user went on with the old one it stays, and so does the copy: they may have opened that by now.
    await this.stillThere(source, expected);
    const { folder, name } = await this.parent(source);
    await folder.removeEntry(name);
    this.hashes.delete(source);
  }
}
