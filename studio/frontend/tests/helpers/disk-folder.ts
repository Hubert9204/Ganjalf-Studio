// SPDX-License-Identifier: AGPL-3.0-only
// A folder of the disk with the interface a browser gives to a page (File System Access), for the tests.

import * as fs from "node:fs/promises";
import { join } from "node:path";

const missing = (name: string) => new DOMException(`${name} is not there`, "NotFoundError");
const other = (name: string) => new DOMException(`${name} is of another kind`, "TypeMismatchError");

async function kindOf(path: string): Promise<"file" | "directory" | null> {
  try {
    const about = await fs.lstat(path);
    return about.isDirectory() ? "directory" : about.isFile() ? "file" : null;
  } catch {
    return null;
  }
}

class DiskFile {
  readonly kind = "file";
  readonly name: string;
  readonly path: string;
  constructor(path: string, name: string) {
    this.path = path;
    this.name = name;
  }
  async getFile(): Promise<File> {
    try {
      const about = await fs.stat(this.path);
      return new File([await fs.readFile(this.path)], this.name, { lastModified: about.mtimeMs });
    } catch {
      throw missing(this.name);
    }
  }
  async createWritable() {
    const part = `${this.path}.crswap`;
    const pieces: Uint8Array[] = [];
    return {
      write: async (data: Uint8Array | Blob) => {
        pieces.push(data instanceof Blob ? new Uint8Array(await data.arrayBuffer()) : data);
      },
      close: async () => {
        await fs.writeFile(part, Buffer.concat(pieces));
        await fs.rename(part, this.path);
      },
      abort: async () => fs.rm(part, { force: true }),
    };
  }
}

export class DiskFolder {
  readonly kind = "directory";
  readonly name: string;
  readonly path: string;
  constructor(path: string, name = path.split("/").at(-1) as string) {
    this.path = path;
    this.name = name;
  }
  async isSameEntry(entry: DiskFolder): Promise<boolean> {
    return entry.path === this.path;
  }
  async *values(): AsyncGenerator<DiskFolder | DiskFile> {
    let names: string[];
    try {
      names = await fs.readdir(this.path);
    } catch {
      throw missing(this.name);
    }
    for (const name of names) {
      const path = join(this.path, name);
      const kind = await kindOf(path); // a link is not listed
      if (kind === "directory") yield new DiskFolder(path, name);
      else if (kind === "file" && !name.endsWith(".crswap")) yield new DiskFile(path, name);
    }
  }
  async *keys(): AsyncGenerator<string> {
    for await (const item of this.values()) yield item.name;
  }
  async getDirectoryHandle(name: string, { create = false } = {}): Promise<DiskFolder> {
    const path = join(this.path, name);
    const kind = await kindOf(path);
    if (kind === "file") throw other(name);
    if (!kind) {
      if (!create) throw missing(name);
      await fs.mkdir(path);
    }
    return new DiskFolder(path, name);
  }
  async getFileHandle(name: string, { create = false } = {}): Promise<DiskFile> {
    const path = join(this.path, name);
    const kind = await kindOf(path);
    if (kind === "directory") throw other(name);
    if (!kind) {
      if (!create) throw missing(name);
      await fs.writeFile(path, "");
    }
    return new DiskFile(path, name);
  }
  async removeEntry(name: string, { recursive = false } = {}): Promise<void> {
    const path = join(this.path, name);
    const kind = await kindOf(path);
    if (!kind) throw missing(name);
    if (kind === "file" || recursive) return fs.rm(path, { recursive });
    try {
      await fs.rmdir(path);
    } catch {
      throw new DOMException("not empty", "InvalidModificationError");
    }
  }
}

export const diskFolder = (path: string): FileSystemDirectoryHandle =>
  new DiskFolder(path) as unknown as FileSystemDirectoryHandle;
