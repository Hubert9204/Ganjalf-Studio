// SPDX-License-Identifier: AGPL-3.0-only

// Ganjalf: a folder of this device, file by file, to copy into a project with its subfolders. Unlike a folder of
// documents (dropped-folders.ts) nothing is judged by its kind: the files of a project name each other.

/** More than these are a folder of packages or a whole disk, one request each. */
export const MAX_WORKING_FILES = 5000;

// What a command makes again, or is only of use to the computer it is on. In step with SKIP_DIRS and SKIP_FILES of
// ganjalf_device.py, plus .git: its hooks and settings would run commands, and a half of it is of no use.
const LEFT_OUT = new Set(
  (
    ".git node_modules .venv venv __pycache__ .pytest_cache .mypy_cache .ruff_cache .tox .nox .gradle " +
    ".parcel-cache .turbo .next .nuxt .svelte-kit .terraform unsloth-tmp .unsloth_tool_output " +
    ".unsloth-packages .cache .npm .unsloth_attachments .ganjalf-copy $recycle.bin .trash .spotlight-v100 .fseventsd"
  ).split(" "),
);
const LEFT_OUT_FILES = new Set([".ds_store", "thumbs.db", "desktop.ini", ".unsloth_sandbox", ".unsloth_sandbox_remap.json"]);

export interface WorkingFile {
  file: File;
  /** Where it goes in the project, with slashes. */
  path: string;
}

export interface WorkingFolder {
  name: string;
  files: WorkingFile[];
  leftOut: number;
}

/** ``inside``: under a folder of its own name, for a project that already has files; else its content is the project. */
export function workingFolder(list: Iterable<File>, inside: boolean): WorkingFolder {
  const files: WorkingFile[] = [];
  let name = "";
  let leftOut = 0;
  for (const file of list) {
    const parts = (file.webkitRelativePath || file.name).split("/");
    const top = parts.length > 1 ? parts[0] : "";
    name ||= top;
    const within = top ? parts.slice(1) : parts;
    const last = within[within.length - 1].toLowerCase();
    if (within.slice(0, -1).some((part) => LEFT_OUT.has(part.toLowerCase())) || LEFT_OUT_FILES.has(last)) {
      leftOut += 1;
      continue;
    }
    files.push({ file, path: (inside && top ? [top, ...within] : within).join("/") });
  }
  return { name, files, leftOut };
}

type Send = (file: WorkingFile, overwrite: boolean) => Promise<unknown>;

export interface Copied {
  copied: number;
  /** Already in the project and not replaced. */
  there: WorkingFile[];
  failed: { path: string; reason: string }[];
}

const AT_ONCE = 4;
const PAUSES = [1000, 3000];

const statusOf = (error: unknown): number | undefined =>
  (error as { status?: number } | null)?.status;

/** Several at a time, each tried again when the line drops: one lost file of a project is a project that does not run. */
export async function copyAll(
  files: readonly WorkingFile[],
  send: Send,
  options: {
    overwrite?: boolean;
    /** The project had no files before: a name that is taken is one of these, sent a moment ago. */
    fresh?: boolean;
    signal?: AbortSignal;
    onProgress?: (done: number) => void;
    wait?: (ms: number) => Promise<void>;
  } = {},
): Promise<Copied> {
  const { overwrite = false, fresh = false, signal, onProgress } = options;
  const wait = options.wait ?? ((ms) => new Promise((resolve) => setTimeout(resolve, ms)));
  const result: Copied = { copied: 0, there: [], failed: [] };
  let next = 0;
  let done = 0;

  async function one(file: WorkingFile): Promise<void> {
    for (let turn = 0; ; turn += 1) {
      try {
        await send(file, overwrite);
        result.copied += 1;
        return;
      } catch (error) {
        const status = statusOf(error);
        // The first try had arrived, and only its answer was lost.
        if (status === 409 && turn > 0 && fresh) {
          result.copied += 1;
          return;
        }
        if (status === 409 && !overwrite) {
          result.there.push(file);
          return;
        }
        const passing = status === undefined || status === 429 || status >= 500;
        if (!passing || turn >= PAUSES.length || signal?.aborted) {
          result.failed.push({
            path: file.path,
            reason: error instanceof Error ? error.message : String(error),
          });
          return;
        }
        await wait(PAUSES[turn]);
      }
    }
  }

  async function worker(): Promise<void> {
    while (next < files.length && !signal?.aborted) {
      const file = files[next];
      next += 1;
      await one(file);
      done += 1;
      onProgress?.(done);
    }
  }

  await Promise.all(Array.from({ length: Math.min(AT_ONCE, files.length) }, worker));
  return result;
}
