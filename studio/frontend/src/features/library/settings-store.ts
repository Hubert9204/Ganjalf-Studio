// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { isAppPreview, isBuildLeftover, isFilmWorking } from "../../lib/build-leftovers.ts";
import type { LibraryTab } from "./search";

export const LIBRARY_SETTINGS_STORAGE_KEY = "unsloth_library_settings";
export const LIBRARY_VIEW_STORAGE_KEY = "unsloth_library_view";

type LibrarySort = "recent" | "oldest" | "name" | "size";
export type LibraryTabVisibility = "always" | "auto" | "hidden";

export interface LibrarySettings {
  cardSize: "small" | "medium" | "large";
  imageLayout: "masonry" | "square";
  showCardDates: boolean;
  sort: LibrarySort;
  startTab: "last" | "suggested" | "favorites" | "folders" | "all" | "chats";
  lastTab: LibraryTab;
  tabs: Record<LibraryTab, LibraryTabVisibility>;
  suggestedLimit: number;
  showChatAttachments: boolean;
  showChatToolFiles: boolean;
  showGeneratedMedia: boolean;
  showFineTunes: boolean;
  confirmDelete: boolean;
  imageInfoStamp: boolean;
}

export const DEFAULT_LIBRARY_SETTINGS: LibrarySettings = {
  cardSize: "medium",
  imageLayout: "masonry",
  showCardDates: true,
  sort: "recent",
  startTab: "suggested",
  lastTab: "suggested",
  tabs: {
    suggested: "always",
    favorites: "always",
    folders: "always",
    images: "always",
    videos: "auto",
    audio: "auto",
    models: "auto",
    all: "always",
    chats: "always",
  },
  suggestedLimit: 40,
  showChatAttachments: true,
  showChatToolFiles: true,
  showGeneratedMedia: true,
  showFineTunes: true,
  confirmDelete: true,
  // Opt-in: every download already carries the recipe in its metadata.
  imageInfoStamp: false,
};

export const SUGGESTED_LIMITS = [20, 40, 80] as const;

/** `max` per row down to `minWidth`; more only once every card can be `wideMinWidth`. */
export const CARD_COLUMNS: Record<
  LibrarySettings["cardSize"],
  { minWidth: number; max: number; wideMinWidth: number }
> = {
  small: { minWidth: 140, max: 6, wideMinWidth: 190 },
  medium: { minWidth: 170, max: 5, wideMinWidth: 225 },
  large: { minWidth: 210, max: 4, wideMinWidth: 275 },
};

export type LibraryView = "grid" | "list";

export const useLibraryViewStore = create<{
  view: LibraryView;
  setView: (view: LibraryView) => void;
}>()(
  persist(
    (set) => ({
      view: "grid",
      setView: (view) => set({ view }),
    }),
    { name: LIBRARY_VIEW_STORAGE_KEY },
  ),
);

interface LibrarySettingsState extends LibrarySettings {
  set: (patch: Partial<LibrarySettings>) => void;
  reset: () => void;
}

/** v1 had one mediaTabs switch for Images, Videos and Audio together; before v3, Fine-tunes
 * always showed; before v4, Images showed only once there were images; before v5, the info stamp
 * defaulted on, and a saved `true` cannot be told apart from that default. */
export function migrateLibrarySettings(persisted: unknown, version: number): Record<string, unknown> {
  const state = { ...(persisted as Record<string, unknown>) };
  if (version < 2) {
    const media = state.mediaTabs === "always" ? "always" : "auto";
    state.tabs = { ...DEFAULT_LIBRARY_SETTINGS.tabs, images: media, videos: media, audio: media };
    delete state.mediaTabs;
  }
  if (version < 3) {
    const tabs = state.tabs as Record<string, string> | undefined;
    if (tabs?.models === "always") state.tabs = { ...tabs, models: "auto" };
  }
  if (version < 4) {
    const tabs = state.tabs as Record<string, string> | undefined;
    if (tabs?.images === "auto") state.tabs = { ...tabs, images: "always" };
  }
  if (version < 5) {
    state.imageInfoStamp = false;
  }
  return state;
}

export const useLibrarySettingsStore = create<LibrarySettingsState>()(
  persist(
    (set) => ({
      ...DEFAULT_LIBRARY_SETTINGS,
      set: (patch) => set(patch),
      reset: () => set(DEFAULT_LIBRARY_SETTINGS),
    }),
    {
      name: LIBRARY_SETTINGS_STORAGE_KEY,
      version: 5,
      migrate: (persisted, version) =>
        migrateLibrarySettings(persisted, version) as unknown as LibrarySettingsState,
    },
  ),
);

const SOURCE_SETTING: Record<string, keyof LibrarySettings> = {
  attachment: "showChatAttachments",
  sandbox: "showChatToolFiles",
  image: "showGeneratedMedia",
  video: "showGeneratedMedia",
  audio: "showGeneratedMedia",
  model: "showFineTunes",
};

export function includedBySettings(itemId: string, settings: LibrarySettings): boolean {
  const key = SOURCE_SETTING[itemId.slice(0, itemId.indexOf(":"))];
  return !key || Boolean(settings[key]);
}

export type LibrarySortKey = "name" | "modified" | "size";
export type LibrarySortState = { key: LibrarySortKey; desc: boolean };

export type LibraryUrlSort = LibrarySort | "name-desc" | "size-asc";

export const SORT_STATES: Record<LibraryUrlSort, LibrarySortState> = {
  recent: { key: "modified", desc: true },
  oldest: { key: "modified", desc: false },
  name: { key: "name", desc: false },
  "name-desc": { key: "name", desc: true },
  size: { key: "size", desc: true },
  "size-asc": { key: "size", desc: false },
};

export const LIBRARY_URL_SORTS = Object.keys(SORT_STATES) as LibraryUrlSort[];

export function sortParam(state: LibrarySortState): LibraryUrlSort {
  return LIBRARY_URL_SORTS.find(
    (sort) => SORT_STATES[sort].key === state.key && SORT_STATES[sort].desc === state.desc,
  )!;
}

export function nextSort(current: LibrarySortState, key: LibrarySortKey): LibrarySortState {
  return current.key === key ? { key, desc: !current.desc } : { key, desc: key !== "name" };
}

type Sortable = { name: string; updatedAt: number; sizeBytes?: number | null };

export function lastActivity(item: { updatedAt: number; openedAt?: number | null }): number {
  return Math.max(item.updatedAt, item.openedAt ?? 0);
}

/** A file of a chat's folder, by its id (sandbox:<session>:<path>): whose folder, and where in it. */
function inChatFolder(id: string): { folder: string; path: string } | null {
  const [, folder, path] = /^sandbox:([^:]*):(.+)$/s.exec(id) ?? [];
  return path ? { folder, path } : null;
}

const MANY_ALIKE = 8;
/** What the numbered pictures of one folder have in common: "frames/f0012.png" is one of "frames/f#.png". */
function inSeries(id: string): string | null {
  const alike = id.replace(/\d+(?=\.(?:png|jpe?g|webp)$)/i, "#");
  return alike === id || !id.startsWith("sandbox:") ? null : alike;
}

/** What an engineering tool writes for its next call: the numbers it was given, the pins a program used. */
const isToolNote = (path: string): boolean =>
  /^(?:firmware|wiring|mechanics|fluids|thermal|circuits|hdl|kicad)\/[^/]+\/(?:model|wiring|pins|tests)\.json$|^firmware\/[^/]+\/(?:platformio\.ini|files\.txt)$/.test(path);

const GENERATED_COPY =
  /^assets\/generated\/(?:images|voice|music|video)\/(?<kind>image|voice|music|video)-(?<day>\d{8})-(?<time>\d{6})-\w+\.\w+$/;
/** The copy a film's project keeps of a picture, a line of the voice, a music or a clip made here: the thing itself is
 * there already, once. */
const isGeneratedCopy = (path: string): boolean =>
  GENERATED_COPY.test(path);

interface Made {
  id: string;
  createdAt?: number;
  contentType?: string;
}

const COPIED_WITHIN_MS = 60_000;
/** The pictures, voices and clips of the galleries that went into a film: made here, and copied into its project a
 * moment later, at the time that is in the name of the copy. */
function partsOfFilms(all: readonly Made[], films: ReadonlySet<string>): Set<string> {
  const parts = new Set<string>();
  const made = all.filter(({ id }) => !(id.startsWith("sandbox:") || id.startsWith("upload:")));
  for (const { id } of all) {
    const at = inChatFolder(id);
    const copy = at && films.has(at.folder) ? GENERATED_COPY.exec(at.path)?.groups : undefined;
    if (!copy) continue;
    const [y, mo, d, h, mi, s] = `${copy.day}${copy.time}`.match(/^(\d{4})(..)(..)(..)(..)(..)$/)?.slice(1).map(Number) ?? [];
    const when = Date.UTC(y, mo - 1, d, h, mi, s);
    const type = copy.kind === "voice" || copy.kind === "music" ? "audio/" : `${copy.kind}/`;
    let nearest: Made | undefined;
    let least = COPIED_WITHIN_MS;
    for (const one of made) {
      const apart = Math.abs((one.createdAt ?? Number.NaN) - when);
      if (!one.contentType?.startsWith(type) || parts.has(one.id) || !(apart <= least)) continue;
      nearest = one;
      least = apart;
    }
    if (nearest) parts.add(nearest.id);
  }
  return parts;
}

/** What Suggested shows by itself. What a compiler left in a chat's folder, and what a film is made of,
 * are under All: `all` says which folders have a film's project. */
export function worthSuggesting(
  all: readonly Made[],
): (item: { id: string }) => boolean {
  const films = new Set<string>();
  const series = new Map<string, number>();
  for (const { id } of all) {
    const at = inChatFolder(id);
    if (at?.path === "creative.json") films.add(at.folder);
    const one = inSeries(id);
    if (one) series.set(one, (series.get(one) ?? 0) + 1);
  }
  const parts = partsOfFilms(all, films);
  return ({ id }) => {
    const at = inChatFolder(id);
    if (!at) return !parts.has(id);
    if (isBuildLeftover(at.path) || isAppPreview(at.path) || isToolNote(at.path)) return false;
    // The frames of a film drawn one by one: twenty-five of them, and nothing else to be seen.
    if ((series.get(inSeries(id) ?? "") ?? 0) >= MANY_ALIKE) return false;
    return !(films.has(at.folder) && (isFilmWorking(at.path) || isGeneratedCopy(at.path)));
  };
}

/** Last activity, with `openedAt` from before this visit for the items in `openedBefore`. */
export function activityBeforeVisit(
  item: { id: string; updatedAt: number; openedAt?: number | null },
  openedBefore: ReadonlyMap<string, number | null>,
): number {
  const openedAt = openedBefore.has(item.id) ? openedBefore.get(item.id) : item.openedAt;
  return lastActivity({ updatedAt: item.updatedAt, openedAt });
}

export function compareBySort({ key, desc }: LibrarySortState): (a: Sortable, b: Sortable) => number {
  const ascending =
    key === "name"
      ? (a: Sortable, b: Sortable) => a.name.localeCompare(b.name, undefined, { numeric: true })
      : key === "size"
        ? (a: Sortable, b: Sortable) => (a.sizeBytes ?? -1) - (b.sizeBytes ?? -1)
        : (a: Sortable, b: Sortable) => a.updatedAt - b.updatedAt;
  return desc ? (a, b) => ascending(b, a) : ascending;
}

export const useLibraryVisitStore = create<{ visit: number; restart: () => void }>((set) => ({
  visit: 0,
  restart: () => set((state) => ({ visit: state.visit + 1 })),
}));
