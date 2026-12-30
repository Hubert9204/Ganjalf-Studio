// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import assert from "node:assert/strict";
import test from "node:test";

import {
  embeddedBlobType,
  itemVersion,
  libraryFileName,
  libraryFileType,
  streamsPreview,
  uniqueFileNames,
} from "../src/features/library/file-name.ts";
import { formatCardTime } from "../src/features/library/format.ts";
import { decodeNote, encodeNote } from "../src/features/library/note-text.ts";
import {
  acquireObjectUrl,
  cachedObjectUrlCount,
  clearCachedObjectUrls,
} from "../src/features/library/object-url-cache.ts";
import { parentFolder } from "../src/features/library/paths.ts";
import { isLoopbackHost, revealLabelFor } from "../src/features/library/reveal-label.ts";
import {
  DEFAULT_LIBRARY_SETTINGS,
  type LibrarySortKey,
  SORT_STATES,
  activityBeforeVisit,
  compareBySort,
  includedBySettings,
  lastActivity,
  migrateLibrarySettings,
  nextSort,
  sortParam,
  worthSuggesting,
} from "../src/features/library/settings-store.ts";
import { readSrc } from "./helpers/kit.ts";

function table<A extends unknown[], O>(name: string, run: (...args: A) => O, rows: [A, O][]) {
  test(name, () => {
    for (const [args, expected] of rows) assert.deepEqual(run(...args), expected, String(args));
  });
}

const fileName = (name: string, file?: string, textOnly?: boolean) =>
  libraryFileName({ name, fileName: file, textOnly });

table("a renamed item saves under a name every OS takes, with its file's extension", fileName, [
  [["Q3 report", "report.pdf"], "Q3 report.pdf"],
  [["notes.v2", "notes.md"], "notes.v2.md"],
  [["script.PY", "script.py"], "script.PY"],
  [['a<b>c:d"e/f\\g|h?i*j', "x.txt"], "a_b_c_d_e_f_g_h_i_j.txt"],
  [["tab\there\u0007", "x.md"], "tab_here_.md"],
  [["draft. . .", "draft.md"], "draft.md"],
  [["../../etc/passwd", "a.txt"], ".._.._etc_passwd.txt"],
  [["CON", "con.txt"], "_CON.txt"],
  [["nul.backup", "x.txt"], "_nul.backup.txt"],
  [["com1", "a.py"], "_com1.py"],
  [["console", "a.py"], "console.py"],
  [["", "image.png"], "file.png"],
  [["...", "image.png"], "file.png"],
  [[".env", ".env"], ".env"],
  [["paper.pdf", undefined, true], "paper.pdf.txt"],
  [["notes.txt", undefined, true], "notes.txt"],
  [["x".repeat(400), "a.jsonl"], `${"x".repeat(194)}.jsonl`],
  [["字".repeat(200), "a.txt"], `${"字".repeat(65)}.txt`],
  [["😀".repeat(100), "a.png"], `${"😀".repeat(49)}.png`],
]);

test("an item's version changes with its size, as an attachment rewritten in place keeps its time", () => {
  const item = { id: "attachment:m:a", updatedAt: 5, sizeBytes: 10 };
  assert.notEqual(itemVersion(item), itemVersion({ ...item, sizeBytes: 11 }));
  assert.notEqual(itemVersion(item), itemVersion({ ...item, updatedAt: 6 }));
  assert.equal(itemVersion({ ...item, sizeBytes: null }), "attachment:m:a@5.");
});

test("a folder that is gone sends its view back to where it was, or to Folders", () => {
  const page = readSrc("features/library/library-page.tsx");
  const start = page.indexOf("const folderGone =");
  const effect = page.slice(start, page.indexOf("}, [folderGone", start));
  for (const line of [
    'status === "ready" && folderId !== null && currentFolder === null',
    "parentOfOpen && folderById.has(parentOfOpen) ? parentOfOpen : undefined",
    'go({ folder: parent, show: "folders" }, true);',
  ]) {
    assert.ok(effect.includes(line), line);
  }
});

test("names in one download are made unique, ignoring case", () => {
  assert.deepEqual(
    uniqueFileNames(["a.txt", "A.txt", "a.txt", "b", "b", "a (2).txt"]),
    ["a.txt", "A (2).txt", "a (3).txt", "b", "b (2)", "a (2) (2).txt"],
  );
});

table("a file the server types opaquely gets a type from its extension", libraryFileType, [
  [["run.py", ""], "text/plain"],
  [["run.py", "application/octet-stream"], "text/plain"],
  [["photo.JPG", ""], "image/jpeg"],
  [["blob.bin", ""], "application/octet-stream"],
  [["run.py", "text/x-python; charset=utf-8"], "text/x-python"],
]);

table("nothing embedded directly is typed as a scriptable document", embeddedBlobType, [
  [["image", "image/svg+xml"], "application/octet-stream"],
  [["image", "text/html"], "application/octet-stream"],
  [["image", "image/png"], "image/png"],
  [["video", "video/mp4"], "video/mp4"],
  [["audio", "video/mp4"], "application/octet-stream"],
]);

test("audio and video with a file of their own stream; the rest keep a blob", () => {
  for (const id of ["upload:abc", "audio:a1", "video:v1", "sandbox:t-1:out/song.mp3"]) {
    assert.ok(streamsPreview(id, "audio") && streamsPreview(id, "video"), id);
  }
  for (const [id, body] of [
    ["attachment:m:a", "video"], ["upload:abc", "image"], ["upload:abc", "pdf"], ["upload:abc", null],
    ["model:training:/x", "video"], ["upload", "video"], [":upload", "video"],
  ] as const) {
    assert.equal(streamsPreview(id, body), false, `${id} ${body}`);
  }
});

const utf8 = (text: string) => new TextEncoder().encode(text);
const bytes = (...values: number[]) => new Uint8Array(values);
const utf16le = (text: string) =>
  bytes(0xff, 0xfe, ...[...text].flatMap((c) => [c.charCodeAt(0) & 0xff, c.charCodeAt(0) >> 8]));

test("notes decode by their BOM and save back in the same shape", () => {
  const cases: [Uint8Array, string, string, boolean, string, string, string][] = [
    [utf8("héllo\nworld\n"), "héllo\nworld\n", "utf-8", false, "\n", "héllo\n", "héllo\n"],
    [utf8("a\r\nb\r\nc"), "a\nb\nc", "utf-8", false, "\r\n", "a\nb\r\nc", "a\r\nb\r\nc"],
    [bytes(0xef, 0xbb, 0xbf, ...utf8("hi")), "hi", "utf-8", true, "\n", "hi!", "\uFEFFhi!"],
    [utf16le("Write-Host\r\n"), "Write-Host\n", "utf-16le", true, "\r\n", "x\n", "\uFEFFx\r\n"],
    [bytes(0xfe, 0xff, 0x00, 0x41, 0x00, 0x42), "AB", "utf-16be", true, "\n", "AB", "\uFEFFAB"],
  ];
  for (const [input, text, encoding, bom, eol, edit, saved] of cases) {
    const note = decodeNote(input);
    assert.deepEqual(note, { text, format: { encoding, bom, eol }, readOnlyReason: null });
    assert.equal(encodeNote(edit, note.format), saved);
  }
});

test("a note that would not save back as it was opens read-only", () => {
  assert.equal(decodeNote(bytes(0xff, 0xfe, 0x00, 0xd8)).readOnlyReason, "utf16");
  const legacy = decodeNote(bytes(0x63, 0x61, 0x66, 0xe9));
  assert.ok(legacy.readOnlyReason === "notUtf8" && legacy.text.startsWith("caf"));
  const cut = decodeNote(utf8("ab€").subarray(0, 4), true);
  assert.deepEqual([cut.text, cut.readOnlyReason], ["ab", null]);
});

test("every spelling of this machine counts as local, and nothing else does", () => {
  const local = "localhost LOCALHOST studio.localhost 127.0.0.1 127.1.2.3 [::1] ::1 0.0.0.0 [::]";
  const remote = "192.168.1.20 studio.example.com localhost.example.com 128.0.0.1 [::2]";
  for (const host of [...local.split(" "), "[::ffff:127.0.0.1]", "[::ffff:7f00:1]"]) {
    assert.equal(isLoopbackHost(host), true, host);
  }
  for (const host of remote.split(" ")) assert.equal(isLoopbackHost(host), false, host);
});

table("Reveal is named by the server's file manager, else by its platform", revealLabelFor, [
  [["finder", "mac"], "library.reveal.finder"],
  [["explorer", "windows"], "library.reveal.explorer"],
  [["explorer", "linux"], "library.reveal.explorer"],
  [["files", "linux"], "library.reveal.files"],
  [[null, "linux"], null],
  [[undefined, "mac"], "library.reveal.finder"],
  [[undefined, "windows"], "library.reveal.explorer"],
  [[undefined, "linux"], "library.reveal.files"],
]);

const revoked = new Set<string>();
const realRevoke = URL.revokeObjectURL.bind(URL);
URL.revokeObjectURL = (url: string) => {
  revoked.add(url);
  realRevoke(url);
};
const blob = () => Promise.resolve(new Blob(["x"]));
async function fill(prefix: string, count: number) {
  for (let i = 0; i < count; i++) {
    const held = acquireObjectUrl(`${prefix}-${i}`, blob);
    await held.url;
    held.release();
  }
}

test("a held URL survives the count cap, and goes once released", async () => {
  clearCachedObjectUrls();
  let finish!: (value: Blob) => void;
  const pending = acquireObjectUrl("pending", () => new Promise((resolve) => (finish = resolve)));
  await fill("item", 310);
  finish(new Blob(["late"]));
  const url = await pending.url;
  assert.ok(!revoked.has(url) && cachedObjectUrlCount() <= 300);
  pending.release();
  await fill("one-more", 1);
  assert.ok(revoked.has(url));
});

test("a hit is the same URL, and stays valid while anyone holds it", async () => {
  clearCachedObjectUrls();
  const first = acquireObjectUrl("same", blob);
  const second = acquireObjectUrl("same", () => Promise.reject(new Error("not refetched")));
  const url = await first.url;
  assert.equal(await second.url, url);
  first.release();
  await fill("filler", 305);
  assert.ok(!revoked.has(url));
  second.release();
});

// A Wednesday afternoon, local time. ICU may put a narrow no-break space before AM.
const now = new Date(2026, 8, 23, 15, 0).getTime();
const at = (month: number, day: number, year = 2026) => new Date(year, month, day, 10, 30).getTime();
const cardTime = (ts: number, locale: Parameters<typeof formatCardTime>[1]) =>
  formatCardTime(ts, locale, now).replace(/\s/g, " ");

table("card times read in the app's language; a time ahead of this clock shows its date", cardTime, [
  [[at(8, 22), "en"], "Yesterday"],
  [[at(8, 22), "de"], "Gestern"],
  [[at(8, 22), "fr"], "Hier"],
  [[at(8, 22), "ja"], "昨日"],
  [[at(8, 20), "en"], "Sunday"],
  [[at(8, 20), "es"], "domingo"],
  [[at(8, 23), "en"], "10:30 AM"],
  [[at(7, 1), "en"], "Aug 1"],
  [[at(7, 1, 2025), "en"], "Aug 1, 2025"],
  [[at(8, 25), "en"], "Sep 25"],
  [[at(0, 2, 2027), "en"], "Jan 2, 2027"],
  [[Number.NaN, "en"], ""],
]);

table("the folder picker starts in the folder above, drive and share roots included", parentFolder, [
  [["/Users/me/Pictures/Unsloth Images"], "/Users/me/Pictures"],
  [["/Unsloth Images"], "/"],
  [["/Users/me/Pictures/"], "/Users/me"],
  [["D:\\Unsloth Images"], "D:\\"],
  [["D:/Unsloth Images"], "D:/"],
  [["C:\\Users\\me\\Unsloth"], "C:\\Users\\me"],
  [["\\\\server\\share\\Unsloth Images"], "\\\\server\\share\\"],
  [["\\\\server\\share\\a\\b"], "\\\\server\\share\\a"],
  [["/"], undefined],
  [["D:\\"], undefined],
  [["\\\\server\\share"], undefined],
  [["relative"], undefined],
  [[""], undefined],
]);

const hidden = { ...DEFAULT_LIBRARY_SETTINGS, showChatAttachments: false, showFineTunes: false };
const included = (id: string, more?: Partial<typeof hidden>) => includedBySettings(id, { ...hidden, ...more });

table("sources hidden in settings drop out, Library uploads always stay", included, [
  [["upload:abc"], true],
  [["attachment:m:a"], false],
  [["model:training:/runs/x"], false],
  [["sandbox:t:out.csv"], true],
  [["image:1", { showGeneratedMedia: false }], false],
]);

const sortable = [
  { name: "b 10", updatedAt: 2, sizeBytes: 5 },
  { name: "b 9", updatedAt: 3, sizeBytes: null },
  { name: "a", updatedAt: 1, sizeBytes: 50 },
];
const sortedNames = (sort: keyof typeof SORT_STATES) =>
  [...sortable].sort(compareBySort(SORT_STATES[sort])).map((item) => item.name);

table("sort orders by recency, name and size", sortedNames, [
  [["recent"], ["b 9", "b 10", "a"]],
  [["oldest"], ["a", "b 10", "b 9"]],
  [["name"], ["a", "b 9", "b 10"]],
  [["size"], ["a", "b 10", "b 9"]],
]);

table("a column click flips its direction or starts a new column naturally", (key: LibrarySortKey) => nextSort(SORT_STATES.size, key), [
  [["size"], { key: "size", desc: false }],
  [["name"], { key: "name", desc: false }],
  [["modified"], { key: "modified", desc: true }],
]);

table("last activity is the later of modified and opened", lastActivity, [
  [[{ updatedAt: 5, openedAt: null }], 5],
  [[{ updatedAt: 5, openedAt: 9 }], 9],
  [[{ updatedAt: 9, openedAt: 5 }], 9],
]);

test("an item opened during the visit keeps its earlier activity", () => {
  const openedBefore = new Map<string, number | null>([["a", 3], ["b", null]]);
  assert.equal(activityBeforeVisit({ id: "a", updatedAt: 1, openedAt: 50 }, openedBefore), 3);
  assert.equal(activityBeforeVisit({ id: "b", updatedAt: 2, openedAt: 50 }, openedBefore), 2);
  assert.equal(activityBeforeVisit({ id: "a", updatedAt: 40, openedAt: 50 }, openedBefore), 40);
  assert.equal(activityBeforeVisit({ id: "c", updatedAt: 1, openedAt: 50 }, openedBefore), 50);
});

test("every column order has a ?sort value that reads back the same", () => {
  for (const key of ["name", "modified", "size"] as const) {
    for (const desc of [true, false]) assert.deepEqual(SORT_STATES[sortParam({ key, desc })], { key, desc });
  }
});

test("the v1 media switch becomes one setting per tab", () => {
  const migrated = migrateLibrarySettings({ mediaTabs: "always", sort: "name" }, 1);
  assert.equal(migrated.mediaTabs, undefined);
  assert.equal(migrated.sort, "name");
  const media = { images: "always", videos: "always", audio: "always" };
  assert.deepEqual(migrated.tabs, { ...DEFAULT_LIBRARY_SETTINGS.tabs, ...media });
});

test("an empty Fine-tunes tab hides by default, and for settings saved before that", () => {
  assert.equal(DEFAULT_LIBRARY_SETTINGS.tabs.models, "auto");
  const saved = { ...DEFAULT_LIBRARY_SETTINGS.tabs, models: "always" };
  assert.equal((migrateLibrarySettings({ tabs: saved }, 2).tabs as typeof saved).models, "auto");
  const hidden = { ...saved, models: "hidden" };
  assert.equal((migrateLibrarySettings({ tabs: hidden }, 2).tabs as typeof saved).models, "hidden");
});

test("the Images tab shows by default, and for settings saved before that", () => {
  assert.equal(DEFAULT_LIBRARY_SETTINGS.tabs.images, "always");
  const saved = { ...DEFAULT_LIBRARY_SETTINGS.tabs, images: "auto" };
  assert.equal((migrateLibrarySettings({ tabs: saved }, 3).tabs as typeof saved).images, "always");
  const hidden = { ...saved, images: "hidden" };
  assert.equal((migrateLibrarySettings({ tabs: hidden }, 3).tabs as typeof saved).images, "hidden");
  assert.equal((migrateLibrarySettings({ mediaTabs: "auto" }, 1).tabs as typeof saved).images, "always");
  assert.equal((migrateLibrarySettings({ mediaTabs: "auto" }, 1).tabs as typeof saved).videos, "auto");
});

test("the info stamp is off by default, and for settings saved before that", () => {
  assert.equal(DEFAULT_LIBRARY_SETTINGS.imageInfoStamp, false);
  assert.equal(migrateLibrarySettings({ imageInfoStamp: true }, 4).imageInfoStamp, false);
  assert.equal(migrateLibrarySettings({ mediaTabs: "auto" }, 1).imageInfoStamp, false);
  assert.equal(migrateLibrarySettings({ imageInfoStamp: true }, 5).imageInfoStamp, true);
});

test("a card's date shows on hover, on keyboard focus and always on touch", () => {
  const date = /"([^"]*)",\s*\)}\s*>\s*\{formatCardTime/.exec(readSrc("features/library/components/library-cards.tsx"))?.[1].split(" ");
  for (const reveal of [
    "group-hover/library-card:opacity-100",
    // keyboard focus: the card sets --card-time-opacity with its own has-[:focus-visible]
    "opacity-[var(--card-time-opacity,0)]",
    "pointer-coarse:opacity-100",
  ]) {
    assert.ok(date?.includes(reveal), reveal);
  }
  assert.match(readSrc("features/library/components/library-cards.tsx"), /className="group\/library-card has-\[:focus-visible\]:\[--card-time-opacity:1\] relative"/);
});

test("a moved folder's files are read again by the galleries and the Library", () => {
  const move = /async function move\([\s\S]*?\n {2}\}\n/.exec(readSrc("features/settings/tabs/library-tab.tsx"))?.[0] ?? "";
  assert.match(move, /notifyGalleryChanged\(location\.key\)/);
  assert.match(move, /useLibraryStore\.getState\(\)[\s\S]*\.refresh\(\)/);
});

const chatFile = (path: string, folder = "project-a") => ({ id: `sandbox:${folder}:${path}` });
const suggested = (items: { id: string }[]) =>
  items.filter(worthSuggesting(items)).map((item) => item.id.replace(/^sandbox:[^:]*:/, ""));

test("Suggested leaves out what a compiler left in a chat's folder", () => {
  const items = [
    chatFile("Invito_Compleanno.pdf"),
    chatFile("e~sqrt16_tb_wave.o"),
    chatFile("sim/work-obj08.cf"),
    chatFile("sqrt16.vhd"),
    // Fifteen of these for a leaflet of four pages.
    chatFile("assets/generated/suite/preview-1798590350062982753-1.png"),
    // Uploaded by the user: theirs, whatever it is.
    { id: "upload:firmware.o" },
  ];
  assert.deepEqual(suggested(items), ["Invito_Compleanno.pdf", "sqrt16.vhd", "upload:firmware.o"]);
});

test("Suggested leaves out the notes an engineering tool keeps for itself", () => {
  const items = [
    chatFile("firmware/cantina/platformio.ini"),
    chatFile("firmware/cantina/pins.json"),
    chatFile("firmware/cantina/tests.json"),
    chatFile("firmware/cantina/files.txt"),
    chatFile("firmware/cantina/src/main.cpp"),
    chatFile("wiring/cantina/wiring.json"),
    chatFile("wiring/cantina/cantina.png"),
    chatFile("mechanics/beam/model.json"),
    // Somebody's own.
    chatFile("model.json"),
    chatFile("app/tests.json"),
    chatFile("files.txt"),
  ];
  assert.deepEqual(suggested(items), [
    "firmware/cantina/src/main.cpp",
    "wiring/cantina/cantina.png",
    "model.json",
    "app/tests.json",
    "files.txt",
  ]);
});

test("Suggested shows the films delivered and not what they are made of", () => {
  const items = [
    chatFile("creative.json"),
    chatFile("storyboard.md"),
    chatFile("timeline/main.media.json"),
    chatFile("renders/variants/vertical/manifest.json"),
    chatFile("renders/cards/3f.mp4"),
    chatFile("qc/frames/scene-1.png"),
    chatFile("deliver/variants/lume-1080x1920-v1.mp4"),
    chatFile("deliver/lume.mp4"),
    chatFile("assets/generated/candle.png"),
    // Seen live: every picture twice, the one of the gallery and the project's copy of it.
    chatFile("assets/generated/images/image-20261230-153405-402823.png"),
    // And seven lines of a voice, twice each, before anything else.
    chatFile("assets/generated/voice/voice-20261230-185501-44e6fd.wav"),
    chatFile("assets/generated/music/music-20261230-185501-44e6fd.wav"),
    chatFile("assets/generated/video/video-20261230-185501-44e6fd.mp4"),
    // The same names in a folder that has no film are somebody's own.
    chatFile("renders/kitchen.png", "chat-b"),
    chatFile("qc/notes.md", "chat-b"),
  ];
  assert.deepEqual(suggested(items), [
    "deliver/variants/lume-1080x1920-v1.mp4",
    "deliver/lume.mp4",
    "assets/generated/candle.png",
    "renders/kitchen.png",
    "qc/notes.md",
  ]);
});

test("Suggested leaves out the voices and pictures that went into a film", () => {
  // Seen live: fourteen lines of a voice beside one film.
  const at = Date.UTC(2026, 11, 30, 18, 55, 1);
  const items = [
    { ...chatFile("creative.json"), createdAt: at },
    chatFile("assets/generated/voice/voice-20261230-185501-44e6fd.wav"),
    chatFile("assets/generated/voice/voice-20261230-185510-54e6fd.wav"),
    chatFile("assets/generated/images/image-20261230-185501-64e6fd.png"),
    { id: "audio:line-1", createdAt: at - 2000, contentType: "audio/wav" },
    { id: "audio:line-2", createdAt: at + 7000, contentType: "audio/wav" },
    { id: "image:scene", createdAt: at - 4000, contentType: "image/png" },
    // One more than the copies, one of another hour, one of the user's: they are not of the film.
    { id: "audio:mine", createdAt: at + 40_000, contentType: "audio/wav" },
    { id: "audio:before", createdAt: at - 3_600_000, contentType: "audio/wav" },
    { id: "upload:song.wav", createdAt: at, contentType: "audio/wav" },
    chatFile("deliver/lume.mp4"),
    // A copy in a folder that has no film.
    chatFile("assets/generated/music/music-20261230-120000-44e6fd.wav", "chat-b"),
    { id: "audio:tune", createdAt: Date.UTC(2026, 11, 30, 12), contentType: "audio/wav" },
  ];
  assert.deepEqual(suggested(items), [
    "audio:mine",
    "audio:before",
    "upload:song.wav",
    "deliver/lume.mp4",
    "assets/generated/music/music-20261230-120000-44e6fd.wav",
    "audio:tune",
  ]);
});

test("Suggested leaves out the numbered frames of a film, and keeps a few numbered pictures", () => {
  const frames = Array.from({ length: 25 }, (_, n) => chatFile(`frames/f${String(n).padStart(4, "0")}.png`));
  const items = [
    ...frames,
    chatFile("tweeter.mp4"),
    chatFile("figura-1.png"),
    chatFile("figura-2.png"),
    // As many, and uploaded by the user.
    ...Array.from({ length: 9 }, (_, n) => ({ id: `upload:foto${n}.jpg` })),
  ];
  assert.deepEqual(suggested(items).slice(0, 4), ["tweeter.mp4", "figura-1.png", "figura-2.png", "upload:foto0.jpg"]);
  assert.equal(suggested(items).length, 12);
});
