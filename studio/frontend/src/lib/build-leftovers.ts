// SPDX-License-Identifier: AGPL-3.0-only

/** What a compiler leaves behind: kept, but never the first thing to show to somebody. */
const BUILD_LEFTOVER_RE = /\.(o|obj|cf|pyc|class|gch|aux)$/i;

export function isBuildLeftover(name: string): boolean {
  return BUILD_LEFTOVER_RE.test(name);
}

/** The picture an ArtCraft app shows of its page after each call (suite.py, _preview). */
const APP_PREVIEW_RE = /(?:^|\/)assets\/generated\/suite\/preview-\d+-\d+\.png$/;

export function isAppPreview(path: string): boolean {
  return APP_PREVIEW_RE.test(path);
}

/** Where a film's project keeps what it is made of: its cuts, its drafts, its checks and its own files.
 * What it delivers is in deliver/, and its pictures, clips and music are in assets/. */
const FILM_WORKINGS_RE = /^(?:(?:timeline|apps|renders|qc)\/|creative\.json$|storyboard\.md$)/;

export function isFilmWorking(pathInProject: string): boolean {
  return FILM_WORKINGS_RE.test(pathInProject);
}
