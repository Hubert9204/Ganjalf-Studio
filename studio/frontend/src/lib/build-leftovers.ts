// SPDX-License-Identifier: AGPL-3.0-only

/** What a compiler leaves behind: kept, but never the first thing to show to somebody. */
const BUILD_LEFTOVER_RE = /\.(o|obj|cf|pyc|class|gch|aux)$/i;

export function isBuildLeftover(name: string): boolean {
  return BUILD_LEFTOVER_RE.test(name);
}
