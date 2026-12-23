// SPDX-License-Identifier: AGPL-3.0-only

import type { SidebarNavItemId } from "@/features/settings";
import type { TranslationKey } from "@/i18n";

/** The sidebar's sections, in the order they are drawn. Settings has its own rows, not ids. */
export const NAV_GROUPS = [
  {
    id: "chat",
    label: "shell.navSections.chat",
    items: ["work", "tasks", "projects"],
  },
  {
    id: "models",
    label: "shell.navSections.models",
    items: ["hub", "api", "export"],
  },
  {
    id: "tools",
    label: "shell.navSections.tools",
    items: ["library", "images", "video", "audio", "translate"],
  },
] as const satisfies readonly {
  id: string;
  label: TranslationKey;
  items: readonly SidebarNavItemId[];
}[];

type NavGroup = (typeof NAV_GROUPS)[number];

export function navGroupOf(id: SidebarNavItemId): NavGroup {
  return (
    NAV_GROUPS.find((group) =>
      (group.items as readonly SidebarNavItemId[]).includes(id),
    ) ?? NAV_GROUPS[NAV_GROUPS.length - 1]
  );
}

/** Rows gathered by section. Inside a section they keep the order the user arranged. */
export function groupNavRows<Row extends { id: SidebarNavItemId }>(
  rows: readonly Row[],
): Row[] {
  return NAV_GROUPS.flatMap((group) =>
    rows.filter((row) => navGroupOf(row.id) === group),
  );
}

/** The heading a row opens with, or null when the row above is of the same section. */
export function navHeadingAt(
  ids: readonly SidebarNavItemId[],
  index: number,
): TranslationKey | null {
  const group = navGroupOf(ids[index]);
  return index > 0 && navGroupOf(ids[index - 1]) === group ? null : group.label;
}
