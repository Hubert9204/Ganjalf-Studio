// SPDX-License-Identifier: AGPL-3.0-only
/** Ganjalf: which applications can be installed together, and what the queue on the server says. */

export interface Installable {
  app: string;
  available: boolean;
  installed?: boolean;
  installable?: boolean;
  checking?: boolean;
  installing?: unknown;
}
export interface Installs {
  now: string | null;
  waiting: string[];
  done: string[];
  failed: Record<string, string>;
  running: boolean;
}

/** FilmCraft may come from the system: then there is nothing to install. */
export function canInstall(app: Installable): boolean {
  if (app.checking || app.installing) return false;
  return app.app === "filmcraft" ? !app.available : Boolean(app.installable && !app.installed);
}

/** What "Install all" means now. The realistic models need the game tools, which the same request brings. */
export function toInstall(apps: readonly Installable[], installs: Installs | null): string[] {
  const queued = new Set([installs?.now, ...(installs?.waiting ?? [])]);
  const kit = apps.find((app) => app.app === "gamekit");
  const kitComes = kit !== undefined && (canInstall(kit) || Boolean(kit.installing) || queued.has("gamekit"));
  return apps
    .filter((app) => !queued.has(app.app))
    .filter((app) => canInstall(app) || (app.app === "gamekit-real" && kitComes && !app.checking && !app.installing && !app.installed))
    .map((app) => app.app);
}

/** The chosen ones that can still be installed, in the order of the list. */
export function chosen(possible: readonly string[], selected: ReadonlySet<string>): string[] {
  return possible.filter((app) => selected.has(app));
}
