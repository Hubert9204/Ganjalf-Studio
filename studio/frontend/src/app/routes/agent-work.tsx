// SPDX-License-Identifier: AGPL-3.0-only

import { createRoute, lazyRouteComponent } from "@tanstack/react-router";
import { requireAuth } from "../auth-guards";
import { Route as rootRoute } from "./__root";

const WorkPage = lazyRouteComponent(() => import("@/features/agent-work/work-page"), "WorkPage");

const text = (value: unknown): string | undefined =>
  // A plan's id can be all digits, which the URL parser reads as a number.
  typeof value === "string" || typeof value === "number" ? String(value) : undefined;

const LISTED = ["history", "processes", "memory", "benchmark"] as const;
type ListedView = (typeof LISTED)[number];

export const Route = createRoute({
  getParentRoute: () => rootRoute,
  path: "/agent-work",
  staticData: { titleKey: "shell.navigation.work" },
  // ?plan=<id> opens a plan, ?trace=<id> an execution, ?view= one of the lists.
  validateSearch: (
    search: Record<string, unknown>,
  ): { plan?: string; trace?: string; view?: ListedView } => {
    const plan = text(search.plan);
    const trace = text(search.trace);
    const { view } = search;
    return {
      ...(plan ? { plan } : {}),
      ...(trace ? { trace } : {}),
      ...(LISTED.includes(view as ListedView) ? { view: view as ListedView } : {}),
    };
  },
  beforeLoad: () => requireAuth(),
  component: WorkPage,
});
