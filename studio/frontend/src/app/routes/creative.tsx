// SPDX-License-Identifier: AGPL-3.0-only
import { createRoute, lazyRouteComponent } from "@tanstack/react-router";
import { requireAuth } from "../auth-guards";
import { Route as rootRoute } from "./__root";

export const Route = createRoute({
  getParentRoute: () => rootRoute,
  path: "/creative/$projectId",
  beforeLoad: () => requireAuth(),
  component: lazyRouteComponent(() => import("@/features/creative/creative-page"), "CreativePage"),
});

/** Every creative project, and the applications they share. */
export const HomeRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/creative",
  staticData: { titleKey: "shell.navigation.creative" },
  beforeLoad: () => requireAuth(),
  component: lazyRouteComponent(() => import("@/features/creative/creative-home"), "CreativeHome"),
});
