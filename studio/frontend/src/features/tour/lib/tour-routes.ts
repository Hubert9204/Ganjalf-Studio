// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Longest prefix first. */
export const TOUR_ROUTES: ReadonlyArray<{ prefix: string; id: string }> = [
  { prefix: "/api-monitor", id: "api-monitor" },
  { prefix: "/projects", id: "projects" },
  { prefix: "/export", id: "export" },
  { prefix: "/images", id: "images" },
  { prefix: "/video", id: "video" },
  { prefix: "/audio", id: "audio" },
  { prefix: "/chat", id: "chat" },
  { prefix: "/hub", id: "hub" },
];

export function getTourId(pathname: string): string | null {
  return (
    TOUR_ROUTES.find((route) => pathname.startsWith(route.prefix))?.id ?? null
  );
}
