// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ChatBackgroundRecord } from "@/features/settings/api/device-sync";

export type PullPlan = "push" | "keep" | "clear" | "adjust" | "download" | "automatic";

/** Another device chose the picture that goes with the theme. */
export function isAutomatic(
	remote: Pick<ChatBackgroundRecord, "image"> & {
		adjustments?: ChatBackgroundRecord["adjustments"];
	},
): boolean {
	return !remote.image && remote.adjustments?.automatic === true;
}

export function planBackgroundPull(
	remote: Pick<ChatBackgroundRecord, "saved" | "updatedAt" | "image"> & {
		adjustments?: ChatBackgroundRecord["adjustments"];
	},
	sync: { updatedAt: number | null; sha256: string | null; dirty: boolean },
	hasLocal: boolean,
): PullPlan {
	if (sync.dirty || (!remote.saved && hasLocal)) return "push";
	if (!remote.saved || remote.updatedAt === sync.updatedAt) return "keep";
	if (isAutomatic(remote)) return "automatic";
	if (!remote.image) return hasLocal ? "clear" : "keep";
	return hasLocal && remote.image.sha256 === sync.sha256 ? "adjust" : "download";
}
