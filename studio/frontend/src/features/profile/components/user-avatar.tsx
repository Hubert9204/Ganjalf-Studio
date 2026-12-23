// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import { publicAssetUrl } from "@/components/mascot-img";
import { ownPicture } from "../utils/own-picture";
import {
  useUserProfileStore,
  type AvatarShape,
} from "../stores/user-profile-store";

/** The user's own picture, else Ganjalf's logo: the one default for every account. */
type UserAvatarProps = {
  name: string;
  imageUrl: string | null;
  size: "sm" | "md" | "lg";
  className?: string;
  shape?: AvatarShape;
};

const SIZE: Record<"sm" | "md" | "lg", string> = {
  sm: "size-9",
  md: "size-11",
  lg: "size-[calc(106px*var(--ui-space-scale,1))]",
};

const SHAPE: Record<AvatarShape, string> = {
  circle: "rounded-full",
  rounded: "rounded-[22%]",
};

export function UserAvatar({
  name,
  imageUrl,
  size,
  className,
  shape,
}: UserAvatarProps) {
  const storedShape = useUserProfileStore((s) => s.avatarShape);
  const own = ownPicture(imageUrl);

  return (
    <span
      className={cn(
        "relative inline-flex shrink-0 overflow-hidden bg-transparent",
        SHAPE[shape ?? storedShape],
        SIZE[size],
        className,
      )}
      title={name || undefined}
    >
      {/* The logo without its rounded corners, so it fills a round frame too. */}
      <img
        src={own ?? publicAssetUrl("/apple-touch-icon.png")}
        alt=""
        draggable={false}
        className="size-full object-cover"
      />
    </span>
  );
}
