// SPDX-License-Identifier: AGPL-3.0-only

import { translate } from "@/i18n";

/** The server's reason, in the user's language for the ones that people meet (core/rag/plain_errors.py). */
export function whyNotRead(error: string | null | undefined): string {
  if (error?.startsWith("The file is damaged")) return translate("chatRag.damaged");
  if (error?.includes("PDF requires a password")) return translate("chatRag.encrypted");
  return error || translate("chatRag.failed");
}
