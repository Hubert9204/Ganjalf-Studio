// SPDX-License-Identifier: AGPL-3.0-only

// The browser panel lives on a particular tab/device, unlike the chat run.
// sessionStorage survives F5 but does not grant browser control to other devices
// following the same conversation over LAN. A server-side one-shot claim is
// separately required even on the owning tab.
const key = (runId: string) => "ganjalf.browser-run." + runId;
export function rememberBrowserRun(runId: string): void {
  try { sessionStorage.setItem(key(runId), "1"); } catch { /* unavailable */ }
}
export function ownsBrowserRun(runId: string): boolean {
  try { return sessionStorage.getItem(key(runId)) === "1"; } catch { return false; }
}
export function forgetBrowserRun(runId: string): void {
  try { sessionStorage.removeItem(key(runId)); } catch { /* unavailable */ }
}

export function browserRecoveryUserText(messages: unknown): string {
  if (!Array.isArray(messages)) return "";
  const parts: string[] = [];
  for (const message of messages) {
    if (!message || typeof message !== "object" || message.role !== "user") continue;
    if (typeof message.content === "string") {
      parts.push(message.content);
    } else if (Array.isArray(message.content)) {
      for (const part of message.content) {
        if (part?.type === "text" && typeof part.text === "string") parts.push(part.text);
      }
    }
  }
  return parts.join("\n");
}
