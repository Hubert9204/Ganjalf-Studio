// SPDX-License-Identifier: AGPL-3.0-only
import { authFetch } from "@/features/auth";
import { formatFastApiDetail } from "@/lib/format-fastapi-error";

export class CreativeHttpError extends Error {
  readonly status: number;
  constructor(status: number, message: string) { super(message); this.status = status; }
}

export const projectPath = (id: string) => "/projects/" + encodeURIComponent(id);

export async function creative<T>(path: string, method = "GET", data?: unknown, signal?: AbortSignal): Promise<T> {
  const response = await authFetch("/api/creative" + path, {
    method, signal,
    ...(data === undefined ? {} : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) }),
  }, { retryNetworkErrors: method === "GET" });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new CreativeHttpError(response.status, formatFastApiDetail(body?.detail) || response.statusText);
  }
  return response.json() as Promise<T>;
}

export interface Asset {
  id: string; path: string; origin: string; kind: string; bytes?: number; sha256?: string;
  generation?: { route?: string; model?: string; provider?: string; usd?: number };
  processing?: { app: string; version: string; capability: string; editable: string; inputs: { id: string; path: string; sha256: string }[] };
}
export interface Scene {
  id: string; title?: string; description?: string; duration_seconds?: number; status?: string;
  asset?: string; prompt?: string; title_text?: string; voice_text?: string; voice_asset?: string;
  card?: { title?: string; line?: string; logo?: string };
}
export type TimelineEngine = "auto" | "filmcraft" | "ffmpeg";
export interface Document {
  extra?: { apps?: { engine?: TimelineEngine; [key: string]: unknown }; [key: string]: unknown };
  title: string; brief: { goal?: string; audience?: string; duration_seconds?: number; notes?: string };
  style: { tone?: string; palette?: string[]; rules?: string[] };
  scenes: Scene[]; assets: Asset[]; phases: { id: string; status: string; approval_request?: { code_sha: string }; approved?: { at: string; by: string } }[];
  timeline: { otio?: string; media?: string; music?: { asset: string; start: number; at: number; duration_seconds: number; volume: number } }; versions: { id: string; at: string; files?: Record<string, string>; note?: string; changed_after_approval?: { scene?: string; by?: string; changes?: unknown }[] }[];
}
export type Originals = Record<"ok" | "changed" | "missing" | "unknown" | "problems", string[]>;
export interface VariantDraft {
  sequence: string; size: string; app: "filmcraft" | "ffmpeg"; framing?: "contain" | "cover";
  status: "building" | "draft" | "failed"; qc: "not_reviewed" | "passed" | "failed" | "incomplete"; 
  stale: boolean; preview: boolean; bytes?: number; film?: string; sha256?: string; error?: string;
}
export interface ProjectState {
  variants?: VariantDraft[];
  document: Document | null; sha256: string | null; folder: string; problems: string[];
  originals: Originals | null; changes: unknown;
}
export interface Pipeline {
  phases: { phase: string; status: string; updated?: string; last?: { event?: string }; steps?: unknown[] }[];
  next: string; storyboard_changed_since_approval: boolean;
}
export interface Confirmation {
  id: string; kind: string; provider?: string; model: string; estimate_usd: number | null;
  reason: string; state: string; request?: unknown;
}
export const kinds = ["image", "video", "voice", "music"] as const;
export type Kind = typeof kinds[number];
export interface KindSettings {
  mode: "local_only" | "local_then_remote" | "remote_first";
  local_model: string | null;
  remote: { provider_id: string; model: string; price: { usd: number; per: "image" | "second" | "1k_chars" } | null } | null;
}
export interface Settings {
  kinds: Record<Kind, KindSettings>;
  limits: { project_usd: number; month_usd: number };
}
export interface Quality {
  checked_at: string; film: string; passed: boolean; defects: number; warnings: number;
  findings: { severity: string; message?: string; owner?: string; rule?: string }[];
  rules_to_check_by_eye?: string[]; facts?: Record<string, unknown>;
  technical_passed?: boolean;
  visual_review?: {
    status: "passed" | "failed" | "incomplete" | "not_required";
    reason?: string;
    checks: { id: number; status: "passed" | "failed" | "unverified"; reason: string; review_source?: "model" | "human" }[];
  };
  /** The finished film's frames looked at where no rule asked for it: advice, delivery goes on. */
  look?: {
    status: "passed" | "failed" | "incomplete"; reason?: string;
    checks: { id: number; rule: string; status: "passed" | "failed" | "unverified"; reason: string }[];
  };
}
export interface VoiceConsentRequest {
  scope: string; selections: string[]; takes: number; answered: boolean; decided_at: number | null;
}
export interface ReviewRequest {
  token: string; draft_sha: string; answered: boolean;
  pending: { id: number; rule: string; reason: string }[];
}
export type Translate = (english: string, italian: string) => string;

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
