// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { withBackgroundLoadNotice } from "@/lib/model-lifecycle-events";
// eslint-disable-next-line no-restricted-imports -- leaf import; the UI barrels would cycle.
import { dropVramBudgetRetry, loadVramBudgetSettings, settleVramBudgetSave, setVramBudgetLocked } from "@/features/settings/api/vram-budget";
import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { parseLoadJson } from "@/lib/multi-model-refusal";
import { withAllowOversizedLoad } from "@/lib/unified-memory-load-refusal";
import {
  isMemoryEstimateRefusal,
  MEMORY_REFUSAL_HEADER,
  MemoryEstimateRefusalError,
} from "./lib/memory-refusal";
import { isLoraReloadRefusal, LoraReloadRefusalError } from "./lib/lora-reload";
import type { DetailerRecord, DetailerRequest } from "./lib/detailer";
import type { PromptEnhancement } from "./lib/prompt-enhance";
import type { HiresCapability, HiresRequest } from "./lib/hires-choice";
import type { SdControlsCapability } from "./lib/sd-controls";
import type { ShiftControl } from "./lib/shift-choice";

export interface DiffusionResolvedControl {
  value: string | boolean | null;
  requested?: string | boolean | null;
  source: "auto" | "explicit";
  status?: "applied" | "fell_back" | "unsupported";
  reason: string;
  artifact?: string | null;
  replaced?: string | null;
  // int8_attention only (absent on older backends, sd.cpp, MLX): "on" when the kernel engaged.
  engaged?: boolean;
  impl?: string | null;
  modules?: number;
}

export interface DiffusionStatus {
  loaded: boolean;
  /** Opt-in chat swap can be requested; the backend still requires explicit approval. */
  chat_swap_available?: boolean;
  // False when the resident model belongs to another account; the response then carries nothing else.
  yours?: boolean;
  repo_id: string | null;
  display_repo_id?: string | null;
  resident_mib?: number | null;
  family: string | null;
  supported_families?: string[];
  // Of those, the families shipped as Modular Diffusers pipelines (the family override classes an opaque folder).
  modular_families?: string[];
  base_repo: string | null;
  device: string | null;
  dtype: string | null;
  model_kind?: string | null;
  gguf_filename?: string | null;
  // Supplied text-encoder / VAE files: pipeline component -> basename.
  component_files?: Record<string, string> | null;
  // Selected GGUF quant. Newer backends report this separately from the compute dtype.
  gguf_variant?: string | null;
  cpu_offload: boolean;
  // ENGAGED runtime build, not the load request. null = the GGUF ran as-is.
  transformer_quant?: string | null;
  transformer_quant_backend?: string | null;
  transformer_quant_backend_reason?: string | null;
  text_encoder_quant?: string | null;
  memory_mode?: string | null;
  offload_policy?: string | null;
  denoiser_offload?: string | null;
  speed_mode?: string | null;
  speed_optims?: string[];
  attention_backend?: string | null;
  transformer_cache?: string | null;
  baked_loras?: string[] | null;
  // The {id, weight} pairs the load baked in (int8 / fp8 builds); absent on older backends.
  baked_lora_specs?: LoraSpecInput[] | null;
  vae_tiling?: boolean;
  workflows?: string[];
  // Absent on older backends: callers keep the historical limits (4 images, RGB, 16 px, 2048).
  conditioning?: DiffusionConditioning | null;
  // Engine that ran the load ("diffusers" | "sd_cpp" | "mlx") and, for diffusers, why it was chosen.
  engine?: string | null;
  fallback_reason?: string | null;
  // Engine UNSLOTH_DIFFUSION_ENGINE pins; a load's own engine pick is ignored while set.
  engine_forced?: string | null;
  // A loaded GGUF the native sd.cpp engine can run (drives the Advanced Engine select).
  native_engine_eligible?: boolean;
  // False on CPU-only torch: Diffusers engine choice is hidden.
  gguf_diffusers_allowed?: boolean;
  // LoRA is unavailable on this engine, but a reload on the native engine would apply LoRAs.
  lora_via_native?: boolean;
  // LoRA is off only because Speed=Auto compiled the model on its 3rd image; a reload brings it back.
  lora_after_reload?: boolean;
  // Whether the loaded model + quantisation can apply LoRA adapters (drives the LoRA picker enabled state).
  supports_lora?: boolean;
  // Why supports_lora is false, shown in the LoRA slot when no reload would turn LoRA on.
  lora_unavailable_reason?: string | null;
  supports_controlnet?: boolean;
  supports_negative_prompt?: boolean;
  // Whether the loaded model's inpaint pipeline can crop to the mask (diffusers padding_mask_crop).
  supports_inpaint_only_masked?: boolean;
  // The guidance a negative prompt is used above; null when guidance does not gate it, absent on older backends.
  negative_prompt_min_guidance?: number | null;
  // False when the loaded model ignores guidance on this engine (FLUX.3 distilled on diffusers).
  supports_guidance?: boolean;
  supports_cfg_interval?: boolean;
  // False when this load streams no denoise previews (native engine, families without a preview map).
  supports_live_preview?: boolean;
  // One or two sentences on how the loaded model reads prompts; null when it has no tip.
  prompt_hint?: string | null;
  // "default" first; empty or absent = no choice (flow models, native / MLX engines, older backend).
  samplers?: DiffusionSamplerOption[];
  sd_controls?: SdControlsCapability | null;
  // The Shift override the loaded flow-matching model takes; null/absent = no Shift control.
  shift_control?: ShiftControl | null;
  // Textual-inversion embedding format the loaded model takes ("sdxl"); null/absent = no embeddings.
  textual_inversion?: string | null;
  // Per-Advanced-control provenance, keyed by control name. Present only when a model is loaded on a
  // backend that records it; absent on older backends.
  resolved?: Record<string, DiffusionResolvedControl> | null;
  // Default steps / guidance the backend renders the loaded model with (file header before base repo).
  generation_defaults?: { steps?: number; guidance?: number } | null;
  // Whether the loaded family can run the prompt upsampler (FLUX.3), and whether it is on by default. Absent on
  // an older backend: no Enhance prompt toggle.
  supports_prompt_upsampler?: boolean;
  prompt_upsampler_default?: boolean;
  // Hires fix the loaded model takes; null/absent = hidden (no img2img path, or an engine without it).
  hires?: HiresCapability | null;
  hires_unavailable_reason?: string | null;
  // Model upscalers the Upscale workflow can use; empty/absent = Lanczos only.
  upscale_models?: Array<{ id: string; label: string; scale: number }>;
}

export interface DiffusionSamplerOption {
  id: string;
  label: string;
  schedule_types: string[];
}

export interface DiffusionConditioning {
  // Total input images per call, including the source.
  max_condition_images: number;
  alpha: boolean;
  dimension_multiple: number;
  max_output_side: number;
  max_output_pixels: number;
  reference_resolutions: number[];
  // null = the build's tier
  edit_output_resolution?: number | null;
  unified_edit: boolean;
  // An edit-only family whose Edit takes more images after the source (Qwen-Image-Edit-Plus, up to
  // max_condition_images in total). Absent on older backends.
  multi_image_edit?: boolean;
  localized_edit_modes: LocalizedEditMode[];
  notes?: string[];
}

export type LocalizedEditMode = "annotate" | "paint" | "mask";

export interface DiffusionGenerateProgress {
  active: boolean;
  step: number;
  total_steps: number;
  fraction: number;
  eta_seconds: number | null;
  // Absent (sd.cpp engine) means "denoise". "encode" runs before the denoise loop starts; "enhance" is the FLUX.3
  // prompt upsampler writing the caption before the run (with `message`).
  phase?: "enhance" | "encode" | "denoise" | "decode" | null;
  message?: string | null;
  // Live latent preview of the image being denoised (small JPEG data URL), and a counter that moves with each one.
  preview?: string | null;
  preview_seq?: number;
  // "connection" while the run is on a saved image connection: the Stop target for a resumed run.
  target?: "connection" | null;
  // In line for the GPU, behind other work.
  waiting?: boolean;
}

export interface DiffusionLoadProgress {
  phase:
    | "downloading"
    | "finalizing"
    | "saving_chat_context"
    /** Said by the page itself, while the card is someone else's. */
    | "waiting_for_card"
    | "ready"
    | "error"
    | null;
  bytes_downloaded: number;
  bytes_total: number;
  fraction: number;
  error: string | null;
  /** Absent on an older backend. */
  error_code?: string | null;
}

export interface DiffusionLoadRequest {
  model_path: string;
  display_repo_id?: string;
  gguf_filename?: string;
  // How to load the model (omit to auto-detect from gguf_filename). A single_file .safetensors loads from any repo;
  // pipeline loads are restricted to unsloth/* repos, the official bases, or a local path.
  model_kind?: "gguf" | "single_file" | "pipeline";
  base_repo?: string;
  family_override?: string;
  hf_token?: string;
  // Engine for this load (GGUF only); omit for auto. Refused with a 400 when the engine cannot serve the pick.
  engine?: "auto" | "diffusers" | "sd_cpp";
  cpu_offload?: boolean;
  // Separate .safetensors files (e.g. ComfyUI models/text_encoders, models/vae); gguf / single_file only.
  text_encoder_file?: string | string[];
  vae_file?: string;
  // Advanced (load-time) tuning. All optional; omit for the backend's auto defaults.
  speed_mode?: "off" | "eager" | "default" | "max";
  transformer_quant?: "auto" | "none" | "off" | "int8" | "fp8" | "nvfp4" | "mxfp8";
  // "none"/"off" pin the bf16 encoder; omitting it lets the family choose. 409 if the host cannot run it.
  text_encoder_quant?:
    | "auto"
    | "none"
    | "off"
    | "fp8"
    | "fp8_dynamic"
    | "int8"
    | "nvfp4";
  attention_backend?:
    | "auto"
    | "native"
    | "cudnn"
    | "flash"
    | "flash2"
    | "flash3"
    | "flash4"
    | "sage"
    | "xformers"
    | "aiter"
    | "flash_sdpa";
  int8_attention?: "auto" | "on" | "off";
  memory_mode?: "auto" | "fast" | "balanced" | "low_vram";
  // Neither engine shards, so several cards resolve to the one with the most free VRAM.
  gpu_ids?: number[];
  transformer_cache?: "off" | "fbcache" | "static";
  // torchao int8/fp8 builds can only take LoRAs before quantisation, so they must be baked at load.
  loras?: LoraSpecInput[];
  // Omitted = refuse as usual; withAllowOversizedLoad fills it from the persisted setting.
  allow_oversized_load?: boolean;
}

export interface DiffusionGenerateRequest {
  prompt: string;
  live_preview?: boolean;
  negative_prompt?: string;
  width?: number;
  height?: number;
  steps?: number;
  guidance?: number;
  seed?: number;
  batch_size?: number;
  init_image?: string;
  mask_image?: string;
  strength?: number;
  // Absent = today's behaviour; only_masked is refused (400) unless supports_inpaint_only_masked.
  mask_blur?: number;
  inpaint_only_masked?: boolean;
  inpaint_padding?: number;
  detailer?: DetailerRequest;
  // Upscale (hires fix): factor > 1 with an init_image enlarges the source and re-denoises at low strength.
  upscale?: number;
  allow_oversized?: boolean;
  reference_images?: string[];
  workflow?: "edit" | "reference" | "outpaint";
  reference_resolution?: number;
  localized_edit?: { mode: LocalizedEditMode; image: string };
  loras?: LoraSpecInput[];
  controlnet?: ControlNetSpecInput;
  sampler?: string;
  schedule_type?: string;
  // Sent only off their defaults (lib/sd-controls); refused (400) for a model without them.
  prompt_weighting?: boolean;
  clip_skip?: number;
  cfg_rescale?: number;
  variation_seed?: number;
  variation_strength?: number;
  // `shift` for "sd3", `base_shift` / `max_shift` for "flux"; omitted = the model's own schedule.
  shift?: number;
  base_shift?: number;
  max_shift?: number;
  cfg_interval_end?: number;
  // Rewrite the prompt with the family's prompt upsampler first. null/absent = the family default. Sent only for a
  // family that supports it.
  enhance_prompt?: boolean | null;
  // Hires fix (text to image only); omitted = off.
  hires?: HiresRequest;
  // Upscale workflow: a model upscaler id from status.upscale_models; omitted = Lanczos.
  upscale_model?: string | null;
  // Server-side X/Y grid (API callers; the page's Compare grid builds its cells client-side).
  xy?: { x: XYAxisSpec; y?: XYAxisSpec };
}

export interface XYAxisSpec {
  field:
    | "seed" | "steps" | "guidance" | "sampler" | "schedule_type" | "shift" | "base_shift" | "max_shift"
    | "strength" | "clip_skip" | "cfg_rescale" | "variation_seed" | "variation_strength" | "lora_weight"
    | "prompt_sr";
  values: Array<number | string>;
  index?: number;
}

export interface LoraSpecInput {
  id: string;
  weight: number;
}

export interface ControlNetSpecInput {
  id: string;
  image: string;
  control_type: string;
  strength: number;
  guidance_start?: number;
  guidance_end?: number;
}

export interface DiffusionControlNetInfo {
  id: string;
  display_name: string;
  source: "local" | "hub";
  families: string[];
  control_types: string[];
  is_union: boolean;
}

export interface DiffusionLoraInfo {
  id: string;
  display_name: string;
  source: "local" | "hub";
  format: "safetensors" | "gguf";
  families: string[];
  size_bytes: number;
  weight_default: number;
  fine_tuned?: boolean;
  /** Step-distilled adapters: the publisher's steps / guidance, applied when the adapter is picked. */
  recommended_steps?: number | null;
  recommended_guidance?: number | null;
  /** A two-expert pair (high- and low-noise files) for a two-expert video model. */
  expert_pair?: boolean;
}

export interface GalleryImage {
  id: string;
  url: string;
  prompt: string;
  negative_prompt: string | null;
  width: number;
  height: number;
  steps: number;
  guidance: number;
  seed: number;
  batch_seed?: number | null;
  batch_index: number;
  batch_size: number;
  generation_seconds?: number | null;
  generation_count?: number | null;
  model: string | null;
  // The load-time build. The repo id alone does not identify a pipeline (quant choice, torchao
  // scheme, baked adapters), so these are what a recipe needs once the model is unloaded.
  // Engine that ran it ("diffusers" | "sd_cpp" | "mlx"); the same seed draws different noise on each.
  engine?: string | null;
  model_kind?: string | null;
  gguf_filename?: string | null;
  transformer_quant?: string | null;
  text_encoder_quant?: string | null;
  memory_mode?: string | null;
  offload_policy?: string | null;
  denoiser_offload?: string | null;
  speed_mode?: string | null;
  attention_backend?: string | null;
  transformer_cache?: string | null;
  cpu_offload?: boolean | null;
  schema_version?: number | null;
  baked_loras?: string[];
  loras?: string[];
  controlnet?: string | null;
  // Source/mask/reference images are not persisted, only these settings.
  workflow?: string | null;
  strength?: number | null;
  upscale?: number | null;
  controlnet_guidance?: string | null;
  reference_image_count?: number | null;
  reference_resolution?: number | null;
  localized_edit?: LocalizedEditMode | null;
  // null = the model's shipped scheduler; schedule_type is the resolved schedule.
  sampler?: string | null;
  schedule_type?: string | null;
  prompt_weighting?: boolean | null;
  clip_skip?: number | null;
  cfg_rescale?: number | null;
  variation_seed?: number | null;
  variation_strength?: number | null;
  shift?: number | null;
  base_shift?: number | null;
  max_shift?: number | null;
  cfg_interval_end?: number | null;
  embeddings?: string[] | null;
  // The caption the prompt upsampler wrote and the model actually ran; `prompt` stays the user's text.
  enhanced_prompt?: string | null;
  prompt_enhancement?: PromptEnhancement | null;
  mask_blur?: number | null;
  inpaint_only_masked?: boolean | null;
  inpaint_padding?: number | null;
  // The Detailer pass this image ran (settings, detections) or why it did not; absent = none.
  detailer?: DetailerRecord | null;
  upscale_model?: string | null;
  // Hires fix; `width` / `height` stay the output size, hires_base_* the base pass.
  hires_scale?: number | null;
  hires_denoise?: number | null;
  hires_steps?: number | null;
  hires_upscaler?: string | null;
  hires_guidance?: number | null;
  hires_base_width?: number | null;
  hires_base_height?: number | null;
  created_at: number;
  xy_grid?: {
    x: { field: string; index: number | null; values: Array<number | string>; labels: string[] };
    y?: { field: string; index: number | null; values: Array<number | string>; labels: string[] };
    cells: string[];
    cell_width?: number;
    cell_height?: number;
  } | null;
  pinned?: boolean;
  archived?: boolean;
  order_at?: number | null;
}

export interface DiffusionGenerateResponse {
  images: GalleryImage[];
  grid?: GalleryImage | null;
}

export async function parseJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw new Error(await readFastApiError(response));
  }
  return (await response.json()) as T;
}

export async function getDiffusionStatus(
  signal?: AbortSignal,
): Promise<DiffusionStatus> {
  return parseJson(await authFetch("/api/inference/images/status", { signal }));
}

export interface DiffusionInferenceInfo {
  family: string;
  transformer_bf16_gb: number;
  text_encoders_bf16_gb: number;
  vae_bf16_gb: number;
  estimated_resident_gb: Record<string, number>;
}

export interface DiffusionInferenceInfoResponse {
  families: DiffusionInferenceInfo[];
}

export async function getDiffusionInferenceInfo(): Promise<DiffusionInferenceInfoResponse> {
  return parseJson(await authFetch("/api/inference/images/info"));
}

export async function getDiffusionLoadProgress(
  signal?: AbortSignal,
): Promise<DiffusionLoadProgress> {
  return parseJson(
    await authFetch("/api/inference/images/load-progress", { signal }),
  );
}

export async function getGenerateProgress(): Promise<DiffusionGenerateProgress> {
  return parseJson(await authFetch("/api/inference/images/generate-progress"));
}

/** The budget edit never reached the server, so nothing may load on the old one. */
export class VramBudgetSaveError extends Error {
  constructor(cause: unknown) {
    super(cause instanceof Error ? cause.message : "Failed to save VRAM budget");
    this.name = "VramBudgetSaveError";
  }
}

/** Settles a slider edit first: the backend snapshots the budget for a load and its download plan. */
export async function withSettledVramBudget<T>(run: () => Promise<T>): Promise<T> {
  const budgetSave = settleVramBudgetSave();
  if (!budgetSave) return run();
  setVramBudgetLocked(true);
  try {
    await budgetSave.catch((error: unknown) => {
      // Dropped and repainted together, so the slider never shows a value no load will use.
      dropVramBudgetRetry();
      void loadVramBudgetSettings({ force: true });
      throw new VramBudgetSaveError(error);
    });
    return await run();
  } finally {
    setVramBudgetLocked(false);
  }
}

export async function loadDiffusionModel(body: DiffusionLoadRequest): Promise<DiffusionStatus> {
  // This POST only starts the load, so the notice settles from load-progress, not the response.
  return withSettledVramBudget(() =>
    withBackgroundLoadNotice(
      "image",
      body.model_path,
      async () =>
        parseLoadJson<DiffusionStatus>(
          await authFetch("/api/inference/images/load", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(withAllowOversizedLoad(body)),
          }),
        ),
      async (signal) => (await getDiffusionLoadProgress(signal)).phase,
    ),
  );
}

export interface DiffusionDownloadPlan {
  plan_failed?: boolean;
  entries: {
    repo_id: string;
    files: string[];
    bytes: number;
    gguf_filename: string | null;
    /** Only the planner knows: a gated pick is staged from an ungated mirror under another repo id. */
    checkpoint?: boolean;
    hosted_denoiser?: boolean;
  }[];
  total_bytes: number;
  required_bytes?: number;
  checkpoint_bytes?: number;
  /** Why this pick cannot load as selected, or null when nothing is known to be wrong. */
  incompatible_reason?: string | null;
  /** Absent on an older backend. */
  incompatible_code?: string | null;
}

export async function getDiffusionDownloadPlan(
  body: DiffusionLoadRequest,
): Promise<DiffusionDownloadPlan> {
  return parseJson(
    await authFetch("/api/inference/images/download-plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(withAllowOversizedLoad(body)),
    }),
  );
}

/** The POST response was lost in transit rather than refused, so the generation is still running. */
export class GenerateResponseLostError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "GenerateResponseLostError";
  }
}

// 524 is Cloudflare's ~100s cap, which a slow run routinely exceeds.
const RESPONSE_LOST_STATUSES = new Set([408, 502, 503, 504, 522, 524]);

/** A run past the proxy window throws GenerateResponseLostError; settle it, do not retry. */
/** `sequence`: this run belongs to a multi-run Generate; while `more` runs follow, the server queue holds its next job
 *  until this sequence's next request arrives. */
export async function generateDiffusionImage(
  body: DiffusionGenerateRequest,
  sequence?: { id: string; more: boolean },
): Promise<DiffusionGenerateResponse> {
  let response: Response;
  try {
    // No network retry: a re-sent POST re-runs the whole generation; a dropped reply surfaces below as lost.
    response = await authFetch(
      "/api/inference/images/generate",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(sequence && { "X-Unsloth-Run-Sequence": sequence.id }),
          ...(sequence?.more && { "X-Unsloth-More-Runs": "1" }),
        },
        body: JSON.stringify(body),
      },
      { retryNetworkErrors: false },
    );
  } catch (err) {
    throw new GenerateResponseLostError(
      err instanceof Error ? err.message : "Lost connection during image generation",
    );
  }
  if (!response.ok && RESPONSE_LOST_STATUSES.has(response.status)) {
    const detail = await readFastApiError(response);
    // Only a proxy's HTML or empty reply means the generation may still be running; a JSON
    // application error is thrown with the backend's reason rather than polled for.
    if ((response.headers.get("content-type") || "").toLowerCase().includes("application/json")) {
      throw new Error(detail);
    }
    throw new GenerateResponseLostError(detail);
  }
  if (
    !response.ok &&
    isMemoryEstimateRefusal(response.status, response.headers.get(MEMORY_REFUSAL_HEADER))
  ) {
    throw new MemoryEstimateRefusalError(await readFastApiError(response));
  }
  if (!response.ok && isLoraReloadRefusal(response.status, response.headers.get(MEMORY_REFUSAL_HEADER))) {
    throw new LoraReloadRefusalError(await readFastApiError(response));
  }
  return parseJson(response);
}

/** Best-effort: stops at the next step boundary and the generate POST unwinds as a 409. */
export async function cancelDiffusionGeneration(
  signal?: AbortSignal,
): Promise<{ cancelled: boolean }> {
  return parseJson(
    // No retry: the endpoint targets whatever generation is active NOW, which may be a newer run.
    await authFetch(
      "/api/inference/images/generate/cancel",
      { method: "POST", signal },
      { retryNetworkErrors: false },
    ),
  );
}

export type ImageQueueStatus = "queued" | "running" | "done" | "failed" | "cancelled";

export interface ImageQueueJob {
  id: string;
  status: ImageQueueStatus;
  /** 0-based place among the queued jobs; null once started. */
  position: number | null;
  prompt: string;
  width: number;
  height: number;
  /** null follows the loaded model's default. */
  steps: number | null;
  seed: number | null;
  batch_size: number;
  workflow: string | null;
  loras: string[];
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  error: string | null;
  image_ids: string[];
  seed_used: number | null;
}

// A server without the queue (older Studio, proxy, test double) answers without a list: no jobs, not a crash.
function queueJobs(body: unknown): ImageQueueJob[] {
  const jobs = (body as { jobs?: unknown } | null)?.jobs;
  return Array.isArray(jobs) ? (jobs as ImageQueueJob[]) : [];
}

export async function enqueueDiffusionImage(body: DiffusionGenerateRequest): Promise<ImageQueueJob> {
  // No retry: a re-sent POST queues the run twice.
  return parseJson(
    await authFetch(
      "/api/inference/images/queue",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      },
      { retryNetworkErrors: false },
    ),
  );
}

export async function listDiffusionQueue(): Promise<ImageQueueJob[]> {
  return queueJobs(await parseJson(await authFetch("/api/inference/images/queue")));
}

export async function cancelDiffusionQueueJob(id: string): Promise<ImageQueueJob> {
  return parseJson(
    await authFetch(`/api/inference/images/queue/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
  );
}

export async function moveDiffusionQueueJob(id: string, index: number): Promise<ImageQueueJob[]> {
  const res = await authFetch(`/api/inference/images/queue/${encodeURIComponent(id)}/move`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ index }),
  });
  return queueJobs(await parseJson(res));
}

export async function clearDiffusionQueue(): Promise<ImageQueueJob[]> {
  const res = await authFetch("/api/inference/images/queue", { method: "DELETE" });
  return queueJobs(await parseJson(res));
}

export async function unloadDiffusionModel(): Promise<DiffusionStatus> {
  return parseJson(await authFetch("/api/inference/images/unload", { method: "POST" }));
}

/** List diffusion LoRA adapters, optionally filtered to a model family. */
export async function listDiffusionLoras(family?: string): Promise<DiffusionLoraInfo[]> {
  const qs = family ? `?family=${encodeURIComponent(family)}` : "";
  const data = await parseJson<{ loras: DiffusionLoraInfo[] }>(
    await authFetch(`/api/models/diffusion-loras${qs}`),
  );
  return data.loras ?? [];
}

export interface GalleryPage {
  images: GalleryImage[];
  has_more: boolean;
}

export async function getGallery(offset = 0, limit = 50, archived = false): Promise<GalleryPage> {
  return parseJson(
    await authFetch(
      `/api/inference/images/gallery?offset=${offset}&limit=${limit}&archived=${archived}`,
    ),
  );
}

/** Pin/unpin or archive/restore one image; omitted flags are left alone. Returns the new record. */
export async function setGalleryImageFlags(
  id: string,
  flags: { pinned?: boolean; archived?: boolean },
): Promise<GalleryImage> {
  return parseJson(
    await authFetch(`/api/inference/images/gallery/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(flags),
    }),
  );
}

export async function deleteGalleryImage(id: string): Promise<void> {
  const res = await authFetch(`/api/inference/images/gallery/${id}`, { method: "DELETE" });
  if (!res.ok && res.status !== 404) throw new Error(await readFastApiError(res));
}

export async function clearGallery(): Promise<void> {
  const res = await authFetch("/api/inference/images/gallery", { method: "DELETE" });
  if (!res.ok) throw new Error(await readFastApiError(res));
}

export async function fetchGalleryResponse(url: string): Promise<Response> {
  const res = await authFetch(url);
  if (!res.ok) throw new Error(await readFastApiError(res));
  return res;
}

export async function fetchGalleryBlob(url: string): Promise<Blob> {
  return (await fetchGalleryResponse(url)).blob();
}

/** Auth-protected, so it cannot be a plain <img src>. Callers must revoke the URL. */
export async function fetchGalleryObjectUrl(
  url: string,
): Promise<{ url: string; bytes: number }> {
  const blob = await fetchGalleryBlob(url);
  return { url: URL.createObjectURL(blob), bytes: blob.size };
}

export function galleryThumbnailUrl(url: string, thumb = 256): string {
  return `${url}?thumb=${thumb}`;
}

