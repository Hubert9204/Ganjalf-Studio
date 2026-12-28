// SPDX-License-Identifier: AGPL-3.0-only

import { streamChatCompletions } from "@/features/chat/api/chat-api";
import { resolveProjectId } from "@/features/chat/api/chat-adapter";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { buildTitleRequest } from "@/features/chat/utils/chat-title";
import { extractDeltaText } from "@/features/chat/utils/parse-assistant-content";
import { passagesStillThere } from "@/features/rag/api/rag-api";
import {
  type Claim,
  type Judgement,
  SYSTEM_PROMPT,
  judge,
  passagesOf,
  question,
  withCurrent,
} from "./claims";

const REPLY_TOKENS = 300;

/** The claims with what the documents of the chat say now. Throws where that cannot be told. */
export async function currentClaims(
  claims: readonly Claim[],
  threadId: string,
  signal?: AbortSignal,
): Promise<Claim[]> {
  const passages = passagesOf(claims);
  if (passages.length === 0) return [...claims];
  const { ragEnabled, ragSource } = useChatRuntimeStore.getState();
  const current = await passagesStillThere(
    {
      threadId,
      projectId: await resolveProjectId(threadId, undefined, { rethrowReadFailure: true }),
      kbId: ragEnabled && ragSource.type === "kb" ? ragSource.kbId : null,
    },
    passages,
    signal,
  );
  return withCurrent(claims, new Set(passages.filter((_, at) => current[at] === true)));
}

/** Asks the model the chat uses, without tools or thinking: the passages go nowhere they have not been. */
export async function checkClaims(
  claims: readonly Claim[],
  onEach: (at: number, judgement: Judgement) => void,
  signal: AbortSignal,
): Promise<void> {
  const base = await buildTitleRequest(
    useChatRuntimeStore.getState().params.checkpoint,
    "",
    SYSTEM_PROMPT,
  );
  if (!base) throw new Error("no model");
  for (const [at, claim] of claims.entries()) {
    if (claim.passages.length === 0) {
      onEach(at, judge(claim, ""));
      continue;
    }
    let reply = "";
    for await (const chunk of streamChatCompletions(
      {
        ...base,
        ...(base.temperature === undefined ? {} : { temperature: 0 }),
        max_tokens: Math.max(base.max_tokens ?? 0, REPLY_TOKENS),
        messages: [
          { role: "system", content: SYSTEM_PROMPT },
          { role: "user", content: question(claim) },
        ],
      },
      signal,
    )) {
      reply += extractDeltaText(chunk.choices?.[0]?.delta?.content).text;
    }
    onEach(at, judge(claim, reply));
  }
}
