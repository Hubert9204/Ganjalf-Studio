# Generations: routing, detach and reconnect

Branch: `fix/generation-routing-reconnect`. This is independent of the NemoChonk
runtime branch. No merge to main.

## Defects and invariants

- **Chat image swap.** The image tool was marked always safe on the assumption
  that it used a resident model. The opt-in nonresident image path also invokes
  chat_media_swap.run_in_tool, which can evict the coding model. Its tool policy
  now asks before a possible swap even in Full Access, and the executor refuses
  to swap without a positive approval delivered by the tool loop (not a model
  argument). Explicit image requests can still render on an existing model
  without a swap when the swap setting is off. Creative Studio's approved
  pipeline, its GPU coordinator and its separate provider/budget rules are
  unchanged. The reported PC event still needs log-based confirmation.
- **Transport ownership.** Offering browser tools used to force the entire
  conversation onto the subscriber-owned stream, even if all the executed
  tools were terminal or file edits. Persisted turns now negotiate browser
  action claims and use the server supervisor if supported. The original tab
  executes pending browser actions; an authenticated same-session, same-account
  atomic claim before execution prevents a replayed event from repeating an
  action. A refresh can reattach, while another device can follow the text
  without controlling the original panel. A browser action already claimed when
  its tab disappears may time out rather than being repeated. With no panel,
  the model receives the existing browser-tool timeout error, not cancellation of
  the generation. A stalled stream follower no longer cancels the independent
  run. The server lease and explicit Stop are still authoritative.
- **Vision.** Ordinary inline images in the latest or previous user turns and the
  top-level image field are detached into the supervisor before the request
  JSON is stored. The producer restores the original values before inference.
  Current image inputs no longer force a legacy turn.
- **False device locks.** Removed the heartbeat stamp, liveElsewhere heuristic,
  rendering and status suppression. Old markers are normalized to an
  interrupted checkpoint, never a device lock. Durable runs use their actual
  run identity and backend status. Same-thread active-run conflict protection
  remains server-side.

## Acceptance checks on the user's actual installation

1. Load a coding model. With image autoswap enabled and image tools available,
   issue a coding-only task. No unapproved chat-to-image eviction; if a model
   mistakenly proposes one, denial leaves chat resident. Check the actual
   inference/GPU log. Explicitly request an image and approve the swap only if
   desired; the image and chat restoration should still work.
2. Start a long persisted coding turn with Browser enabled. Refresh, open
   another conversation, and return. Confirm the same generation run ID,
   monotonically increasing event sequence, one assistant reply, no duplicated
   tools/files and complete output after the backend finishes. Repeat with a
   vision attachment and with a short network interruption.
3. On the originating tab, let a browser tool run or wait for approval and
   refresh. An already claimed action must not replay. If an action cannot
   finish because its panel disappeared, the backend receives timeout/failure.
   A subsequent browser action can use the recovered same-tab panel. Test a
   second LAN client reading the same conversation; it must not operate the
   first client's browser.
4. Explicit Stop must still cancel the selected generation only. Delete a
   temporary test conversation only after its run ends.
5. Verify the default keep-running-after-tab-close setting is enabled for
   close-tab tests. The explicit stop-when-unattended setting still works.

## Boundaries

This change covers ordinary persisted text, agentic and normal vision chat
runs with a compatible backend. It does not persist incognito conversations,
browser-only provider credentials, unsupported audio/video-input or tool-only
MCP image paths, standalone media-generation routes, or seeded Continue turns
yet. Those specialized paths intentionally retain existing behavior. Browser
work cannot be executed on a closed local panel; do not retry an uncertain
side-effecting action automatically. Server restart is distinct from page
refresh: a terminated inference process cannot keep decoding; the persisted
run journal records its interrupted state.
