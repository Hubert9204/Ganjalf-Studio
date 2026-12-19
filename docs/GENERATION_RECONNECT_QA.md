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

## Real local QA (2026-12-19, Linux/Brave, Qwen 35B)

Tested the first published branch build through the actual chat UI, with browser
tools enabled. Two new isolated chats, no changes to existing projects.

- A long code-only response survived refresh during prefill, a switch to an
  existing conversation, refresh during reasoning and output, and a second
  browser tab following the same account and thread. Both tabs displayed an
  active Stop control; no "generating on another device" message. The response
  reached its requested final marker and retained it after a final reload.
- Two parallel turns continued on the same loaded chat model. A separate
  sandbox coding request mentioning images and audio (but requiring only
  HTML/CSS/JS) survived a refresh during edit_file, created its file, and
  check_page returned real desktop results (counts 3, 2, 1, 3; no JS errors,
  screenshot returned). No unapproved image generation was observed. The
  visible recent server log had no matching unload/swap events; older historical
  reports have not been attributed to this particular code path.
- The model opened the file preview via browser_navigate. Refresh during a
  browser action did not cancel its persisted turn. The next tool result was
  an error about a missing open page; subsequent tool calls continued. The
  model made several attempts to test its responsive layout; its final mobile
  test harness had a JavaScript error, so this is not a mobile acceptance pass.
  Explicit Stop successfully ended this test turn. The temporary loopback HTTP
  server started by the model was stopped separately via the job UI.
- Backend logs showed successful browser-action claims and rejected stale
  claims after reconnection; no assumption that a browser action already
  underway can be resumed exactly at its interrupted instruction.

A separate first-message routing gap was found: F5 from a bare/new chat URL
could show a fresh composer despite the turn still running on the server.
The saved-draft recovery now records the saved thread ID only after the user
message persists, bound to the current tab's history entry and auth session;
the next load redirects to the normal thread route. It does not navigate
while the first turn is executing, save temporary-chat IDs, or redirect
another entry or account. Targeted tests and type checking passed.

The follow-up build (remote commit e8a3de0c52b1c0803b4a22e2a24d816cdb90da5b)
was then installed and tested on the same physical machine:

- First-message recovery: the new chat automatically redirected to its saved
  thread after F5 during prefill. The same turn kept running; its final marker
  QA-AUTO-REOPEN-03-COMPLETED appeared in the reply and remained on reopening.
- Inline vision: pasted a synthetic red-left/blue-right PNG, sent a turn,
  refreshed during inference, and saw the same attachment and active Stop
  control. Qwen correctly identified both colors and positions. The final marker
  QA-VISION-RECONNECT-04-COMPLETED and attachment survived a subsequent F5.
- Full client detachment: a long text-only turn was still decoding (1,452
  tokens) when its dedicated browser tab was closed. No remaining browser tab
  was displaying that thread. After more than one minute with no client on
  that conversation, reopening it showed the completed reply and final marker
  QA-DETACH-05-COMPLETED. No second request was sent.
- Updated the 25 localized settings hints: temporary chats stop when their tab
  closes, and unsupported run types may also stop. Removed the obsolete claim
  that ordinary vision and all browser-panel turns necessarily stop. The 83
  targeted localization, personalization and durability tests passed.

On the next installed build (remote 29a7d6db0c065d44eb4d9b6b7b1a88687bc6b40d),
Qwen Q6 was loaded from the local cache and ran a coding-only media-manifest
exercise. The Python tool created a test file and a real terminal invocation
reported all five asserts passed and EXIT_OK. The reply reached
QA-SWAP-CODE-06-COMPLETED without an observed model switch. The user also
reported accessing Ganjalf from their phone while testing was underway, without
seeing the former device-lock message; no independently observed phone stream
or controlled network interruption is claimed.

The attempted explicit image request revealed an additional integration gap:
the server supports opt-in nonresident image swaps, but the client only offered
the Images pill and sent generate_image when a diffusion model was already
resident. The model correctly reported the tool was unavailable and did not
switch. The diffusion status now publishes a scoped chat_swap_available
capability (false by default, respecting credential and resident visibility).
The client considers that capability only for an unloaded image model, without
turning on the Images preference; image tool admission still requires a user
approval before an actual swap. Unit and route regression tests cover this
handshake, hidden residents, restricted credentials, and the disabled pill.
In the capability follow-up, 61 focused frontend tests, type checking and
Ruff passed; 210 backend tests passed across the swap, diffusion routes and video
tool suites. The other 25 diffusion-precision tests failed because PyTorch is
absent in the QA shell; running those exact 25 on the unchanged main
(aa06837) produced the same 25 missing-PyTorch errors.

Real acceptance on remote capability commit
054bc154e50a54ac49fdbf46a79e6e3fa1a3e7a5 (Linux/Brave, Qwen Q6):

- After the server restart, loaded the existing Qwen model. The composer offered
  Images without any resident image model. Activating that pill did not switch
  the model.
- Sent a request for one synthetic image. The model called generate_image and
  the UI showed Waiting for approval: generate_image with Allow, Always allow,
  and Deny. Selected Deny. The tool card reported Image not generated, the
  same Qwen model completed the turn with QA-SWAP-DENIED-07, and the model
  selector still explicitly displayed Loaded (UD-Q6_K_XL).
- The visible server log during the request confirmed a successful tool-confirm
  POST (200) and no matching unload, eviction, eject, swap or image-load events.
  Restored the Images preference to off after the test.

The original three reported regressions have now passed their focused live
acceptance scenarios. An affirmative real image render/restoration and a
controlled independent LAN network interruption have not been performed; the
user's phone observation above is reported separately. Incognito and specialized
legacy run exclusions remain as documented. The QA agent did not change LAN
settings or test the separate NemoChonk branch. At the time of this report,
main was unchanged; this branch is a candidate for PR/CI review and merge.
