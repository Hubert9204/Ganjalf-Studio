// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Mirrors NUDGE_TOOL_CALLS_STATUS in backend core/inference/tool_call_parser.py; keep in sync. */
export const NUDGE_TOOL_CALLS_STATUS = "Nudging tool calls";

export type ToolStatusKind = "nudge" | "terminal" | "web" | "queue";

/** "queued:2" from the backend's admission wait: how many replies the model gives before this one. */
export function queuedAhead(status: string): number | null {
  const found = /^queued:(\d+)$/.exec(status);
  return found ? Number(found[1]) : null;
}

export function toolStatusKind(status: string): ToolStatusKind {
  if (status === NUDGE_TOOL_CALLS_STATUS) {
    return "nudge";
  }
  if (queuedAhead(status) !== null) {
    return "queue";
  }
  // edit_file reports "Editing: name" and check_page "Checking page: name"; both are local, so no globe.
  return /^Correcting the (?:code|drawing)$/.test(status) || status.startsWith("Running") || status.startsWith("Editing") || status.startsWith("Checking page") || /^(?:Simulating|Compiling|Calculating|Working out): /.test(status)
    ? "terminal"
    : "web";
}

/** "Generating video: 35% · ~4 min": how far the tool already named has come. */
export const goesOn = (status: string): boolean => /^Generating (?:image|video): \d{1,3}%(?: ·|$)/.test(status);

const DOING = [
  // What the tool is called says it all, where it has a name of its own.
  [/^Waiting for approval: (?:command|file edit|computer use)$/, "shell.navigation.chatAwaitingApproval"],
  [/^Waiting for approval: /, "shell.navigation.chatAwaitingApproval"],
  [/^Running (?:agent|plan): /, "chatUi.doingAgent"],
  [/^Running(?: Python| command)?(?:: |\.\.\.$)/, "chatUi.doingRun"],
  [/^(?:Reading|Viewing image|Opening)(?: job output| page| a page| a file)?(?:: |\.\.\.$)/, "chatUi.doingRead"],
  [/^(?:Searching|Finding|Listing files)(?: code| images| browsing history)?(?:: |\.\.\.$)/, "chatUi.doingSearch"],
  [/^(?:Editing|Cutting media)(?: file)?(?:: |\.\.\.$)/, "chatUi.doingEdit"],
  [/^Generating (?:image|video|music|voice|media): /, "chatUi.doingMake"],
  // Creative Studio, minutes at a time: _creative_status in tool_loop_controller.py.
  [/^Preparing the storyboard, which a reviewer reads first$/, "chatUi.doingStoryboard"],
  [/^Making the film and checking it$/, "chatUi.doingFilm"],
  [/^Making the film in another format and checking it$/, "chatUi.doingFilmFormat"],
  [/^Looking at how the film stands$/, "chatUi.doingFilmStatus"],
  [/^Drawing the part: /, "chatUi.doingDraw"],
  [/^Working in: /, "chatUi.doingInApp"],
  [/^Checking (?:page|media): /, "chatUi.doingCheck"],
  [/^(?:Simulating|Compiling): /, "chatUi.doingRun"],
  [/^(?:Calculating|Working out): /, "chatUi.doingCalculate"],
  [/^Calling: /, "chatUi.usingTool"],
  // Said by the loop itself, llama_cpp.py: whole sentences, with no detail after them.
  [/^(?:Continuing (?:after a long thought|the answer)|The answer was repeating itself; continuing)\.\.\.$/, "chatUi.doingGoOn"],
  [/^Correcting the code$/, "chatUi.doingFixCode"],
  [/^Correcting the drawing$/, "chatUi.doingFixDrawing"],
  [/^Checking the page before finishing$/, "chatUi.doingCheckPage"],
  [/^The tool call was cut off by the output limit; asking for it again\.\.\.$/, "chatUi.doingAskAgain"],
] as const;

/** The backend's English label (tool_loop_controller.py) in the user's language; its detail stays as it is. */
export function toolStatusText(
  status: string,
  t: (key: (typeof DOING)[number][1]) => string,
): string {
  for (const [label, key] of DOING) {
    const found = label.exec(status);
    if (found) {
      const detail = status.slice(found[0].length).trim();
      return detail ? `${t(key)}: ${detail}` : `${t(key)}…`;
    }
  }
  return status;
}
