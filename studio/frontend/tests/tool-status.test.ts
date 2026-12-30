// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  NUDGE_TOOL_CALLS_STATUS,
  goesOn,
  queuedAhead,
  toolStatusKind,
  toolStatusText,
} from "../src/features/chat/utils/tool-status.ts";

test("the nudge status is the exact string the backend sends", () => {
  // Mirrors tool_call_parser.py; a reword on either side must break here.
  assert.equal(NUDGE_TOOL_CALLS_STATUS, "Nudging tool calls");
  assert.equal(toolStatusKind(NUDGE_TOOL_CALLS_STATUS), "nudge");
});

test("sandbox tools keep the terminal glyph", () => {
  for (const status of [
    "Running Python: print(1)",
    "Running Python...",
    "Running: ls -la",
    "Running command...",
    "Editing: chart.py",
    "Editing file...",
    "Compiling: led",
    "Calculating: V = R * I",
  ]) {
    assert.equal(toolStatusKind(status), "terminal", status);
  }
});

test("every other status keeps the globe", () => {
  for (const status of [
    "Searching: red square",
    "Reading: unsloth.ai",
    "Reading page...",
    "Searching documents: quarterly report",
    "Calling: get_weather",
  ]) {
    assert.equal(toolStatusKind(status), "web", status);
  }
});

test("a status that merely mentions nudging is not the nudge itself", () => {
  assert.equal(toolStatusKind("Calling: Nudging tool calls"), "web");
  assert.equal(toolStatusKind("Nudging tool calls again"), "web");
});

test("a reply waiting its turn says how many come first", () => {
  assert.equal(toolStatusKind("queued:2"), "queue");
  assert.equal(queuedAhead("queued:2"), 2);
  assert.equal(queuedAhead("Searching: queued:2"), null);
});

test("the label is in the user's language, the detail as it is", () => {
  const t = (key: string) => key.replace("chatUi.", "");
  const said = {
    "Running: ls -la": "doingRun: ls -la",
    "Running Python...": "doingRun…",
    "Continuing after a long thought...": "doingGoOn…",
    "Continuing the answer...": "doingGoOn…",
    "The answer was repeating itself; continuing...": "doingGoOn…",
    "Simulating: bcd": "doingRun: bcd",
    "Compiling: led": "doingRun: led",
    "Working out: beam bending": "doingCalculate: beam bending",
    "Correcting the code": "doingFixCode…",
    "Correcting the drawing": "doingFixDrawing…",
    "Checking the page before finishing": "doingCheckPage…",
    "The tool call was cut off by the output limit; asking for it again...": "doingAskAgain…",
    "Running agent: game-reviewer": "doingAgent: game-reviewer",
    "Reading: main.gd": "doingRead: main.gd",
    "Reading page...": "doingRead…",
    "Searching: treni (images: neve)": "doingSearch: treni (images: neve)",
    "Listing files: **/*": "doingSearch: **/*",
    "Editing: main.gd": "doingEdit: main.gd",
    "Generating image: a cat": "doingMake: a cat",
    "Generating music: soft piano": "doingMake: soft piano",
    "Preparing the storyboard, which a reviewer reads first": "doingStoryboard…",
    "Making the film and checking it": "doingFilm…",
    "Making the film in another format and checking it": "doingFilmFormat…",
    "Looking at how the film stands": "doingFilmStatus…",
    "Drawing the part: hook": "doingDraw: hook",
    "Working in: soundcraft": "doingInApp: soundcraft",
    "Checking page: index.html": "doingCheck: index.html",
    "Calling: game_studio": "usingTool: game_studio",
    "Updating the task list": "Updating the task list",
  };
  for (const [status, text] of Object.entries(said)) {
    assert.equal(toolStatusText(status, t), text);
  }
});

test("how far a tool has come is said in the user's words, and is no new tool", () => {
  const words = (key: string) => (key === "chatUi.doingMake" ? "Genera" : key);
  assert.equal(toolStatusText("Generating video: 35% · ~4 min", words), "Genera: 35% · ~4 min");
  assert.ok(goesOn("Generating video: 35% · ~4 min") && goesOn("Generating video: 5%"));
  for (const status of ["Generating video: a kite", "Calling: creative_generate"])
    assert.ok(!goesOn(status), status);
});
