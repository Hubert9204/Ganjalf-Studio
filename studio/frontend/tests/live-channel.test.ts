// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what a page hears of changes made on another device.

import assert from "node:assert/strict";
import { test } from "node:test";
import { type LiveTopics, createLiveChannel } from "../src/features/live/channel.ts";

type Answer = { topics: LiveTopics } | { error: true };

function setup() {
  const asked: string[] = [];
  const waiting: ((answer: Answer) => void)[] = [];
  let visible = true;
  const channel = createLiveChannel({
    wait: (since, signal) => {
      asked.push(since);
      return new Promise((resolve, reject) => {
        signal.addEventListener("abort", () => reject(new Error("aborted")));
        waiting.push((answer) =>
          "error" in answer ? reject(new Error("down")) : resolve(answer.topics),
        );
      });
    },
    wanted: () => visible,
    sleep: async () => {},
  });
  const answer = async (next: Answer) => {
    waiting.shift()?.(next);
    await new Promise((resolve) => setImmediate(resolve));
  };
  return { asked, waiting, channel, answer, show: (now: boolean) => { visible = now; channel.wake(); } };
}

test("a page hears of the topics it shows, and of each change once", async () => {
  const { asked, channel, answer } = setup();
  const heard: string[] = [];
  channel.on(["chats"], () => heard.push("chats"));
  channel.on(["work", "approvals"], () => heard.push("work"));
  await answer({ topics: { chats: "1", work: "1", approvals: "a" } });
  assert.deepEqual(heard, [], "the first answer is where it starts from");
  await answer({ topics: { chats: "2", work: "1", approvals: "a" } });
  await answer({ topics: { chats: "2", work: "1", approvals: "a" } });
  assert.deepEqual(heard, ["chats"]);
  await answer({ topics: { chats: "2", work: "2", approvals: "b" } });
  assert.deepEqual(heard, ["chats", "work"]);
  assert.equal(asked[1], "chats:1,work:1,approvals:a");
});

test("after a break everything is read again, once", async () => {
  const { asked, channel, answer } = setup();
  let heard = 0;
  channel.on(["chats"], () => heard++);
  await answer({ topics: { chats: "1" } });
  await answer({ error: true });
  await answer({ error: true });
  assert.equal(heard, 0, "nothing to read while the server is away");
  await answer({ topics: { chats: "1" } });
  assert.equal(heard, 1);
  assert.deepEqual(asked, ["", "chats:1", "", "", "chats:1"]);
});

test("out of view it does not listen, and back in view it hears what it missed", async () => {
  const { asked, waiting, channel, answer, show } = setup();
  let heard = 0;
  channel.on(["chats"], () => heard++);
  await answer({ topics: { chats: "1" } });
  show(false);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(asked.length, 2);
  waiting.length = 0;
  show(true);
  assert.equal(asked.at(-1), "chats:1");
  await answer({ topics: { chats: "5" } });
  assert.equal(heard, 1);
});

test("the last listener that leaves ends the connection, and another account starts anew", async () => {
  const { asked, waiting, channel, answer } = setup();
  const off = channel.on(["chats"], () => {});
  await answer({ topics: { chats: "1" } });
  off();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(asked.length, 2);
  waiting.length = 0;
  let heard = 0;
  channel.restart();
  channel.on(["chats"], () => heard++);
  assert.equal(asked.at(-1), "");
  await answer({ topics: { chats: "9" } });
  assert.equal(heard, 0);
});
