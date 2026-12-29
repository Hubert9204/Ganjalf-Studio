// SPDX-License-Identifier: AGPL-3.0-only
// Read aloud in a browser that has no voices says so, and what to do, in the reader's language.
import assert from "node:assert/strict";
import test from "node:test";
import { PHRASES } from "../src/i18n/phrases.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const NO_VOICE =
  "This browser has no voice to read with. In Settings › Voice, choose “Ganjalf model” as the engine.";

type Adapter = {
  StudioSpeechSynthesisAdapter: new () => { speak: (text: string) => { status: { type: string } } };
};

function read(voices: unknown[], failure: string): string[] {
  const shown: string[] = [];
  class Utterance {
    listeners: Record<string, (event: { error?: string }) => void> = {};
    addEventListener(name: string, listener: (event: { error?: string }) => void) {
      this.listeners[name] = listener;
    }
  }
  const synthesis = {
    getVoices: () => voices,
    cancel: () => {},
    speak: (utterance: Utterance) => utterance.listeners.error({ error: failure }),
  };
  const before = Object.getOwnPropertyDescriptor(globalThis, "window");
  Object.assign(globalThis, {
    window: { speechSynthesis: synthesis, SpeechSynthesisUtterance: Utterance },
    SpeechSynthesisUtterance: Utterance,
  });
  try {
    const { StudioSpeechSynthesisAdapter } = loadWithStubs<Adapter>(
      new URL("../src/features/chat/adapters/studio-speech-synthesis-adapter.ts", import.meta.url),
      {
        "@/features/auth": {},
        "../../settings/api/openai-model-catalog": {},
        "@/lib/format-fastapi-error": {},
        "../search-images/search-images": { stripSearchImageTokens: (text: string) => text },
        "../voice/speech-text": {},
        "../voice/tts-chunk-plan": {},
        "../utils/speech-text": { markdownToSpeechText: (text: string) => text },
        "../stores/external-providers-store": {},
        "../api/providers-api": {},
        "../external-providers": {},
        "@/features/settings/stores/voice-settings-store": {
          useVoiceSettingsStore: {
            getState: () => ({ ttsEngine: "system", ttsVoiceURI: "", ttsRate: 1, ttsPitch: 1, ttsVolume: 1 }),
          },
        },
        "@/lib/toast": { toast: { error: (message: string) => shown.push(message) } },
        "@/features/audio/audio-workspace-constants": {},
      },
    );
    new StudioSpeechSynthesisAdapter().speak("Prova");
  } finally {
    if (before) Object.defineProperty(globalThis, "window", before);
    else Reflect.deleteProperty(globalThis, "window");
    Reflect.deleteProperty(globalThis, "SpeechSynthesisUtterance");
  }
  return shown;
}

test("a browser without voices is told apart from a reading that failed", () => {
  const voice = { voiceURI: "it", name: "Voce", lang: "it-IT", default: true };
  assert.deepEqual(read([], "synthesis-failed"), [NO_VOICE]);
  assert.deepEqual(read([voice], "synthesis-failed"), ["Read aloud failed."]);
  // Stopped by the reader: nothing to say.
  assert.deepEqual(read([], "canceled"), []);
});

test("both notices are translated", () => {
  for (const text of [NO_VOICE, "Read aloud failed."])
    assert.ok(PHRASES[text], text);
});
