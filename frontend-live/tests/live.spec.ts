import { expect, test } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import type { APIRequestContext } from "@playwright/test";
import { readableApiError } from "../src/api";
import { buildAudienceCues } from "../src/audienceCues";
import {
  asrWordAlternatives,
  materiallyDifferentTranscriptions,
  wordDiff,
} from "../src/SegmentCard";
import {
  emptyLiveTranscript,
  liveTranscriptReducer,
  reconciledLiveStableText,
} from "../src/liveTranscript";
import {
  compareSpeechOrder,
  LIVE_CAPTION_TAB_ID,
  resolveReviewSelection,
} from "../src/reviewQueue";
import {
  applySourcePresentationEvent,
  presentedSegment,
  type SegmentSourcePresentations,
} from "../src/segmentPresentation";
import type { LiveEvent, LiveSegment } from "../src/types";

function segmentEvent(
  type: string,
  segment: LiveSegment,
  payload: Record<string, unknown> = {},
): LiveEvent {
  return {
    type,
    session_id: segment.session_id,
    seq: segment.revision,
    segment_id: segment.id,
    revision: segment.revision,
    occurred_at: segment.updated_at,
    payload: { ...payload, segment },
  };
}

async function endActiveSessions(request: APIRequestContext) {
  const previous = await request.get("/api/v2/sessions");
  if (!previous.ok()) return;
  for (const session of (await previous.json()) as Array<{
    id: string;
    status: string;
  }>) {
    if (session.status !== "ended") {
      await request.post(`/api/v2/sessions/${session.id}/end`);
    }
  }
}

async function expectNoTextOverflow(page: import("@playwright/test").Page) {
  const overflow = await page.evaluate(() => ({
    page: document.documentElement.scrollWidth - window.innerWidth,
    controls: Array.from(
      document.querySelectorAll(
        "button, a, label, small, strong, span, code",
      ),
    )
      .filter(
        (element) =>
          !element.classList.contains("audience-caption__label") &&
          (element.scrollWidth > element.clientWidth + 1 ||
            element.scrollHeight > element.clientHeight + 1),
      )
      .map((element) => (element.textContent ?? "").trim().slice(0, 100)),
  }));
  expect(overflow.page).toBeLessThanOrEqual(1);
  expect(overflow.controls).toEqual([]);
}

test("active Arabic never blanks or remounts while enrichment advances", async ({
  page,
  request,
}) => {
  test.setTimeout(35_000);
  await endActiveSessions(request);
  const response = await request.post("/api/v2/sessions", {
    data: {
      title: "Stable source presentation",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  const session = (await response.json()) as { id: string };
  await page.goto("/");
  await page.evaluate(() => {
    const state = {
      blanks: 0,
      remounts: 0,
      node: null as Element | null,
    };
    (window as unknown as { __captionStability: typeof state })
      .__captionStability = state;
    const inspect = () => {
      const node = document.querySelector(".active-review .segment-arabic");
      if (!node) return;
      if (state.node && state.node !== node) state.remounts += 1;
      state.node = node;
      if (!(node.textContent ?? "").trim()) state.blanks += 1;
    };
    new MutationObserver(() => requestAnimationFrame(inspect)).observe(
      document.body,
      { childList: true, characterData: true, subtree: true },
    );
  });

  const injected = await request.post(
    `/api/v2/sessions/${session.id}/segments`,
    {
      data: {
        text: "قال الله تعالى إن مع العسر يسرا",
        confidence: 0.9,
      },
    },
  );
  expect(injected.ok()).toBeTruthy();
  const created = (await injected.json()) as { id: string };
  await expect(page.locator(".active-review .segment-arabic")).toContainText(
    "قال الله",
    { timeout: 15_000 },
  );
  await expect
    .poll(async () => {
      const current = await request.get(`/api/v2/segments/${created.id}`);
      return ((await current.json()) as { stage: string }).stage;
    }, { timeout: 15_000 })
    .toMatch(/^(auto_pending|queued|review_required)$/);
  await page.waitForTimeout(100);
  const stability = await page.evaluate(
    () =>
      (window as unknown as {
        __captionStability: { blanks: number; remounts: number };
      }).__captionStability,
  );
  expect(stability.blanks).toBe(0);
  expect(stability.remounts).toBe(0);
  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("review tabs use speech order and incoming captions never steal focus", () => {
  const laterCreatedFirst = {
    id: "later-speech",
    start_seconds: 12,
    created_at: "2026-08-13T10:00:00Z",
  } as LiveSegment;
  const earlierCreatedLater = {
    id: "earlier-speech",
    start_seconds: 4,
    created_at: "2026-08-13T10:00:05Z",
  } as LiveSegment;

  expect(
    [laterCreatedFirst, earlierCreatedLater]
      .sort(compareSpeechOrder)
      .map((segment) => segment.id),
  ).toEqual(["earlier-speech", "later-speech"]);
  expect(
    resolveReviewSelection(
      "earlier-speech",
      ["earlier-speech", "middle-speech", "newest-speech"],
      true,
      false,
    ),
  ).toBe("earlier-speech");
  expect(
    resolveReviewSelection(
      null,
      ["middle-speech", "newest-speech"],
      true,
      false,
    ),
  ).toBe("middle-speech");
  expect(
    resolveReviewSelection(
      LIVE_CAPTION_TAB_ID,
      ["middle-speech"],
      true,
      true,
    ),
  ).toBe(LIVE_CAPTION_TAB_ID);
});

test("an atomic semantic commit leaves only the suffix in Live", () => {
  const initial = liveTranscriptReducer(emptyLiveTranscript, {
    type: "syncDraft",
    draft: {
      id: "draft-one",
      session_id: "session-one",
      revision: 7,
      token_cursor: 0,
      text: "الحمد لله رب العالمين ما يفتح الله للناس من رحمة",
      finalized_text: "الحمد لله رب العالمين ما يفتح الله للناس من رحمة",
      active_utterances: {},
      active_revisions: {},
      stable_tokens: [],
      asr_provider: "nemotron:test",
      asr_candidates: [],
      asr_uncertainty_reasons: [],
      confidence: null,
      start_seconds: 0,
      end_seconds: 4,
      stage_timings_ms: {},
      created_at: "2026-08-14T10:00:00Z",
      updated_at: "2026-08-14T10:00:01Z",
    },
    revision: 7,
    tokenCursor: 0,
  });
  const committed = liveTranscriptReducer(initial, {
    type: "syncDraft",
    draft: {
      id: "draft-two",
      session_id: "session-one",
      revision: 8,
      token_cursor: 4,
      text: "ما يفتح الله للناس من رحمة",
      finalized_text: "ما يفتح الله للناس من رحمة",
      active_utterances: {},
      active_revisions: {},
      stable_tokens: [],
      asr_provider: "nemotron:test",
      asr_candidates: [],
      asr_uncertainty_reasons: [],
      confidence: null,
      start_seconds: 1.5,
      end_seconds: 4,
      stage_timings_ms: {},
      created_at: "2026-08-14T10:00:00Z",
      updated_at: "2026-08-14T10:00:02Z",
    },
    revision: 8,
    tokenCursor: 4,
  });
  expect(reconciledLiveStableText(committed)).toBe(
    "ما يفتح الله للناس من رحمة",
  );

  const staleReplay = liveTranscriptReducer(committed, {
    type: "syncDraft",
    draft: null,
    revision: 7,
    tokenCursor: 0,
  });
  expect(staleReplay).toBe(committed);
});

test("caption presentation exposes one verified source update", () => {
  const base = {
    id: "source-commit",
    session_id: "session",
    revision: 2,
    stage: "final",
    bundle_status: "preparing",
    arabic_text: "قال الله ان الصبر",
    translations: {},
    asr_provider: "nemotron:test",
    translation_providers: {},
    translation_errors: {},
    translation_drafts: {},
    translation_warnings: {},
    asr_candidates: [],
    asr_uncertainty_reasons: [],
    verification_status: "pending",
    source_status: "provisional",
    confidence: null,
    start_seconds: 0,
    end_seconds: 2,
    references: [],
    review_reasons: [],
    published: false,
    text_runs: [{ kind: "speech", text: "قال الله ان الصبر" }],
    translation_runs: {},
    stage_timings_ms: {},
    translation_latencies_ms: {},
    created_at: "2026-08-14T10:00:00Z",
    updated_at: "2026-08-14T10:00:01Z",
  } as LiveSegment;
  let presentations: SegmentSourcePresentations = {};
  presentations = applySourcePresentationEvent(
    presentations,
    segmentEvent("semantic.unit_ready", base),
  );
  expect(presentedSegment(base, presentations[base.id]).arabic_text).toBe(
    "قال الله ان الصبر",
  );

  const cohere = {
    ...base,
    revision: 4,
    arabic_text: "قال الله إن الصبر",
    verification_status: "replaced",
  } as LiveSegment;
  presentations = applySourcePresentationEvent(
    presentations,
    segmentEvent("asr.verification_ready", cohere),
  );
  expect(presentedSegment(cohere, presentations[base.id]).arabic_text).toBe(
    "قال الله ان الصبر",
  );

  const ready = {
    ...cohere,
    revision: 5,
    source_status: "ready",
    source_ready_at: "2026-08-14T10:00:02Z",
    arabic_text: "قال الله إِنَّ الصَّبْرَ",
    references: [
      {
        id: "quran:test",
        kind: "quran",
        reference: "Quran test",
        title: "Quran test",
        confidence: 1,
        status: "verified",
        source_name: "Tanzil",
        canonical_translations: {},
        canonical_translation_replacements: {},
        canonical_translation_sources: {},
        exact: true,
        accepted: true,
        display_verified: true,
        decision: "auto_verified",
        alternate_references: [],
      },
    ],
    text_runs: [
      { kind: "speech", text: "قال الله " },
      {
        kind: "quran",
        text: "إِنَّ الصَّبْرَ",
        reference_id: "quran:test",
      },
    ],
  } as LiveSegment;
  presentations = applySourcePresentationEvent(
    presentations,
    segmentEvent("segment.source_ready", ready),
  );
  const committed = presentedSegment(ready, presentations[base.id]);
  expect(committed.arabic_text).toBe("قال الله إِنَّ الصَّبْرَ");
  expect(committed.text_runs.some((run) => run.kind === "quran")).toBe(true);

  const translating = {
    ...ready,
    revision: 6,
    stage: "translating",
  } as LiveSegment;
  presentations = applySourcePresentationEvent(
    presentations,
    segmentEvent("translation.started", translating),
  );
  expect(
    presentedSegment(translating, presentations[base.id]).arabic_text,
  ).toBe("قال الله إِنَّ الصَّبْرَ");
});

async function selectEditorText(
  editor: import("@playwright/test").Locator,
  text: string,
) {
  await editor.evaluate((element, selectedText) => {
    const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
    let offset = 0;
    let node = walker.nextNode();
    while (node) {
      const value = node.textContent ?? "";
      const index = value.indexOf(selectedText);
      if (index >= 0) {
        const range = document.createRange();
        range.setStart(node, index);
        range.setEnd(node, index + selectedText.length);
        const selection = window.getSelection();
        selection?.removeAllRanges();
        selection?.addRange(range);
        element.dispatchEvent(new MouseEvent("mouseup", { bubbles: true }));
        return;
      }
      offset += value.length;
      node = walker.nextNode();
    }
    throw new Error(`Could not select ${selectedText} after ${offset} characters`);
  }, text);
}

test("structured API validation errors remain readable", () => {
  expect(
    readableApiError(
      [
        {
          loc: ["body", "asr_engine"],
          msg: "Input should be adaptive or nemotron",
        },
      ],
      "422 Unprocessable Entity",
    ),
  ).toBe("asr_engine: Input should be adaptive or nemotron");
});

test("ASR comparison keeps rejected engine output out of edit suggestions", () => {
  expect(
    materiallyDifferentTranscriptions(
      "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ",
      "الحمد لله رب العالمين.",
    ),
  ).toBe(false);
  expect(
    materiallyDifferentTranscriptions(
      "قال الإمام ابن حبان",
      "قال الإمام ابن حبان رحمه الله",
    ),
  ).toBe(true);
  expect(
    wordDiff("قال الإمام ابن حبان", "قال الشيخ ابن حبان")
      .filter((part) => part.kind !== "same")
      .map((part) => [part.kind, part.words.join(" ")]),
  ).toEqual([
    ["removed", "الإمام"],
    ["added", "الشيخ"],
  ]);
  expect(
    asrWordAlternatives("قال الإمام ابن حبان", [
      {
        provider: "cohere_arabic",
        text: "قال الشيخ ابن حبان",
        latency_ms: 100,
        selected: false,
      },
      {
        provider: "nemotron",
        text: "قال الإمام ابن حبان",
        latency_ms: 50,
        selected: true,
      },
    ]),
  ).toEqual([]);
  expect(
    asrWordAlternatives(
      "فاستغفروه إنه موسيقى انه هو",
      [
        {
          provider: "nemotron",
          text: "فاستغفروه إنه موسيقى انه هو",
          latency_ms: 50,
          selected: true,
        },
        {
          provider: "cohere_arabic",
          text: "فاستغفروه إنه هو الغفور الرحيم",
          latency_ms: 100,
          selected: false,
        },
      ],
      true,
    ),
  ).toEqual([
    {
      start: 14,
      end: 27,
      current: "موسيقى انه هو",
      choices: [
        {
          provider: "cohere_arabic",
          replacement: "هو الغفور الرحيم",
        },
      ],
    },
  ]);
});

test("rejected ASR wording cannot overwrite the verified transcript", async ({
  page,
  request,
}) => {
  await endActiveSessions(request);
  const created = await request.post("/api/v2/sessions", {
    data: {
      title: "ASR alternative click",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  const session = (await created.json()) as { id: string };
  const source = "قال الإمام ابن حبان رحمه الله";
  const injected = await request.post(
    `/api/v2/sessions/${session.id}/segments`,
    { data: { text: source, confidence: 0.8 } },
  );
  const createdSegment = (await injected.json()) as { id: string };
  let segment: LiveSegment | null = null;
  await expect
    .poll(async () => {
      const response = await request.get(
        `/api/v2/segments/${createdSegment.id}`,
      );
      segment = (await response.json()) as LiveSegment;
      return segment.stage;
    })
    .toBe("review_required");
  const translated = await request.patch(
    `/api/v2/segments/${createdSegment.id}`,
    {
      data: {
        expected_revision: segment!.revision,
        translation: "Imam Ibn Hibban said, may Allah have mercy on him.",
      },
    },
  );
  expect(translated.ok()).toBeTruthy();

  await page.routeWebSocket(/\/events(?:\?|$)/, () => undefined);
  await page.route(
    new RegExp(`/api/v2/sessions/${session.id}/segments(?:\\?.*)?$`),
    async (route) => {
      const response = await route.fetch();
      const body = (await response.json()) as LiveSegment[];
      const target = body.find((item) => item.id === createdSegment.id);
      if (target) {
        target.asr_candidates = [
          {
            provider: "cohere",
            text: source,
            latency_ms: 100,
            selected: true,
          },
          {
            provider: "nemotron",
            text: "قال الشيخ ابن حبان رحمه الله",
            latency_ms: 80,
            selected: false,
          },
        ];
        target.asr_uncertainty_reasons = ["asr_engine_disagreement"];
        target.review_reasons = [
          ...new Set([...target.review_reasons, "asr_engine_disagreement"]),
        ];
      }
      await route.fulfill({ response, json: body });
    },
  );

  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "ASR alternative click" }),
  ).toBeVisible({ timeout: 15_000 });
  const editor = page.getByRole("textbox", { name: "Arabic" });
  await expect(editor.locator(".asr-alternative-word")).toHaveCount(0);
  await expect(page.locator(".active-review .segment-card")).toContainText(source);
  await expect
    .poll(async () => {
      const response = await request.get(`/api/v2/segments/${createdSegment.id}`);
      return ((await response.json()) as LiveSegment).arabic_text;
    })
    .toBe(source);
  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("interface switches fully between English, Arabic, and German without overflow", async ({
  page,
  request,
}) => {
  await endActiveSessions(request);
  await page.goto("/");

  await page.getByRole("button", { name: "AR", exact: true }).click();
  await expect(page.locator("html")).toHaveAttribute("lang", "ar");
  await expect(page.locator("html")).toHaveAttribute("dir", "rtl");
  await expect(
    page.getByRole("heading", { name: "جهّز القاعة المباشرة" }),
  ).toBeVisible();
  expect(
    await page.getByLabel("عنوان الجلسة").evaluate(
      (element) => getComputedStyle(element).direction,
    ),
  ).toBe("ltr");
  await expectNoTextOverflow(page);

  await page.getByRole("button", { name: "DE", exact: true }).click();
  await expect(page.locator("html")).toHaveAttribute("lang", "de");
  await expect(page.locator("html")).toHaveAttribute("dir", "ltr");
  await expect(
    page.getByRole("heading", { name: "Live-Raum vorbereiten" }),
  ).toBeVisible();
  await expectNoTextOverflow(page);

  await page.setViewportSize({ width: 820, height: 900 });
  await expectNoTextOverflow(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await expectNoTextOverflow(page);

  await page.goto("/audience");
  await page.getByRole("button", { name: "العربية", exact: true }).click();
  await expect(page.getByRole("heading", { name: "تعذّر الانضمام" })).toBeVisible();
  await expect(page.locator("html")).toHaveAttribute("dir", "rtl");
  await expectNoTextOverflow(page);
  await page.getByRole("button", { name: "Deutsch", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Beitritt nicht möglich" }),
  ).toBeVisible();
  await expectNoTextOverflow(page);
});

test("moderator can prepare a real-time online video source", async ({
  page,
  request,
}) => {
  await endActiveSessions(request);
  let resolvedUrl = "";
  await page.route("**/api/v2/media-sources", async (route) => {
    const payload = route.request().postDataJSON() as { url: string };
    resolvedUrl = payload.url;
    await route.fulfill({
      contentType: "application/json",
      status: 201,
      body: JSON.stringify({
        id: "7bbcc4fd-6868-4a27-a380-f8e765c4317b",
        title: "Test sermon video",
        duration_seconds: 601,
        uploader: "Mosque channel",
        webpage_url: payload.url,
        extractor: "Youtube",
        content_url:
          "/api/v2/media-sources/7bbcc4fd-6868-4a27-a380-f8e765c4317b/content",
      }),
    });
  });

  await page.goto("/");
  await page.getByLabel("Capture source").selectOption("video_url");
  await page.getByRole("textbox", { name: /^Video URL/ }).fill(
    "https://www.youtube.com/watch?v=test-sermon",
  );
  await page.getByRole("button", { name: "Prepare session" }).click();

  await expect(
    page.locator(".video-test-player").getByRole("heading", {
      name: "Test sermon video",
    }),
  ).toBeVisible({ timeout: 15_000 });
  await expect(
    page.getByText("Choose a starting point, then press Go live"),
  ).toBeVisible();
  expect(resolvedUrl).toBe(
    "https://www.youtube.com/watch?v=test-sermon",
  );
  await endActiveSessions(request);
});

function toneWav(seconds: number, rate = 48_000): Buffer {
  const samples = Math.round(seconds * rate);
  const wav = Buffer.alloc(44 + samples * 2);
  wav.write("RIFF", 0);
  wav.writeUInt32LE(36 + samples * 2, 4);
  wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(rate, 24);
  wav.writeUInt32LE(rate * 2, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36);
  wav.writeUInt32LE(samples * 2, 40);
  for (let i = 0; i < samples; i += 1) {
    wav.writeInt16LE(Math.round(Math.sin((2 * Math.PI * 220 * i) / rate) * 8_000), 44 + i * 2);
  }
  return wav;
}

test("video capture resumes by itself when the browser pauses its audio engine", async ({
  page,
  request,
}) => {
  // Safari pauses Web Audio in a muted background tab and never restarts it.
  // The studio must resume on its own; the in-app mute keeps capture running.
  // Test videos play as audio only: no picture is decoded.
  test.setTimeout(60_000);
  await endActiveSessions(request);
  const sourceId = "6b0a3d1e-9a8f-4c55-9d52-2f1f3c7c1a01";
  await page.addInitScript(() => {
    const Original = window.AudioContext;
    const contexts: AudioContext[] = [];
    (window as unknown as { __audioContexts: AudioContext[] }).__audioContexts = contexts;
    window.AudioContext = class extends Original {
      constructor(options?: AudioContextOptions) {
        super(options);
        contexts.push(this);
      }
    };
  });
  await page.route("**/api/v2/media-sources", (route) =>
    route.fulfill({
      contentType: "application/json",
      status: 201,
      body: JSON.stringify({
        id: sourceId,
        title: "Tone test video",
        duration_seconds: 40,
        webpage_url: "https://www.youtube.com/watch?v=tone",
        extractor: "Youtube",
        content_url: `/api/v2/media-sources/${sourceId}/content`,
      }),
    }),
  );
  await page.route(`**/api/v2/media-sources/${sourceId}/content`, (route) =>
    route.fulfill({ contentType: "audio/wav", body: toneWav(40) }),
  );
  await page.route("**/api/v2/sessions/*/preflight", (route) =>
    route.fulfill({ json: { ready: true, state: "ready", services: {} } }),
  );
  await page.route("**/api/v2/sessions/*/start", async (route) => {
    const url = route.request().url().replace(/\/start$/, "");
    const session = await (await route.fetch({ method: "GET", url })).json();
    await route.fulfill({ json: { ...session, status: "live" } });
  });
  await page.route("**/api/v2/sessions/*/sync", (route) => route.fulfill({ json: {} }));
  const packets: number[] = [];
  await page.routeWebSocket(/\/api\/v2\/sessions\/[^/]+\/audio/, (socket) => {
    socket.send(JSON.stringify({
      type: "capture.ready",
      payload: { audio_sample_cursor: 0, last_accepted_audio_seq: -1 },
    }));
    socket.onMessage((message) => {
      if (typeof message === "string") return;
      const seq = message.readUInt32LE(0);
      packets.push(Date.now());
      if (seq % 5 === 0) {
        socket.send(JSON.stringify({
          type: "audio.ack",
          payload: { audio_seq: seq, buffered_seconds: 0 },
        }));
      }
    });
  });

  await page.goto("/");
  await page.getByLabel("Capture source").selectOption("video_url");
  await page.getByRole("textbox", { name: /^Video URL/ }).fill("https://www.youtube.com/watch?v=tone");
  await page.getByRole("button", { name: "Prepare session" }).click();
  await expect(page.locator(".video-test-player").getByRole("heading", { name: "Tone test video" }))
    .toBeVisible({ timeout: 15_000 });
  await expect(page.locator(".video-test-player video")).toHaveCount(0);
  await page.getByRole("button", { name: "Go live" }).click();
  await expect.poll(() => packets.length, { timeout: 15_000 }).toBeGreaterThan(10);

  // Playback starts muted in the studio; muting silences playback, not capture.
  const unmute = page.getByRole("button", { name: "Unmute video sound" });
  await expect(unmute).toHaveAttribute("aria-pressed", "true");
  await unmute.click();
  await page.getByRole("button", { name: "Mute video sound" }).click();
  await expect(unmute).toHaveAttribute("aria-pressed", "true");
  const beforeMute = packets.length;
  await expect.poll(() => packets.length, { timeout: 5_000 }).toBeGreaterThan(beforeMute + 10);

  // The browser pauses the audio engine; capture comes back by itself.
  await page.evaluate(() =>
    (window as unknown as { __audioContexts: AudioContext[] }).__audioContexts.at(-1)!.suspend(),
  );
  const pausedAt = Date.now();
  await expect.poll(() => packets.filter((at) => at > pausedAt + 500).length, { timeout: 8_000 })
    .toBeGreaterThan(10);
  expect(await page.evaluate(() =>
    (window as unknown as { __audioContexts: AudioContext[] }).__audioContexts.at(-1)!.state,
  )).toBe("running");
  await endActiveSessions(request);
});

test("moderator exception workflow publishes to a mobile audience", async ({
  page,
  request,
  browser,
}) => {
  await endActiveSessions(request);

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Prepare the live room" })).toBeVisible();
  await page.getByLabel("Session title").fill("Venue rehearsal");
  await page.getByLabel("Speaker").fill("Imam Test");
  // Publication policy is an Advanced choice; the default is automatic.
  await page.getByRole("button", { name: "Advanced" }).click();
  await page.getByLabel("Publication policy").selectOption("review_all");
  await page.getByRole("button", { name: "Advanced" }).click();
  await page.getByLabel("German").uncheck();
  await page.getByRole("button", { name: "Prepare session" }).click();

  await expect(page.getByRole("heading", { name: "Venue rehearsal" })).toBeVisible();
  await page.getByRole("button", { name: "Advanced" }).click();
  await page
    .getByPlaceholder("اكتب النص العربي هنا")
    .fill("هذا درس عن الصبر");
  await page.getByRole("button", { name: "Add to review queue" }).click();

  const exception = page.locator(".segment-card").filter({
    hasText: "هذا درس عن الصبر",
  });
  await expect(
    exception.getByText("review required", { exact: true }),
  ).toBeVisible({ timeout: 15_000 });
  const englishEditor = exception.getByRole("textbox", { name: "English" });
  await englishEditor.fill("This is a lesson about patience.");
  await englishEditor.blur();
  await exception.getByRole("button", { name: /Publish/ }).click();

  await page.getByRole("button", { name: "Outputs", exact: true }).first().click();
  const audienceHref = await page
    .getByRole("link", { name: "Open audience view" })
    .getAttribute("href");
  expect(audienceHref).toBeTruthy();

  const mobile = await browser.newPage({ viewport: { width: 390, height: 844 } });
  await mobile.goto(audienceHref!);
  await expect(
    mobile.getByText("This is a lesson about patience."),
  ).toBeVisible();
  await expect(mobile.getByText("هذا درس عن الصبر")).toBeVisible();
  const overflow = await mobile.evaluate(
    () => document.documentElement.scrollWidth - window.innerWidth,
  );
  expect(overflow).toBeLessThanOrEqual(1);
  await mobile.close();
});

test("accepted Quran citation and reviewed source are visible to the audience", async ({
  page,
  request,
}) => {
  test.setTimeout(45_000);
  await endActiveSessions(request);
  const createdResponse = await request.post("/api/v2/sessions", {
    data: {
      title: "Quran source display",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en", "de"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  expect(createdResponse.ok()).toBeTruthy();
  const session = (await createdResponse.json()) as {
    id: string;
    audience_token: string;
  };
  const injectedResponse = await request.post(
    `/api/v2/sessions/${session.id}/segments`,
    { data: { text: "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ" } },
  );
  expect(injectedResponse.ok()).toBeTruthy();
  const injected = (await injectedResponse.json()) as { id: string };

  let segment: {
    revision: number;
    references: Array<{
      reference: string;
      accepted: boolean;
      canonical_translation_sources: Record<string, string>;
    }>;
  } | null = null;
  await expect
    .poll(
      async () => {
        const response = await request.get(`/api/v2/segments/${injected.id}`);
        if (!response.ok()) return "";
        segment = await response.json();
        return segment!.references
          .filter((reference) => reference.accepted)
          .map((reference) => reference.reference)
          .join(",");
      },
      { timeout: 25_000 },
    )
    .toContain("1:2");

  await expect
    .poll(
      async () => {
        const response = await request.get(`/api/v2/segments/${injected.id}`);
        if (!response.ok()) return "";
        segment = await response.json();
        const current = segment as typeof segment & {
          stage: string;
          translations: Record<string, string>;
        };
        return current?.stage === "review_required" &&
          current.translations.en && current.translations.de
          ? "ready"
          : "";
      },
      { timeout: 25_000 },
    )
    .toBe("ready");

  // Reference enrichment can add metadata after the bundle first becomes
  // reviewable. Publish the revision that is authoritative at action time,
  // just as the moderator client does after a revision conflict.
  const latestResponse = await request.get(`/api/v2/segments/${injected.id}`);
  expect(latestResponse.ok()).toBeTruthy();
  segment = await latestResponse.json();
  const publishResponse = await request.post(
    `/api/v2/segments/${injected.id}/publish`,
    { data: { expected_revision: segment!.revision } },
  );
  expect(publishResponse.ok()).toBeTruthy();

  await page.goto(
    `/audience?session=${session.id}&token=${encodeURIComponent(
      session.audience_token,
    )}`,
  );
  const sacredRuns = page.locator(".sacred-run--quran");
  await expect(sacredRuns.first()).toBeVisible();
  expect(await sacredRuns.count()).toBeGreaterThanOrEqual(2);
  const sacredRun = page.locator(
    ".audience-arabic .sacred-run--quran",
  );
  await expect(sacredRun.first()).toBeVisible();
  expect(await sacredRun.count()).toBeGreaterThan(0);
  expect(
    await sacredRun.evaluateAll((elements) =>
      elements.map((element) => element.getAttribute("data-reference")),
    ),
  ).toEqual(Array(await sacredRun.count()).fill("1:2"));
  expect(
    await sacredRun.evaluateAll((elements) =>
      elements.every((element) => element.getAttribute("role") !== "button"),
    ),
  ).toBe(true);
  const citations = page.locator(".audience-citation");
  await expect(citations.first()).toContainText("Quran");
  await expect(citations.first()).toContainText("1:2");
});

test("reviewer applies contextual Arabic and English replacements without typing", async ({
  page,
  request,
}) => {
  await endActiveSessions(request);
  const createdResponse = await request.post("/api/v2/sessions", {
    data: {
      title: "Reviewer shortcuts",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: ["إنما الأعمال بالنيات"],
    },
  });
  expect(createdResponse.ok()).toBeTruthy();
  const session = (await createdResponse.json()) as { id: string };
  const injectedResponse = await request.post(
    `/api/v2/sessions/${session.id}/segments`,
    { data: { text: "إنما العمال بالنيات والله أعلم" } },
  );
  expect(injectedResponse.ok()).toBeTruthy();
  const injected = (await injectedResponse.json()) as { id: string };

  let segment: {
    id: string;
    revision: number;
    stage: string;
    translation: string | null;
  } | null = null;
  await expect
    .poll(
      async () => {
        const response = await request.get(
          `/api/v2/sessions/${session.id}/segments`,
        );
        const segments = (await response.json()) as Array<NonNullable<typeof segment>>;
        segment = segments.find((item) => item.id === injected.id) ?? null;
        return segment?.stage;
      },
      { timeout: 15_000 },
    )
    .toBe("review_required");

  const translatedResponse = await request.patch(
    `/api/v2/segments/${injected.id}`,
    {
      data: {
        expected_revision: segment!.revision,
        translation: "Actions are judged by intentions, and God knows best.",
      },
    },
  );
  expect(translatedResponse.ok()).toBeTruthy();

  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Reviewer shortcuts" }),
  ).toBeVisible({ timeout: 15_000 });
  const card = page.locator(".segment-card");
  await expect(card).toHaveCount(1);
  const captionTabs = page.locator(".caption-tabs");
  await expect(captionTabs).toBeVisible();
  await expect(captionTabs.getByRole("tab")).toHaveCount(2);
  await expect(page.getByTestId("unified-arabic-flow")).toHaveCount(0);
  await captionTabs.getByRole("tab", { name: /Live speech/ }).click();
  await expect(page.getByTestId("unified-arabic-flow")).toBeVisible();
  await captionTabs.getByRole("tab").first().click();
  await expect(page.getByTestId("unified-arabic-flow")).toHaveCount(0);
  expect(
    await card.evaluate((element) => getComputedStyle(element).overflowY),
  ).toBe("visible");
  await expect(card).toContainText("إنما العمال بالنيات");
  const arabicEditor = card.getByRole("textbox", { name: "Arabic" });
  await selectEditorText(arabicEditor, "العمال");
  const arabicPanel = card.locator(".suggestion-panel");
  expect(
    await arabicPanel.evaluate((element) => getComputedStyle(element).position),
  ).toBe("fixed");
  await arabicPanel.getByRole("button", { name: "More alternatives" }).click();
  await arabicPanel.getByRole("button", { name: "Add previous word" }).click();
  await expect(arabicPanel.getByText("2 words selected")).toBeVisible();
  await expect(
    arabicPanel.getByText("إنما الأعمال", { exact: true }),
  ).toBeVisible();
  await expect(
    arabicPanel.locator(".suggestion-preview").filter({
      hasText: "إنما الأعمال بالنيات",
    }),
  ).toBeVisible();
  await arabicPanel.getByRole("button", { name: /إنما الأعمال/ }).click();
  await expect(arabicEditor).toContainText("الأعمال");

  const englishEditor = card.getByRole("textbox", { name: "English" });
  await englishEditor.fill(
    "Actions are judged by intentions, and God knows best.",
  );
  await englishEditor.blur();
  await expect(englishEditor).toContainText("Actions are judged");
  await selectEditorText(englishEditor, "Actions");
  const englishPanel = card.locator(".suggestion-panel");
  await expect(englishPanel.getByText("deeds", { exact: true })).toBeVisible();
  await expect(englishPanel.getByText("works", { exact: true })).toBeVisible();
  await englishPanel.getByRole("button", { name: /deeds/ }).click();
  await expect(englishEditor).toContainText("deeds");
  await card.getByRole("button", { name: "Undo replacement" }).click();
  await expect(englishEditor).toContainText("Actions");

  const displayFontSize = await englishEditor.evaluate(
    (element) => getComputedStyle(element).fontSize,
  );
  await selectEditorText(englishEditor, "judged");
  const inlineEditor = card.getByLabel("Type a replacement");
  await expect(inlineEditor).toBeFocused();
  await expect(inlineEditor).toHaveValue("judged");
  await inlineEditor.fill("assessed");
  await inlineEditor.press("Enter");
  await expect(englishEditor).toContainText("assessed");
  expect(
    await englishEditor.evaluate((element) => getComputedStyle(element).fontSize),
  ).toBe(displayFontSize);

  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("reviewer sees partial Hadith wording beside reviewed corpus excerpts", async ({
  page,
  request,
}) => {
  test.setTimeout(45_000);
  await endActiveSessions(request);
  const createdResponse = await request.post("/api/v2/sessions", {
    data: {
      title: "Hadith review",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en", "de"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  expect(createdResponse.ok()).toBeTruthy();
  const session = (await createdResponse.json()) as { id: string };
  const injectedResponse = await request.post(
    `/api/v2/sessions/${session.id}/segments`,
    {
      data: {
        text: "قال النبي صلى الله عليه وسلم إنما العمال بالنيات",
      },
    },
  );
  expect(injectedResponse.ok()).toBeTruthy();

  let reviewedReference = "";
  await expect
    .poll(
      async () => {
        const response = await request.get(
          `/api/v2/sessions/${session.id}/segments`,
        );
        const segments = (await response.json()) as Array<{
          references: Array<{ reference: string; source_name: string }>;
        }>;
        const reviewed = segments[0]?.references.find((reference) =>
          reference.source_name.startsWith("HadeethEnc reviewed"),
        );
        reviewedReference = reviewed?.reference ?? "";
        return Boolean(reviewedReference);
      },
      { timeout: 20_000 },
    )
    .toBe(true);

  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Hadith review" }),
  ).toBeVisible({ timeout: 15_000 });
  // Corpus row identifiers are retained in the backend provenance but the
  // production chip intentionally presents collection/number citations only.
  const reviewedDisplayReference = reviewedReference
    .split(" · ")
    .filter((part) => !part.startsWith("HadeethEnc "))
    .join(" · ");
  const reviewedChips = page
    .locator(".reference-chip--hadith")
    .filter({ hasText: reviewedDisplayReference });
  if ((await reviewedChips.count()) === 0) {
    // The reviewer UI intentionally shows the strongest source first and
    // keeps alternate matches behind one compact disclosure.
    await page.getByRole("button", { name: /other match/i }).click();
  }
  await expect(reviewedChips.first()).toBeVisible();
  await reviewedChips.first().click();
  const sourceDialog = page.getByRole("dialog", {
    name: reviewedDisplayReference,
  });
  await expect(sourceDialog.getByText("Spoken portion")).toBeVisible();
  await expect(
    sourceDialog.getByText("Complete reviewed source text"),
  ).toBeVisible();
  await expect(sourceDialog.getByText("English", { exact: true })).toBeVisible();
  await expect(sourceDialog.getByText("German", { exact: true })).toBeVisible();
  await expect(
    sourceDialog.getByRole("button", { name: "Apply reviewed source" }),
  ).toBeEnabled();
});

test("automatic publication gives the reviewer a visible hold window", async ({
  page,
  request,
}) => {
  test.setTimeout(45_000);
  await endActiveSessions(request);
  const createdResponse = await request.post("/api/v2/sessions", {
    data: {
      title: "Automatic review window",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en"],
      input_profile: "microphone",
      review_policy: "fast_safe_auto",
      auto_publish_delay_seconds: 20,
      phrase_hints: [],
    },
  });
  expect(createdResponse.ok()).toBeTruthy();
  const session = (await createdResponse.json()) as { id: string };
  const injectedResponse = await request.post(
    `/api/v2/sessions/${session.id}/segments`,
    {
      data: {
        text: "إِنَّ مَعَ الْعُسْرِ يُسْرًا",
        confidence: 0.95,
      },
    },
  );
  expect(injectedResponse.ok()).toBeTruthy();
  const segment = (await injectedResponse.json()) as { id: string };

  await expect
    .poll(
      async () => {
        const response = await request.get(`/api/v2/segments/${segment.id}`);
        return ((await response.json()) as { stage: string }).stage;
      },
      { timeout: 20_000 },
    )
    .toBe("auto_pending");

  await page.goto("/");
  const active = page.locator(".active-review .segment-card");
  await expect(
    active.getByText(/Publishes automatically in \d+s/),
  ).toBeVisible();
  const primaryActions = active.locator(".review-primary-actions");
  await expect(
    primaryActions.getByRole("button", { name: "Hold for review" }),
  ).toBeVisible();
  const arabicEditor = active.getByRole("textbox", { name: "Arabic" });
  await expect(arabicEditor).toBeVisible();

  // Focus acquires the temporary edit lease before a zero-delay publication
  // can race the first keystroke. Saving starts a fresh automatic countdown.
  await arabicEditor.focus();
  let response = await request.get(`/api/v2/segments/${segment.id}`);
  expect(((await response.json()) as { stage: string }).stage).toBe("review_required");
  await arabicEditor.fill("إِنَّ مَعَ الْعُسْرِ يُسْرًا حقا");
  await expect
    .poll(async () => {
      const response = await request.get(`/api/v2/segments/${segment.id}`);
      const current = (await response.json()) as {
        stage: string;
        auto_publish_at: string | null;
      };
      return `${current.stage}:${current.auto_publish_at}`;
    })
    .toBe("review_required:null");
  await arabicEditor.blur();
  await expect
    .poll(async () => {
      const currentResponse = await request.get(`/api/v2/segments/${segment.id}`);
      const current = (await currentResponse.json()) as {
        stage: string;
        auto_publish_at: string | null;
      };
      return `${current.stage}:${Boolean(current.auto_publish_at)}`;
    }, { timeout: 15_000 })
    .toBe("auto_pending:true");
  await primaryActions.getByRole("button", { name: "Hold for review" }).click();
  await expect(
    primaryActions.getByRole("button", { name: "Publish next" }),
  ).toBeVisible();
  await expect(
    primaryActions.getByRole("button", { name: "Discard caption" }),
  ).toBeVisible();

  page.once("dialog", (dialog) => dialog.accept());
  await primaryActions
    .getByRole("button", { name: "Discard caption" })
    .click();
  await expect(
    page.locator(
      ".active-review .segment-card:not(.segment-card--live-only)",
    ),
  ).toHaveCount(0);
  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("review fills the page and an active word edit survives thought completion", async ({
  page,
  request,
}) => {
  test.setTimeout(45_000);
  await endActiveSessions(request);
  const createdResponse = await request.post("/api/v2/sessions", {
    data: {
      title: "Completion-safe review",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  expect(createdResponse.ok()).toBeTruthy();
  const session = (await createdResponse.json()) as { id: string };
  const injectedResponse = await request.post(
    `/api/v2/sessions/${session.id}/segments`,
    {
      data: {
        text: "شرح الإمام اليوم",
        confidence: 0.95,
      },
    },
  );
  const segment = (await injectedResponse.json()) as { id: string };
  await expect
    .poll(async () => {
      const response = await request.get(`/api/v2/segments/${segment.id}`);
      return ((await response.json()) as { stage: string }).stage;
    })
    .toBe("review_required");

  await page.goto("/");
  await expect(
    page.locator(".studio-header__controls").getByLabel("Audio input"),
  ).toBeVisible();
  await expect(
    page.locator(".focused-studio__main .production-live-toolbar"),
  ).toHaveCount(0);
  const [headerBox, signalBox, inputBox, actionBox, meterBox] =
    await Promise.all([
      page.locator(".studio-header").boundingBox(),
      page
        .locator(".header-live-controls .toolbar-signal")
        .boundingBox(),
      page
        .locator(".header-live-controls .toolbar-input")
        .boundingBox(),
      page
        .locator(".header-live-controls .toolbar-actions")
        .boundingBox(),
      page.locator(".header-live-controls .meter").boundingBox(),
    ]);
  expect(headerBox).not.toBeNull();
  expect(signalBox).not.toBeNull();
  expect(inputBox).not.toBeNull();
  expect(actionBox).not.toBeNull();
  expect(meterBox).not.toBeNull();
  expect(headerBox!.height).toBeLessThanOrEqual(116);
  expect(meterBox!.width).toBeLessThanOrEqual(90);
  const controlCenters = [signalBox!, inputBox!, actionBox!].map(
    (box) => box.y + box.height / 2,
  );
  expect(Math.max(...controlCenters) - Math.min(...controlCenters)).toBeLessThan(
    2,
  );

  const main = page.locator(".focused-studio__main");
  const review = page.locator(".review-workspace");
  const unifiedArabic = page.locator(
    ".active-review > .segment-card > .review-field--arabic",
  );
  const [mainBox, reviewBox] = await Promise.all([
    main.boundingBox(),
    review.boundingBox(),
  ]);
  expect(mainBox).not.toBeNull();
  expect(reviewBox).not.toBeNull();
  expect(reviewBox!.width / mainBox!.width).toBeGreaterThan(0.97);
  await expect(page.locator(".live-workspace")).toHaveCount(0);
  await expect(unifiedArabic).toHaveCount(1);

  const active = page.locator(".active-review .segment-card");
  const arabicEditor = active.getByRole("textbox", { name: "Arabic" });
  await selectEditorText(arabicEditor, "الإمام");
  await page.getByRole("button", { name: "More alternatives", exact: true }).click();
  const inlineEditor = page.getByLabel("Type a replacement");
  await expect(inlineEditor).toBeVisible();
  await inlineEditor.fill("الشيخ");

  const beforeCompletion = (await (
    await request.get(`/api/v2/segments/${segment.id}`)
  ).json()) as { revision: number };
  const completionResponse = await request.patch(
    `/api/v2/segments/${segment.id}`,
    {
      data: {
        expected_revision: beforeCompletion.revision,
        arabic_text: "شرح الإمام اليوم في المسجد بعد الصلاة",
      },
    },
  );
  expect(completionResponse.ok()).toBeTruthy();
  await expect
    .poll(async () => {
      const response = await request.get(`/api/v2/segments/${segment.id}`);
      return ((await response.json()) as { stage: string }).stage;
    })
    .toBe("review_required");
  await expect(arabicEditor).toContainText("المسجد");
  await expect(inlineEditor).toBeVisible();
  await expect(inlineEditor).toHaveValue("الشيخ");

  await inlineEditor.press("Enter");
  await expect(page.getByLabel("Type a replacement")).toHaveCount(0);
  await expect(active.locator(".review-field--arabic")).toContainText(
    "شرح الشيخ اليوم في المسجد بعد الصلاة",
  );
  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("reviewer sees the authoritative Hadith source and can discard a bad caption", async ({
  page,
  request,
}) => {
  test.setTimeout(45_000);
  await endActiveSessions(request);
  const createdResponse = await request.post("/api/v2/sessions", {
    data: {
      title: "Hadith source correction",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  expect(createdResponse.ok()).toBeTruthy();
  const session = (await createdResponse.json()) as { id: string };
  const injectedResponse = await request.post(
    `/api/v2/sessions/${session.id}/segments`,
    {
      data: {
        text:
          "طُبُتُمْ وَطَابَ مَمْشَاكُمْ وَتَبَوَّأْتُمْ " +
          "مِنَ الْجَنَّةِ مَنْزِلَ آمِنٍ",
      },
    },
  );
  expect(injectedResponse.ok()).toBeTruthy();
  const segment = (await injectedResponse.json()) as { id: string };

  await expect
    .poll(
      async () => {
        const response = await request.get(`/api/v2/segments/${segment.id}`);
        if (!response.ok()) {
          return "";
        }
        const current = (await response.json()) as {
          references: Array<{ reference: string }>;
        };
        return current.references.map((item) => item.reference).join(",");
      },
      { timeout: 20_000 },
    )
    .toContain("Jami' al-Tirmidhi 2008");

  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Hadith source correction" }),
  ).toBeVisible({ timeout: 15_000 });
  const referenceStrip = page.locator(".reference-strip").first();
  await expect(referenceStrip.locator(".reference-chip")).toHaveCount(1);
  // Near-identical corpus rows are one narration cluster. Its chip carries
  // all confirmed collection citations instead of presenting duplicates as
  // competing matches.
  await expect(
    referenceStrip.getByRole("button", { name: /other match/i }),
  ).toHaveCount(0);
  const referenceChip = page
    .locator(".reference-chip--hadith")
    .filter({ hasText: "Jami' al-Tirmidhi 2008" });
  await expect(referenceChip).toHaveCount(1);
  await referenceChip.click();
  const reviewed = page.getByRole("dialog", {
    name: /Jami' al-Tirmidhi 2008/,
  });
  await expect(reviewed).toBeVisible();
  await expect(reviewed.getByText("Hadith", { exact: true })).toBeVisible();
  await expect(reviewed).not.toContainText("Quran");
  await expect(reviewed).not.toContainText("آمِنٍ");
  await expect(
    reviewed.getByRole("link", { name: "Open source" }),
  ).toHaveAttribute(
    "href",
    "https://hadeethenc.com/ar/browse/hadith/3442",
  );
  await expect(
    reviewed.getByRole("link", { name: "Verify collection reference" }),
  ).toHaveAttribute("href", "https://sunnah.com/tirmidhi:2008");
  await expect(
    reviewed.getByText("Complete reviewed source text"),
  ).toBeVisible();
  const canonicalSource = reviewed.locator("section").filter({
    hasText: "Complete reviewed source text",
  });
  await expect(canonicalSource.locator("[lang='ar']")).toContainText(
    "وَطَابَ مَمْشَاكَ",
  );
  await reviewed.getByRole("button", { name: "Close source" }).click();

  const active = page.locator(".active-review .segment-card");
  page.once("dialog", (dialog) => dialog.accept());
  await active
    .locator(".review-primary-actions")
    .getByRole("button", { name: "Discard caption" })
    .click();
  await expect(
    page.locator(
      ".active-review .segment-card:not(.segment-card--live-only)",
    ),
  ).toHaveCount(0);
  expect(
    (await request.get(`/api/v2/segments/${segment.id}`)).status(),
  ).toBe(404);
  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("audience switches between simultaneous English and German captions", async ({
  page,
  request,
  browser,
}) => {
  await endActiveSessions(request);
  const createdResponse = await request.post("/api/v2/sessions", {
    data: {
      title: "Bilingual captions",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en", "de"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  expect(createdResponse.ok()).toBeTruthy();
  const session = (await createdResponse.json()) as { id: string };
  const injectedResponse = await request.post(
    `/api/v2/sessions/${session.id}/segments`,
    { data: { text: "السلام عليكم ورحمة الله" } },
  );
  const injected = (await injectedResponse.json()) as { id: string };
  let segment: { id: string; revision: number; stage: string } | null = null;
  await expect
    .poll(
      async () => {
        const response = await request.get(
          `/api/v2/sessions/${session.id}/segments`,
        );
        const segments = (await response.json()) as Array<
          NonNullable<typeof segment>
        >;
        segment = segments.find((item) => item.id === injected.id) ?? null;
        return segment?.stage;
      },
      { timeout: 15_000 },
    )
    .toBe("review_required");
  let translated;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    const current = await request.get(`/api/v2/segments/${injected.id}`);
    const currentSegment = (await current.json()) as { revision: number };
    translated = await request.patch(`/api/v2/segments/${injected.id}`, {
      data: {
        expected_revision: currentSegment.revision,
        translations: {
          en: "Peace and the mercy of Allah be upon you.",
          de: "Friede und Allahs Barmherzigkeit seien mit euch.",
        },
      },
    });
    if (translated.status() !== 409) break;
  }
  if (!translated) throw new Error("Translation update was not attempted");
  expect(translated.ok()).toBeTruthy();

  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Bilingual captions" }),
  ).toBeVisible({ timeout: 15_000 });
  const card = page.locator(".segment-card");
  await expect(card).toContainText("English");
  await expect(card).toContainText("German");
  await card.getByRole("button", { name: /Publish/ }).click();
  await page.getByRole("button", { name: "Outputs", exact: true }).first().click();
  const audienceHref = await page
    .getByRole("link", { name: "Open audience view" })
    .getAttribute("href");
  expect(audienceHref).toBeTruthy();

  const mobile = await browser.newPage({ viewport: { width: 390, height: 844 } });
  await mobile.goto(audienceHref!);
  await expect(
    mobile.getByText("Peace and the mercy of Allah be upon you."),
  ).toBeVisible();
  await mobile.getByRole("button", { name: "German", exact: true }).click();
  await expect(
    mobile.getByText("Friede und Allahs Barmherzigkeit seien mit euch."),
  ).toBeVisible();
  await expect(mobile.getByText("السلام عليكم ورحمة الله")).toBeVisible();
  const overflow = await mobile.evaluate(
    () => document.documentElement.scrollWidth - window.innerWidth,
  );
  expect(overflow).toBeLessThanOrEqual(1);
  await mobile.close();
  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("audience exposes one continuous cue stream and pauses following while browsing", async ({
  page,
}) => {
  const createdAt = "2026-07-28T12:00:00.000Z";
  const segments = Array.from({ length: 6 }, (_, index) => ({
    id: `segment-${index + 1}`,
    session_id: "audience-history",
    revision: 1,
    arabic_text:
      index === 5
        ? "النص السابق السادس طويل بما يكفي لاختبار تمدد بطاقة العرض مع النص العربي الكامل من دون قص أو خروج من حدود البطاقة على شاشة الهاتف الصغيرة"
        : `النص السابق ${index + 1}`,
    translation:
      index === 5
        ? "Caption 6 is deliberately long enough to verify that an audience card grows naturally with its complete translation instead of forcing the text outside a rigid fixed-height box."
        : `Caption ${index + 1}`,
    translations: {
      en:
        index === 5
          ? "Caption 6 is deliberately long enough to verify that an audience card grows naturally with its complete translation instead of forcing the text outside a rigid fixed-height box."
          : `Caption ${index + 1}`,
    },
    references: [],
    published: true,
    stage: "published",
    review_reasons: [],
    created_at: new Date(
      new Date(createdAt).getTime() + index * 1_000,
    ).toISOString(),
    updated_at: new Date(
      new Date(createdAt).getTime() + index * 1_000,
    ).toISOString(),
  }));

  await page.route(
    "**/api/v2/sessions/audience-history/segments?token=*",
    (route) =>
      route.fulfill({
        contentType: "application/json",
        json: segments,
      }),
  );
  await page.route(
    "**/api/v2/sessions/audience-history?token=*",
    (route) =>
      route.fulfill({
        contentType: "application/json",
        json: {
          id: "audience-history",
          title: "Audience history",
          speaker: "Imam Test",
          target_locale: "en",
          target_locales: ["en"],
          status: "live",
        },
      }),
  );

  await page.routeWebSocket(/\/sessions\/audience-history\/events/, socket => {
    socket.send(JSON.stringify({ type: "stream.snapshot", seq: 0, payload: {
      session: { id: "audience-history", title: "Audience history", speaker: "Imam Test", target_locales: ["en"], status: "live", caption_delivery: "verified" }, segments,
    } }));
  });
  await page.goto(
    "/audience?session=audience-history&token=audience-history-token",
  );

  const cards = page.locator(".caption-stage .audience-caption");
  await expect(cards).toHaveCount(6);
  await expect(page.locator(".caption-stage")).toContainText("Caption 6");
  await expect(cards.last()).toHaveClass(/is-focused/);
  await expect(page.locator(".audience-caption__pair")).toHaveCount(6);
  await expect(
    cards.last().locator(".audience-caption__translation-pane .audience-caption__label"),
  ).toHaveText("English");
  await expect(
    cards.last().locator(".audience-caption__arabic-pane .audience-caption__label"),
  ).toHaveText("Arabic source");
  await expect(cards.first()).not.toBeInViewport();

  const settings = page.locator('summary[aria-label="Display settings"]');
  await settings.click();
  const pace = page.getByRole("group", { name: "Caption pace" });
  await expect(pace.getByRole("button", { name: "1.25×" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await pace.getByRole("button", { name: "2×" }).click();
  await expect
    .poll(() => page.evaluate(() => localStorage.getItem("iltp-caption-pace")))
    .toBe("2");
  await settings.click();

  await cards.first().scrollIntoViewIfNeeded();
  await cards.first().click();
  await expect(cards.first()).toHaveClass(/is-focused/);
  await expect(page.getByRole("button", { name: "Return to live" })).toBeVisible();
  await page.getByRole("button", { name: "Return to live" }).click();
  await expect(cards.last()).toHaveClass(/is-focused/);

  await page.setViewportSize({ width: 390, height: 844 });
  await expect(cards).toHaveCount(6);
  await expectNoTextOverflow(page);
  const verticallyOverflowingCards = await cards.evaluateAll((elements) =>
    elements
      .filter((element) => element.scrollHeight > element.clientHeight + 1)
      .map((element) => (element.textContent ?? "").trim().slice(0, 80)),
  );
  expect(verticallyOverflowingCards).toEqual([]);
});

test("new queued captions are visible and selectable before timed playback reaches them", async ({
  page,
}) => {
  await page.addInitScript({
    content: `
      localStorage.setItem("iltp-caption-pace", "0.75");
      window.__audienceSockets = [];
      class AudienceTestSocket {
        constructor() {
          window.__audienceSockets.push(this);
          setTimeout(() => this.onopen && this.onopen(new Event("open")), 0);
        }
        close() {
          if (this.onclose) this.onclose(new Event("close"));
        }
      }
      window.WebSocket = AudienceTestSocket;
      window.__emitAudienceEvent = (event) => {
        for (const socket of window.__audienceSockets) {
          if (socket.onmessage) {
            socket.onmessage({ data: JSON.stringify(event) });
          }
        }
      };
    `,
  });
  const initial = {
    id: "queued-segment-0",
    session_id: "queued-audience",
    revision: 1,
    arabic_text: "هذا هو المقطع الأول المعروض الآن",
    translation:
      "This is the first caption currently being shown to the audience at a comfortable reading pace",
    translations: {
      en: "This is the first caption currently being shown to the audience at a comfortable reading pace",
    },
    references: [],
    published: true,
    stage: "published",
    review_reasons: [],
    created_at: "2026-07-28T12:00:00.000Z",
    updated_at: "2026-07-28T12:00:00.000Z",
  };
  await page.route(
    "**/api/v2/sessions/queued-audience/segments?token=*",
    (route) => route.fulfill({ contentType: "application/json", json: [initial] }),
  );
  await page.route(
    "**/api/v2/sessions/queued-audience?token=*",
    (route) =>
      route.fulfill({
        contentType: "application/json",
        json: {
          id: "queued-audience",
          title: "Queued audience",
          speaker: "Imam Test",
          target_locale: "en",
          target_locales: ["en"],
          status: "live",
        },
      }),
  );
  await page.goto(
    "/audience?session=queued-audience&token=queued-audience-token",
  );
  await page.evaluate((segment) => {
    (window as unknown as { __emitAudienceEvent: (event: unknown) => void }).__emitAudienceEvent({
      type: "stream.snapshot", seq: 0, payload: {
        session: { id: "queued-audience", title: "Queued audience", target_locales: ["en"], status: "live", caption_delivery: "verified" }, segments: [segment],
      },
    });
  }, initial);
  await expect(page.locator(".audience-caption")).toHaveCount(1);

  const incoming = Array.from({ length: 3 }, (_, index) => ({
    ...initial,
    id: `queued-segment-${index + 1}`,
    arabic_text: `هذا مقطع قادم رقم ${index + 1} ويمكن قراءته الآن`,
    translation: `Upcoming caption ${index + 1} is visible now so listeners can read ahead`,
    translations: {
      en: `Upcoming caption ${index + 1} is visible now so listeners can read ahead`,
    },
    created_at: new Date(Date.parse(initial.created_at) + (index + 1) * 1_000).toISOString(),
    updated_at: new Date(Date.parse(initial.updated_at) + (index + 1) * 1_000).toISOString(),
  }));
  await page.evaluate((segments) => {
    const runtime = window as unknown as {
      __emitAudienceEvent: (event: unknown) => void;
    };
    segments.forEach((segment, index) =>
      runtime.__emitAudienceEvent({
        type: "segment.published",
        session_id: "queued-audience",
        seq: index + 1,
        occurred_at: segment.created_at,
        payload: { segment },
      }),
    );
  }, incoming);

  const cards = page.locator(".audience-caption");
  await expect(cards).toHaveCount(4);
  await expect(page.locator(".audience-caption.is-queued")).toHaveCount(2);
  await page.getByRole("button", { name: "View newest caption" }).click();
  await expect(cards.last()).toHaveClass(/is-focused/);
  await expect(cards.last()).toBeInViewport();
  await expect(page.getByRole("button", { name: "Return to live" })).toBeVisible();
});

test("live transcript reducer never removes stable text or a newer utterance", () => {
  let state = liveTranscriptReducer(emptyLiveTranscript, {
    type: "partial",
    utteranceId: "older",
    text: "الحمد لله رب العالمين",
    stableText: "الحمد لله رب",
  });
  state = liveTranscriptReducer(state, {
    type: "partial",
    utteranceId: "older",
    text: "الحمد لله الرحمن",
    stableText: "الحمد",
  });
  expect(state.utterances[0].stable).toBe("الحمد لله رب");

  state = liveTranscriptReducer(state, {
    type: "partial",
    utteranceId: "newer",
    text: "ثم قال النبي",
    stableText: "ثم قال",
  });
  state = liveTranscriptReducer(state, {
    type: "final",
    utteranceId: "older",
    semanticPending: true,
    segment: {
      id: "semantic-1",
      arabic_text: "الحمد لله رب العالمين",
    } as LiveSegment,
  });
  expect(state.pendingText).toBe("الحمد لله رب العالمين");
  expect(state.utterances.map((item) => item.id)).toEqual(["newer"]);

  state = liveTranscriptReducer(state, {
    type: "semanticReady",
    segmentId: "semantic-1",
  });
  // Completed text transfers to its caption tab exactly once. Newer speech
  // remains live, but the completed unit is no longer duplicated here.
  expect(state.pendingText).toBe("");
  expect(state.pendingSegmentId).toBeNull();
  expect(state.utterances[0].stable).toBe("ثم قال");
  expect(reconciledLiveStableText(state)).toBe("ثم قال");

  state = liveTranscriptReducer(state, {
    type: "partial",
    utteranceId: "newer",
    text: "ثم قال النبي صلى الله عليه وسلم",
    stableText: "ثم قال النبي",
  });
  expect(state.pendingText).toBe("");
  expect(reconciledLiveStableText(state)).toBe("ثم قال النبي");
});

test("repeated raw hypotheses advance past a pinned native stable frontier", () => {
  let state = liveTranscriptReducer(emptyLiveTranscript, {
    type: "partial",
    utteranceId: "handoff",
    text: "قال الله سبحانه وتعالى إن",
    stableText: "قال الله",
  });
  state = liveTranscriptReducer(state, {
    type: "partial",
    utteranceId: "handoff",
    text: "قال الله سبحانه وتعالى إن الله",
    // Reproduce the native handoff bug: the supplied stable field remains
    // pinned even though two consecutive raw snapshots agree beyond it.
    stableText: "قال الله",
  });

  expect(reconciledLiveStableText(state)).toBe(
    "قال الله سبحانه وتعالى إن",
  );
});

test("semantic transfer clears only its completed text from the live tab", () => {
  let state = liveTranscriptReducer(emptyLiveTranscript, {
    type: "final",
    utteranceId: "completed",
    semanticPending: true,
    segment: {
      id: "semantic-completed",
      arabic_text: "هذا كلام مكتمل",
    } as LiveSegment,
  });
  state = liveTranscriptReducer(state, {
    type: "partial",
    utteranceId: "current-live",
    text: "وهذا كلام جديد مستمر",
    stableText: "وهذا كلام جديد",
  });

  expect(reconciledLiveStableText(state)).toBe(
    "هذا كلام مكتمل وهذا كلام جديد",
  );

  state = liveTranscriptReducer(state, {
    type: "semanticReady",
    segmentId: "semantic-completed",
  });

  expect(reconciledLiveStableText(state)).toBe("وهذا كلام جديد");
  expect(state.utterances.map((utterance) => utterance.id)).toEqual([
    "current-live",
  ]);
});

test("live transcript visually completes a handoff word without duplicating it", () => {
  let state = liveTranscriptReducer(emptyLiveTranscript, {
    type: "final",
    utteranceId: "older",
    semanticPending: true,
    segment: {
      id: "semantic-1",
      arabic_text: "أحمده سبحانه وأشكره وأست",
    } as LiveSegment,
  });
  state = liveTranscriptReducer(state, {
    type: "partial",
    utteranceId: "newer",
    text: "وأستعينه وأستغفره",
    stableText: "وأستعينه وأستغفره",
  });

  expect(reconciledLiveStableText(state)).toBe(
    "أحمده سبحانه وأشكره وأستعينه وأستغفره",
  );
});

test("live transcript withholds a forced handoff word-piece", () => {
  let state = liveTranscriptReducer(emptyLiveTranscript, {
    type: "final",
    utteranceId: "forced-edge",
    semanticPending: true,
    displayStableText: "أحمده سبحانه",
    edgeTailPending: true,
    segment: {
      id: "semantic-edge",
      arabic_text: "أحمده سبحانه وأست",
    } as LiveSegment,
  });

  expect(reconciledLiveStableText(state)).toBe("أحمده سبحانه");
  expect(state.edgeTailPending).toBe(true);

  state = liveTranscriptReducer(state, {
    type: "partial",
    utteranceId: "overlap-manager",
    text: "وأستعينه وأستغفره",
    stableText: "وأستعينه وأستغفره",
  });

  expect(reconciledLiveStableText(state)).toBe(
    "أحمده سبحانه وأستعينه وأستغفره",
  );
  expect(state.edgeTailPending).toBe(false);
});

test("audience cue presentation preserves every locale", () => {
  const arabic =
    "قال الإمام إن الصبر نور، وإن اليقين قوة. ثم شرح المعنى للناس بكلمات واضحة ومفيدة للجميع.";
  const english =
    "The imam said that patience is light, and certainty is strength. He then explained the meaning to everyone in clear and useful words.";
  const german =
    "Der Imam sagte, Geduld sei Licht und Gewissheit sei Stärke. Danach erklärte er allen die Bedeutung mit klaren und hilfreichen Worten.";
  const segment = {
    id: "cue-segment",
    arabic_text: arabic,
    translation: english,
    translations: { en: english, de: german },
    text_runs: [{ kind: "speech", text: arabic }],
    translation_runs: {
      en: [{ kind: "speech", text: english }],
      de: [{ kind: "speech", text: german }],
    },
    references: [],
  } as LiveSegment;
  const cues = buildAudienceCues(segment, ["en", "de"]);
  expect(cues).toHaveLength(1);
  expect(cues.map((cue) => cue.arabicText).join("")).toBe(arabic);
  expect(cues.map((cue) => cue.translations.en).join("")).toBe(english);
  expect(cues.map((cue) => cue.translations.de).join("")).toBe(german);
  expect(cues.every((cue) => cue.durationMs >= 2_200 && cue.durationMs <= 10_000)).toBe(true);
});

test("audience cues keep short related sentences together", () => {
  const arabic =
    "الصبر نور ويعين المؤمن على الثبات في الشدائد. ثم تحدث الإمام عن اليقين.";
  const english =
    "Patience is light. The imam then explained steadfastness in hardship and spoke about certainty.";
  const german =
    "Geduld ist Licht. Danach erklärte der Imam Standhaftigkeit in Prüfungen und sprach über Gewissheit.";
  const segment = {
    id: "semantic-alignment",
    arabic_text: arabic,
    translation: english,
    translations: { en: english, de: german },
    text_runs: [{ kind: "speech", text: arabic }],
    translation_runs: {
      en: [{ kind: "speech", text: english }],
      de: [{ kind: "speech", text: german }],
    },
    references: [],
  } as LiveSegment;

  const cues = buildAudienceCues(segment, ["en", "de"]);

  expect(cues).toHaveLength(1);
  expect(cues.map((cue) => cue.arabicText).join("")).toBe(arabic);
  expect(cues.map((cue) => cue.translations.en).join("")).toBe(english);
  expect(cues.map((cue) => cue.translations.de).join("")).toBe(german);
});

test("audience cues never divide Quran or Hadith runs", () => {
  const sacredCases = [
    {
      id: "quran-cue",
      kind: "quran" as const,
      arabic:
        "إن الله يبشرك بكلمة منه اسمه المسيح عيسى ابن مريم وجيها في الدنيا والآخرة ومن المقربين",
      english:
        "Allah gives you good news of a Word from Him, whose name is the Messiah, Jesus son of Mary, honoured in this world and the Hereafter",
    },
    {
      id: "hadith-cue",
      kind: "hadith" as const,
      arabic:
        "إنما الأعمال بالنيات وإنما لكل امرئ ما نوى فمن كانت هجرته إلى الله ورسوله فهجرته إلى الله ورسوله",
      english:
        "Actions are judged by intentions, and each person will have only what they intended, so whoever emigrated for Allah and His Messenger did so for them",
    },
  ];

  for (const item of sacredCases) {
    const arabicPrefix = "ثم تلا الإمام ";
    const arabicSuffix = " ثم شرح المعنى للناس بعبارة واضحة ومختصرة";
    const englishPrefix = "The imam then recited: ";
    const englishSuffix = " He then explained its meaning clearly to everyone.";
    const arabic = `${arabicPrefix}${item.arabic}${arabicSuffix}`;
    const english = `${englishPrefix}${item.english}${englishSuffix}`;
    const segment = {
      id: item.id,
      arabic_text: arabic,
      translation: english,
      translations: { en: english },
      text_runs: [
        { kind: "speech", text: arabicPrefix },
        { kind: item.kind, text: item.arabic, reference_id: item.id },
        { kind: "speech", text: arabicSuffix },
      ],
      translation_runs: {
        en: [
          { kind: "speech", text: englishPrefix },
          { kind: item.kind, text: item.english, reference_id: item.id },
          { kind: "speech", text: englishSuffix },
        ],
      },
      references: [],
    } as LiveSegment;

    const cues = buildAudienceCues(segment, ["en"]);
    expect(cues.length).toBeGreaterThan(1);
    const sacredArabicCues = cues.filter((cue) =>
      cue.arabicRuns.some((run) => run.kind === item.kind),
    );
    const sacredEnglishCues = cues.filter((cue) =>
      cue.translationRuns.en?.some((run) => run.kind === item.kind),
    );
    expect(sacredArabicCues).toHaveLength(1);
    expect(sacredEnglishCues).toHaveLength(1);
    expect(
      sacredArabicCues[0].arabicRuns
        .filter((run) => run.kind === item.kind)
        .map((run) => run.text)
        .join(""),
    ).toBe(item.arabic);
    expect(
      sacredEnglishCues[0].translationRuns.en
        ?.filter((run) => run.kind === item.kind)
        .map((run) => run.text)
        .join(""),
    ).toBe(item.english);
  }
});

test("Arabic discourse clauses stay paired with their translated sentences", () => {
  const arabic =
    "قال سبحانه وجعل لكم من أزواجكم بنين وحفدة وأخبر سبحانه أنهم أنهم هبة منه لعباده فقال عن إبراهيم";
  const english =
    "He said, “Glory be to Him!” He created for you from your spouses sons and descendants. He also informed them that they are a gift from Him to His servants. Then He said about Abraham.";
  const german =
    "Er sagte: „Gepriesen sei Er!“ Er gab euch aus euren Ehepartnern Söhne und Nachkommen. Er teilte mit, dass sie eine Gabe für Seine Diener sind. Dann sprach Er über Abraham.";
  const segment = {
    id: "arabic-discourse-alignment",
    arabic_text: arabic,
    translation: english,
    translations: { en: english, de: german },
    text_runs: [{ kind: "speech", text: arabic }],
    translation_runs: {
      en: [{ kind: "speech", text: english }],
      de: [{ kind: "speech", text: german }],
    },
    references: [],
  } as LiveSegment;

  const cues = buildAudienceCues(segment, ["en", "de"]);

  expect(cues).toHaveLength(3);
  expect(cues.map((cue) => cue.arabicText.trim())).toEqual([
    "قال سبحانه وجعل لكم من أزواجكم بنين وحفدة",
    "وأخبر سبحانه أنهم أنهم هبة منه لعباده",
    "فقال عن إبراهيم",
  ]);
  expect(cues.map((cue) => cue.translations.en?.trim())).toEqual([
    "He said, “Glory be to Him!” He created for you from your spouses sons and descendants.",
    "He also informed them that they are a gift from Him to His servants.",
    "Then He said about Abraham.",
  ]);
  expect(cues.map((cue) => cue.translations.de?.trim())).toEqual([
    "Er sagte: „Gepriesen sei Er!“ Er gab euch aus euren Ehepartnern Söhne und Nachkommen.",
    "Er teilte mit, dass sie eine Gabe für Seine Diener sind.",
    "Dann sprach Er über Abraham.",
  ]);
});

test("an unmatched Arabic comma cannot pull a cue away from translated sentences", () => {
  const arabic =
    "دلوقتي احنا بنعمل test للموديل حتى بتكلم يعني بدخل كلمات انجليزي في النص ونشوف الوضع عامل ازاي (هذا موضوع تصويري ) نعم، لكن الظاهر أن الكلمات الانجليزية ليست مقارنة بلغتنا";
  const english =
    "Now we’re doing tests on the model, so that it can speak. That is, we put English words into the text and see what happens. (This is a photography-related topic.) Yes, but it seems that the English words aren’t comparable to our language.";
  const german =
    "Jetzt machen wir Tests für den Modelltext, damit er sprechen kann. Das heißt, wir fügen englische Wörter in den Text ein und sehen dann, wie die Situation aussieht. (Das ist ein Fotografie-Thema.) Ja, aber anscheinend sind die englischen Wörter nicht mit unserer Sprache vergleichbar.";
  const segment = {
    id: "sparse-arabic-punctuation",
    arabic_text: arabic,
    translation: english,
    translations: { en: english, de: german },
    text_runs: [{ kind: "speech", text: arabic }],
    translation_runs: {
      en: [{ kind: "speech", text: english }],
      de: [{ kind: "speech", text: german }],
    },
    references: [],
  } as LiveSegment;

  const cues = buildAudienceCues(segment, ["en", "de"]);

  expect(cues.map((cue) => cue.arabicText).join("")).toBe(arabic);
  expect(cues.map((cue) => cue.translations.en).join("")).toBe(english);
  expect(cues.map((cue) => cue.translations.de).join("")).toBe(german);
  expect(cues.map((cue) => cue.arabicText.trim())).toEqual([
    "دلوقتي احنا بنعمل test للموديل حتى بتكلم يعني بدخل كلمات انجليزي في النص ونشوف الوضع عامل ازاي",
    "(هذا موضوع تصويري ) نعم، لكن الظاهر أن الكلمات الانجليزية ليست مقارنة بلغتنا",
  ]);
  expect(cues[0].translations.en?.trim()).toBe(
    "Now we’re doing tests on the model, so that it can speak. That is, we put English words into the text and see what happens.",
  );
  expect(cues[1].translations.en?.trim()).toBe(
    "(This is a photography-related topic.) Yes, but it seems that the English words aren’t comparable to our language.",
  );
});

test("an earlier review blocker holds later ready captions in order", async ({
  page,
  request,
}) => {
  await endActiveSessions(request);
  const createdResponse = await request.post("/api/v2/sessions", {
    data: {
      title: "Ordered review queue",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  expect(createdResponse.ok()).toBeTruthy();
  const session = (await createdResponse.json()) as { id: string };
  const firstResponse = await request.post(
    `/api/v2/sessions/${session.id}/segments`,
    {
    data: { text: "إن الصبر نور والله يحب الصابرين", confidence: 0.5 },
    },
  );
  const firstCreated = (await firstResponse.json()) as { id: string };
  const secondResponse = await request.post(
    `/api/v2/sessions/${session.id}/segments`,
    {
    data: { text: "هذا درس عن الصبر", confidence: 0.9 },
    },
  );
  const secondCreated = (await secondResponse.json()) as { id: string };

  let orderedSegments: Array<{
    id: string;
    revision: number;
    stage: string;
    published: boolean;
  }> = [];
  await expect
    .poll(
      async () => {
        const response = await request.get(
          `/api/v2/sessions/${session.id}/segments`,
        );
        const segments = (await response.json()) as Array<{
          stage: string;
          published: boolean;
          id: string;
          revision: number;
        }>;
        orderedSegments = segments;
        return orderedSegments.map((segment) => segment.stage).join(",");
      },
      { timeout: 15_000 },
    )
    .toBe("review_required,review_required");

  for (const [id, translation] of [
    [firstCreated.id, "Patience is a light and Allah loves the patient."],
    [secondCreated.id, "This is a lesson about patience."],
  ] as const) {
    const current = orderedSegments.find((segment) => segment.id === id)!;
    const response = await request.patch(`/api/v2/segments/${id}`, {
      data: {
        expected_revision: current.revision,
        translation,
      },
    });
    expect(response.ok()).toBeTruthy();
  }

  await page.goto("/");
  let activeCard = page.locator(".active-review .segment-card");
  const first = activeCard.filter({
    hasText: "إن الصبر نور والله يحب الصابرين",
  });
  await expect(first.getByText("review required", { exact: true })).toBeVisible();
  await expect(
    first.getByRole("button", { name: "Publish next", exact: true }),
  ).toBeEnabled();
  const secondQueueItem = page.locator(".caption-tabs [role=tab]").filter({
    hasText: "هذا درس عن الصبر",
  });
  await expect(secondQueueItem).toBeVisible();
  await secondQueueItem.click();
  activeCard = page.locator(".active-review .segment-card");
  await expect(
    activeCard.getByRole("button", { name: "Waiting in order", exact: true }),
  ).toBeDisabled();

  await page.locator(".caption-tabs [role=tab]").filter({
    hasText: "إن الصبر نور والله يحب الصابرين",
  }).click();
  await first
    .getByRole("button", { name: "Publish next", exact: true })
    .click();
  await expect(
    page.locator(".active-review .segment-card").getByRole("button", {
      name: "Publish next",
      exact: true,
    }),
  ).toBeEnabled();
  await page.locator(".active-review .segment-card")
    .getByRole("button", { name: "Publish next", exact: true })
    .click();
  await expect(page.getByText("Review queue clear", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: /Published/ }).click();
  await expect(page.locator(".production-history-list .segment-card")).toHaveCount(2);
  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("review follows the oldest completed caption while live speech continues", async ({
  page,
  request,
}) => {
  test.setTimeout(45_000);
  await endActiveSessions(request);
  const createdResponse = await request.post("/api/v2/sessions", {
    data: {
      title: "Oldest caption review",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  expect(createdResponse.ok()).toBeTruthy();
  const session = (await createdResponse.json()) as { id: string };

  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Oldest caption review" }),
  ).toBeVisible({ timeout: 15_000 });
  const tabs = page.locator(".caption-tabs");
  const liveTab = tabs.getByRole("tab", { name: /Live speech/ });
  await expect(liveTab).toHaveAttribute("aria-selected", "true");
  await expect(page.getByTestId("unified-arabic-flow")).toBeVisible();

  const firstResponse = await request.post(
    `/api/v2/sessions/${session.id}/segments`,
    { data: { text: "هذا هو المقطع الأول المكتمل", confidence: 0.9 } },
  );
  const first = (await firstResponse.json()) as { id: string };
  await expect(
    page.locator(".active-review .segment-card"),
  ).toContainText("هذا هو المقطع الأول المكتمل", { timeout: 15_000 });
  await expect(liveTab).toHaveAttribute("aria-selected", "false");

  const secondResponse = await request.post(
    `/api/v2/sessions/${session.id}/segments`,
    { data: { text: "وهذا هو المقطع الثاني المكتمل", confidence: 0.9 } },
  );
  const second = (await secondResponse.json()) as { id: string };
  await expect(tabs.getByRole("tab")).toHaveCount(3, { timeout: 15_000 });
  await expect(
    page.locator(".active-review .segment-card"),
  ).toContainText("هذا هو المقطع الأول المكتمل");

  for (const [id, translation] of [
    [first.id, "This is the first completed caption."],
    [second.id, "This is the second completed caption."],
  ] as const) {
    await expect
      .poll(async () => {
        const response = await request.get(`/api/v2/segments/${id}`);
        return ((await response.json()) as { stage: string }).stage;
      }, { timeout: 15_000 })
      .toBe("review_required");
    const current = (await (
      await request.get(`/api/v2/segments/${id}`)
    ).json()) as { revision: number };
    const updated = await request.patch(`/api/v2/segments/${id}`, {
      data: {
        expected_revision: current.revision,
        translation,
      },
    });
    expect(updated.ok()).toBeTruthy();
  }

  const activeCard = page.locator(".active-review .segment-card");
  await activeCard
    .getByRole("button", { name: "Publish next", exact: true })
    .click();
  await expect(activeCard).toContainText("وهذا هو المقطع الثاني المكتمل");
  await expect(
    tabs.getByRole("tab").filter({ hasText: "وهذا هو المقطع الثاني المكتمل" }),
  ).toHaveAttribute("aria-selected", "true");

  await activeCard
    .getByRole("button", { name: "Publish next", exact: true })
    .click();
  await expect(page.getByTestId("unified-arabic-flow")).toBeVisible();
  await expect(liveTab).toHaveAttribute("aria-selected", "true");
  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("keyboard review keeps speech order and caption history is restorable", async ({
  page,
  request,
}) => {
  await endActiveSessions(request);
  const created = await request.post("/api/v2/sessions", {
    data: {
      title: "Keyboard review",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  const session = (await created.json()) as { id: string };
  const first = (await (
    await request.post(`/api/v2/sessions/${session.id}/segments`, {
      data: { text: "المقطع الأول", confidence: 0.9 },
    })
  ).json()) as { id: string };
  const second = (await (
    await request.post(`/api/v2/sessions/${session.id}/segments`, {
      data: { text: "المقطع الثاني", confidence: 0.9 },
    })
  ).json()) as { id: string };

  for (const [id, translation] of [
    [first.id, "The first caption."],
    [second.id, "The second caption."],
  ] as const) {
    await expect
      .poll(async () => {
        const response = await request.get(`/api/v2/segments/${id}`);
        return ((await response.json()) as { stage: string }).stage;
      })
      .toBe("review_required");
    const current = (await (
      await request.get(`/api/v2/segments/${id}`)
    ).json()) as { revision: number };
    expect(
      (
        await request.patch(`/api/v2/segments/${id}`, {
          data: {
            expected_revision: current.revision,
            translation,
          },
        })
      ).ok(),
    ).toBeTruthy();
  }

  await page.goto("/");
  const active = page.locator(".active-review .segment-card");
  await expect(active).toContainText("المقطع الأول");
  await page.keyboard.press("j");
  await expect(active).toContainText("المقطع الثاني");
  await page.keyboard.press("k");
  await expect(active).toContainText("المقطع الأول");
  await page.keyboard.press("Alt+Enter");
  await expect(active).toContainText("المقطع الثاني");

  await active.getByText("More actions", { exact: true }).click();
  await active.getByRole("button", { name: "Edit full caption" }).click();
  const concurrent = (await (
    await request.get(`/api/v2/segments/${second.id}`)
  ).json()) as { revision: number };
  expect(
    (
      await request.patch(`/api/v2/segments/${second.id}`, {
        data: {
          expected_revision: concurrent.revision,
          translation: "A concurrent moderator wording.",
        },
      })
    ).ok(),
  ).toBeTruthy();
  await active.getByLabel("Arabic").fill("المقطع الثاني المصحح");
  await active.getByRole("button", { name: "Save revision" }).click();
  await expect(
    active.getByText("Another moderator changed this caption"),
  ).toBeVisible();
  await active.getByRole("button", { name: "Keep my version" }).click();
  await expect(active).toContainText("المقطع الثاني المصحح");
  await active.getByText("More actions", { exact: true }).click();
  await active.getByRole("button", { name: "History" }).click();
  await expect(
    active.getByText("المقطع الثاني", { exact: true }).first(),
  ).toBeVisible();
  await active.getByRole("button", { name: "Restore this wording" }).first().click();
  await expect(active).toContainText("المقطع الثاني");
  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("incomplete audience links fail clearly on a narrow screen", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/audience");
  await expect(page.getByRole("heading", { name: "Unable to join" })).toBeVisible();
  await expect(page.getByText(/Scan the QR code/)).toBeVisible();
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - window.innerWidth,
  );
  expect(overflow).toBeLessThanOrEqual(1);
});

test("the complete moderator workflow is available on a phone viewport", async ({
  page,
  request,
}) => {
  await endActiveSessions(request);
  const createdResponse = await request.post("/api/v2/sessions", {
    data: {
      title: "Phone moderator rehearsal",
      speaker: "Imam Test",
      mode: "local_only",
      asr_engine: "nemotron",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en", "de"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  expect(createdResponse.ok()).toBeTruthy();
  const session = (await createdResponse.json()) as { id: string };

  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");

  await expect(
    page.getByRole("heading", { name: "Phone moderator rehearsal" }),
  ).toBeVisible();
  await expect(page.getByRole("button", { name: "Go live" })).toBeVisible({
    timeout: 30_000,
  });
  await expect(
    page.getByRole("navigation", { name: "Studio views" }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Live transcript and review" }),
  ).toBeVisible();
  await expect(page.getByText("Review queue clear", { exact: true })).toBeVisible();
  const mobileMeter = await page
    .locator(".header-live-controls .meter")
    .boundingBox();
  expect(mobileMeter).not.toBeNull();
  expect(mobileMeter!.width).toBeLessThanOrEqual(90);
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - window.innerWidth,
  );
  expect(overflow).toBeLessThanOrEqual(1);
  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("focused mode hides technical controls until Advanced is enabled", async ({
  page,
  request,
}) => {
  await endActiveSessions(request);
  const created = await request.post("/api/v2/sessions", {
    data: {
      title: "Focused studio",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en", "de"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  const session = (await created.json()) as { id: string };

  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Live transcript and review" }),
  ).toBeVisible();
  await expect(page.locator(".studio-status")).toHaveCount(1);
  await expect(
    page.getByRole("button", { name: "Outputs", exact: true }),
  ).toHaveCount(1);
  await expect(page.getByText("Manual transcript", { exact: true })).toHaveCount(0);
  await expect(page.getByText(/Speechmatics|Azure/i)).toHaveCount(0);
  await page.getByRole("button", { name: "Outputs", exact: true }).click();
  const drawer = page.getByRole("dialog", { name: "Audience & phone access" });
  await expect(drawer).toBeVisible();
  await expect(drawer.getByRole("button", { name: "Close" })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(drawer).toHaveCount(0);
  await page.getByRole("button", { name: "Advanced" }).click();
  await expect(page.getByText("Manual transcript", { exact: true })).toBeVisible();
  await page.reload();
  await expect(page.getByText("Manual transcript", { exact: true })).toHaveCount(0);
  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("focused studio has no serious accessibility violations", async ({
  page,
  request,
}) => {
  await endActiveSessions(request);
  await page.goto("/");
  const results = await new AxeBuilder({ page }).analyze();
  expect(
    results.violations.filter((violation) =>
      violation.impact === "critical" || violation.impact === "serious"
    ),
  ).toEqual([]);
});

test("advanced model choices expose provider reasons and persist defaults", async ({
  page,
  request,
}) => {
  await endActiveSessions(request);
  await page.goto("/");
  await page.getByRole("button", { name: "Advanced" }).click();

  const transcription = page.getByLabel("Transcription mode");
  const translation = page.getByLabel("Translation model");
  // The one tested default: Verified + automatic translation.
  await expect(transcription).toHaveValue("adaptive");
  await expect(translation).toHaveValue("auto");
  await expect(page.getByLabel("Processing location")).toHaveValue("cloud_allowed");
  await expect(
    translation.locator('option[value="deepl"]'),
  ).toHaveAttribute("disabled", "");

  await translation.selectOption("local");
  await page.getByLabel("Processing location").selectOption("local_only");
  await page.getByRole("button", { name: "Set selected models as default" }).click();
  await expect(
    page.getByText("Default models saved on this device", { exact: true }),
  ).toBeVisible();

  await page.reload();
  await page.getByRole("button", { name: "Advanced" }).click();
  await expect(transcription).toHaveValue("adaptive");
  await expect(translation).toHaveValue("local");
  await expect(page.getByLabel("Processing location")).toHaveValue("local_only");

  await page.getByRole("button", { name: "Use recommended defaults" }).click();
  await expect(translation).toHaveValue("auto");
  await expect(page.getByLabel("Processing location")).toHaveValue("cloud_allowed");
  await page.reload();
  await page.getByRole("button", { name: "Advanced" }).click();
  await expect(translation).toHaveValue("auto");
});

test("pointing at a caption pauses its countdown until the pointer leaves", async ({
  page,
  request,
}) => {
  test.setTimeout(60_000);
  await endActiveSessions(request);
  const createdResponse = await request.post("/api/v2/sessions", {
    data: {
      title: "Hover pause",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en"],
      input_profile: "microphone",
      review_policy: "fast_safe_auto",
      auto_publish_delay_seconds: 4,
      phrase_hints: [],
    },
  });
  expect(createdResponse.ok()).toBeTruthy();
  const session = (await createdResponse.json()) as { id: string };
  await page.goto("/");
  const injectedResponse = await request.post(`/api/v2/sessions/${session.id}/segments`, {
    data: { text: "إِنَّ مَعَ الْعُسْرِ يُسْرًا", confidence: 0.95 },
  });
  expect(injectedResponse.ok()).toBeTruthy();
  const segment = (await injectedResponse.json()) as { id: string };
  const stage = async () => {
    const response = await request.get(`/api/v2/segments/${segment.id}`);
    const current = (await response.json()) as { stage: string; published: boolean };
    return current.published ? "published" : current.stage;
  };
  const active = page.locator(".active-review .segment-card");
  await expect(active.getByText(/Publishes automatically in \d+s/)).toBeVisible({ timeout: 20_000 });

  await active.locator(".segment-card__header").hover();
  await expect(active.getByText(/Paused while you read · \d+s left/)).toBeVisible();
  await page.waitForTimeout(6_000); // longer than the 4 s window
  expect(await stage()).toBe("auto_pending");

  await page.mouse.move(2, 2);
  await expect.poll(stage, { timeout: 8_000 }).toBe("published");
  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("phones listen to spoken translation that follows the language picker", async ({
  page,
  request,
}) => {
  await endActiveSessions(request);
  const createdResponse = await request.post("/api/v2/sessions", {
    data: {
      title: "Spoken translation",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en", "de"],
      spoken_locales: ["en", "de"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  expect(createdResponse.ok()).toBeTruthy();
  const session = (await createdResponse.json()) as {
    id: string;
    audience_token: string;
    spoken_locales: string[];
  };
  expect(session.spoken_locales).toEqual(["en", "de"]);

  const audienceUrl = `/audience?session=${session.id}&token=${encodeURIComponent(session.audience_token)}`;
  await page.addInitScript(() => window.localStorage.setItem("iltp-caption-language", "en"));
  const spokenCues: string[] = [];
  page.on("websocket", (socket) => socket.on("framereceived", (frame) => {
    const text = typeof frame.payload === "string" ? frame.payload : frame.payload.toString();
    if (text.includes('"speech.cue"')) spokenCues.push(text);
  }));
  await page.goto(audienceUrl);
  const listen = page.getByRole("button", { name: "Listen in English" });
  await expect(listen).toBeVisible({ timeout: 15_000 });
  await expect(page.getByText("AI translation voice")).toBeVisible();

  const english = page.waitForResponse((response) => response.url().includes("/audio/en.mp3"));
  await listen.click();
  const englishResponse = await english;
  expect(englishResponse.status()).toBe(200);
  expect(englishResponse.headers()["content-type"]).toBe("audio/mpeg");
  expect(englishResponse.headers()["cache-control"]).toBe("no-store");
  const audio = page.locator(".audience-listen audio");
  await expect
    .poll(() => audio.evaluate((element: HTMLAudioElement) => element.readyState), { timeout: 10_000 })
    .toBeGreaterThanOrEqual(2);
  await expect(page.getByRole("button", { name: "Stop listening" })).toHaveAttribute("aria-pressed", "true");

  // Published captions are spoken by the (fake) local voice engine.
  const injected = (await (
    await request.post(`/api/v2/sessions/${session.id}/segments`, {
      data: { text: "السلام عليكم ورحمة الله" },
    })
  ).json()) as { id: string };
  await expect
    .poll(async () => {
      const segment = (await (await request.get(`/api/v2/segments/${injected.id}`)).json()) as { stage: string };
      return segment.stage;
    }, { timeout: 15_000 })
    .toBe("review_required");
  for (let attempt = 0; attempt < 3; attempt += 1) {
    const current = (await (await request.get(`/api/v2/segments/${injected.id}`)).json()) as { revision: number };
    const translated = await request.patch(`/api/v2/segments/${injected.id}`, {
      data: {
        expected_revision: current.revision,
        translations: {
          en: "Peace and the mercy of Allah be upon you.",
          de: "Friede und Allahs Barmherzigkeit seien mit euch.",
        },
      },
    });
    if (translated.status() !== 409) break;
  }
  const reviewed = (await (await request.get(`/api/v2/segments/${injected.id}`)).json()) as { revision: number };
  expect(
    (await request.post(`/api/v2/segments/${injected.id}/publish`, {
      data: { expected_revision: reviewed.revision },
    })).ok(),
  ).toBeTruthy();
  await expect
    .poll(async () => {
      const calls = (await (await request.get("http://127.0.0.1:50064/calls")).json()) as Array<{
        text: string;
        language: string;
      }>;
      return calls.map((call) => `${call.language}:${call.text}`).sort();
    }, { timeout: 15_000 })
    .toEqual([
      "de:Friede und Allahs Barmherzigkeit seien mit euch.",
      "en:Peace and the mercy of Allah be upon you.",
    ]);
  // The phone is told when the voice says the caption, and shows that card.
  await expect.poll(() => spokenCues.some((cue) => cue.includes(injected.id)), { timeout: 10_000 }).toBe(true);
  await expect(page.locator(".is-live-cue")).toContainText("Peace and the mercy of Allah");

  // The stream follows the caption language picker.
  const german = page.waitForResponse((response) => response.url().includes("/audio/de.mp3"));
  await page.getByRole("button", { name: "German", exact: true }).click();
  expect((await german).headers()["content-type"]).toBe("audio/mpeg");
  await expect
    .poll(() => audio.evaluate((element: HTMLAudioElement) => element.currentSrc))
    .toContain("/audio/de.mp3");

  // Muting German mid-session removes Listen for German listeners.
  const muted = await request.patch(`/api/v2/sessions/${session.id}/publication`, {
    data: { spoken_locales: ["en"] },
  });
  expect(muted.ok()).toBeTruthy();
  await expect(page.locator(".audience-listen")).toHaveCount(0);
  await page.getByRole("button", { name: "English", exact: true }).click();
  await expect(page.getByRole("button", { name: "Listen in English" })).toBeVisible();
  await request.post(`/api/v2/sessions/${session.id}/end`);
});

test("listen is offered only when spoken translation is on", async ({ page, request }) => {
  await endActiveSessions(request);
  const created = await request.post("/api/v2/sessions", {
    data: {
      title: "Captions only",
      speaker: "Imam Test",
      mode: "local_only",
      source_locale: "ar-SA",
      target_locale: "en",
      target_locales: ["en"],
      input_profile: "microphone",
      review_policy: "review_all",
      phrase_hints: [],
    },
  });
  expect(created.ok()).toBeTruthy();
  const session = (await created.json()) as { id: string; audience_token: string };
  await page.goto(`/audience?session=${session.id}&token=${encodeURIComponent(session.audience_token)}`);
  await expect(page.getByText("Captions will begin shortly")).toBeVisible({ timeout: 15_000 });
  await expect(page.locator(".audience-listen")).toHaveCount(0);
  expect((await request.get(`/api/v2/sessions/${session.id}/audio/en.mp3?token=${encodeURIComponent(session.audience_token)}`)).status()).toBe(404);
  await request.post(`/api/v2/sessions/${session.id}/end`);
});
