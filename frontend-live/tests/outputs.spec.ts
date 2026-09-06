import { expect, test, type WebSocketRoute } from "@playwright/test";
import { outputCues, upsertOutput } from "../src/captionOutputState";
import type { CaptionOutput } from "../src/types";

function output(id: string, sequence: number, locale: "en" | "de", text: string, version = "v1", revision = 1): CaptionOutput {
  return { session_id: "fixture", segment_id: id, semantic_sequence: sequence, locale, revision, source_version: version,
    status: "provisional", arabic_text: "هذا نص عربي كامل لا يقسم بمعزل عن الترجمة.", text, text_runs: [], translation_runs: [],
    references: [], start_seconds: sequence * 5, end_seconds: sequence * 5 + 4, published_at: new Date().toISOString() };
}

test("output pairs preserve complete source and use one stable identity", () => {
  const first = output("first", 1, "en", "This is one complete thought. Its Arabic remains paired with it.");
  const initial = outputCues([first], "en");
  expect(initial).toHaveLength(1);
  expect(initial[0].arabicText).toBe(first.arabic_text);
  expect(initial[0].translations.en).toBe(first.text);
  const corrected = output("first", 1, "en", "A corrected thought.", "v2", 2);
  expect(outputCues(upsertOutput([first], corrected), "en")[0].id).toBe(initial[0].id);
  expect(upsertOutput([corrected], first)[0]).toEqual(corrected);
});

test("overlay corrections never replay an earlier caption or blank bilingual output", async ({ page }) => {
  let socket!: WebSocketRoute;
  await page.routeWebSocket(/\/events\?/, (route) => { socket = route; });
  await page.goto("/overlay?session=fixture&token=fixture&language=both&arabic=1");
  await expect.poll(() => Boolean(socket)).toBe(true);
  socket.send(JSON.stringify({ type: "stream.snapshot", seq: 1, payload: { reset_seq: 1, outputs: [output("first", 1, "en", "First caption"), output("first", 1, "de", "Erster Untertitel")] } }));
  await expect(page.locator(".obs-translation").first()).toHaveText("First caption");
  const send = (seq: number, item: CaptionOutput) => socket.send(JSON.stringify({ type: "caption.updated", seq, payload: { output: item } }));
  send(2, output("second", 2, "en", "Second caption"));
  await expect(page.locator(".obs-translation").first()).toHaveText("First caption");
  send(3, output("second", 2, "de", "Zweiter Untertitel"));
  await expect(page.locator(".obs-translation").first()).toHaveText("Second caption");
  send(4, output("first", 1, "en", "Earlier correction", "v2", 2));
  await expect(page.locator(".obs-translation").first()).toHaveText("Second caption");
  send(5, output("second", 2, "en", "Corrected second caption", "v2", 2));
  await expect(page.locator(".obs-translation").first()).toHaveText("Second caption");
  send(6, output("second", 2, "de", "Korrigierter zweiter Untertitel", "v2", 2));
  await expect(page.locator(".obs-translation").first()).toHaveText("Corrected second caption");
  await expect(page.locator(".obs-arabic")).toBeVisible();
  expect(await page.locator("body").evaluate((node) => getComputedStyle(node).backgroundColor)).toBe("rgba(0, 0, 0, 0)");
  await page.screenshot({ path: "test-results/overlay-caption.png" });
});

test("audience receives early English without German and retains the whole Arabic pair on mobile", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.addInitScript(() => {
    localStorage.setItem("iltp-caption-language", "en");
    localStorage.setItem("iltp-ui-language", "en");
  });
  let socket!: WebSocketRoute;
  await page.routeWebSocket(/\/events\?/, (route) => { socket = route; });
  await page.goto("/audience?session=fixture&token=fixture");
  await expect.poll(() => Boolean(socket)).toBe(true);
  const first = output("first", 1, "en", "A complete thought reaches the audience without waiting for German.");
  socket.send(JSON.stringify({ type: "stream.snapshot", seq: 1, payload: { reset_seq: 1,
    session: { id: "fixture", title: "Live rehearsal", target_locales: ["en", "de"], caption_delivery: "early", status: "live" },
    segments: [], outputs: [first] } }));
  await expect(page.locator(".audience-translation")).toHaveText(first.text);
  await expect(page.locator(".audience-arabic")).toHaveText(first.arabic_text);
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1);
  await page.screenshot({ path: "test-results/audience-output-mobile.png" });
});

for (const [language, width, buttonName] of [["en", 1440, "Outputs"], ["de", 390, "Ausgabe"], ["ar", 390, "المخرجات"]] as const) {
  test(`output drawer and live header fit ${language} at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 950 });
    await page.addInitScript((locale) => localStorage.setItem("bayan-ui-language", locale), language);
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    const session = { id: "fixture", title: "Friday Khutbah", speaker: "Imam", mode: "local_only", asr_engine: "adaptive", source_locale: "ar-SA", target_locale: "en", target_locales: ["en", "de"],
      review_policy: "fast_safe_auto", auto_publish_delay_seconds: 0, caption_delivery: "early", input_profile: "line", audio_sample_cursor: 16000,
      output_paused: false, phrase_hints: [], status: "live", audience_token: "fixture", created_at: new Date().toISOString() };
    await page.route("**/api/v2/**", (route) => {
      const path = new URL(route.request().url()).pathname;
      if (path.endsWith("/health/ready") || path.includes("/preflight")) return route.fulfill({ status: 503, json: { detail: "Fixture engines idle" } });
      const body = path.endsWith("/auth/status") ? { authentication_enabled: false }
        : path === "/api/v2/sessions" ? [session]
        : path.endsWith("/sessions/fixture") ? session
        : path.endsWith("/output-token") ? { token: "readonly-fixture" }
        : path.endsWith("/segments") || path.endsWith("/sync") ? [] : {};
      return route.fulfill({ json: body });
    });
    await page.routeWebSocket(/\/events\?/, (socket) => socket.send(JSON.stringify({ type: "stream.snapshot", seq: 1, payload: { reset_seq: 1, session, segments: [], outputs: [] } })));
    await page.goto("/");
    await page.getByRole("button", { name: buttonName, exact: true }).click();
    await expect(page.locator(".outputs-panel .output-url")).toHaveValue(/readonly-fixture/);
    await page.locator(".studio-drawer").evaluate(async (element) => {
      await Promise.all(element.getAnimations({ subtree: true }).map((animation) => animation.finished.catch(() => {})));
    });
    const overflow = await page.evaluate(() => ({
      page: document.documentElement.scrollWidth > innerWidth + 1,
      controls: Array.from(document.querySelectorAll(".header-live-controls button, .outputs-panel button, .outputs-panel select"))
        .filter((element) => element.scrollWidth > element.clientWidth + 2).map((element) => element.textContent),
    }));
    const outside = await page.evaluate(() => Array.from(document.querySelectorAll("body *")).filter((element) => {
      const rect = element.getBoundingClientRect();
      return rect.width > 0 && (rect.right > innerWidth + 1 || rect.left < -1);
    }).slice(0, 16).map((element) => `${element.tagName}.${element.className}: ${Math.round(element.getBoundingClientRect().width)}`));
    expect(overflow, outside.join("\n")).toEqual({ page: false, controls: [] });
    expect(errors).toEqual([]);
    await page.screenshot({ path: `test-results/outputs-${language}-${width}.png` });
  });
}
