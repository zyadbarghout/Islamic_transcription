import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "./tests",
  timeout: 30_000,
  fullyParallel: false,
  reporter: [["list"], ["html", { open: "never" }]],
  use: {
    baseURL: "http://127.0.0.1:8781",
    channel: "chrome",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  webServer: [
    {
      // Stand-in for the local TTS sidecar (spoken translation).
      command: "../.venv/bin/python tests/fake_tts_server.py 50064",
      url: "http://127.0.0.1:50064/health",
      timeout: 30_000,
      reuseExistingServer: false,
    },
    {
      command:
        "npm run build && env PYTHONPATH=../backend LIVE_DB_PATH=../data/playwright-live.sqlite VENUE_LAN_URL=http://127.0.0.1:8781 DEEPL_API_KEY= MICROSOFT_TRANSLATOR_KEY= GOOGLE_TRANSLATE_API_KEY= SPEECHMATICS_API_KEY= TTS_URL=http://127.0.0.1:50064 TTS_MAX_LANGUAGES=2 ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8781",
      url: "http://127.0.0.1:8781/api/v2/health/live",
      timeout: 120_000,
      reuseExistingServer: false,
    },
  ],
  projects: [
    {
      name: "desktop-chrome",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 1000 } },
    },
  ],
});
