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
  webServer: {
    command:
      "npm run build && env PYTHONPATH=../backend LIVE_DB_PATH=../data/playwright-live.sqlite VENUE_LAN_URL=http://127.0.0.1:8781 DEEPL_API_KEY= ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8781",
    url: "http://127.0.0.1:8781/api/v2/health/live",
    timeout: 120_000,
    reuseExistingServer: false,
  },
  projects: [
    {
      name: "desktop-chrome",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 1000 } },
    },
  ],
});
