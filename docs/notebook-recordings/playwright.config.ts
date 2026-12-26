import baseConfig from '@jupyterlab/galata/lib/playwright-config';
import { defineConfig } from '@playwright/test';

// 1280x720 keeps the text readable when the clip is shown at docs width.
const size = { width: 1280, height: 720 };

export default defineConfig({
  ...baseConfig,
  testDir: './tests',
  outputDir: './test-results',
  reporter: [['list']],
  // Recordings run real code (torch import, patchify) with deliberate pauses.
  timeout: 5 * 60 * 1000,
  retries: 0,
  workers: 1,
  use: {
    ...baseConfig.use,
    baseURL: 'http://localhost:8888',
    viewport: size,
    video: { mode: 'on', size },
    trace: 'off'
  },
  webServer: {
    // record.sh copies the notebook into the content dir before this starts.
    command: 'jupyter lab --config jupyter_server_config.py',
    url: 'http://localhost:8888/lab',
    timeout: 120 * 1000,
    reuseExistingServer: false
  }
});
