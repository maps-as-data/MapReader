import { expect, galata, test as base } from '@jupyterlab/galata';
import * as fs from 'fs';

const NOTEBOOK = 'load-and-patchify.ipynb';
// Output: docs/source/_static/recordings/<CLIP>.webm
const CLIP = 'load-and-patchify';

// Note the moment the browser context (and so the video) starts, so record.sh
// can trim JupyterLab's loading screen off the front of the clip.
let videoStart = 0;
const test = base.extend({
  context: async ({ context }, use) => {
    videoStart = Date.now();
    await use(context);
  }
});

// Pause after each cell (ms): long enough to read the output.
const PAUSE_AFTER: Record<number, number> = {
  0: 1500, // title
  1: 800,
  2: 2000,
  3: 2500,
  4: 800,
  5: 2500,
  6: 4000, // sample of patches
  7: 4500 // patches on the parent map
};

test.use({
  autoGoto: true,
  // Hide the "what's new" / news notification prompt and keep the UI quiet.
  mockSettings: {
    ...galata.DEFAULT_SETTINGS,
    '@jupyterlab/apputils-extension:notification': {
      checkForUpdates: false,
      fetchNews: 'false'
    }
  }
});

test('load and patchify maps', async ({ page }, testInfo) => {
  await page.sidebar.close('left');
  // Open by server path (the file browser starts in Galata's per-test dir).
  await page.evaluate(
    p => window.jupyterapp.commands.execute('docmanager:open', { path: p }),
    NOTEBOOK
  );
  await page.notebook.activate(NOTEBOOK);
  // Drop the Launcher tab so only the notebook shows.
  await page.evaluate(() => {
    for (const w of Array.from(window.jupyterapp.shell.widgets('main'))) {
      if (w.title.label === 'Launcher') w.close();
    }
  });

  // Wait for the kernel before running anything
  await expect(page.locator('#jp-main-statusbar')).toContainText('Idle', {
    timeout: 60_000
  });

  const offset = (Date.now() - videoStart) / 1000;
  fs.writeFileSync(
    testInfo.outputPath('clip.txt'),
    `${CLIP} ${offset}\n`
  );
  await page.waitForTimeout(1200);

  const count = await page.notebook.getCellCount();
  // Start with the first cell selected, in command mode.
  await page.notebook.selectCells(0);

  for (let i = 0; i < count; i++) {
    // Shift+Enter like a reader would; Ctrl+Enter on the last cell so no
    // empty cell is appended.
    await page.keyboard.press(i < count - 1 ? 'Shift+Enter' : 'Control+Enter');
    if ((await page.notebook.getCellType(i)) === 'code') {
      await page.notebook.waitForRun(i);
    }
    // Bring the output into view the way a reader would scroll to it.
    const cell = await page.notebook.getCellLocator(i);
    await cell?.evaluate(el =>
      el.scrollIntoView({ behavior: 'smooth', block: 'end' })
    );
    await page.waitForTimeout(PAUSE_AFTER[i] ?? 1500);
  }

  // Sanity check: the last cell produced an image.
  const last = await page.notebook.getCellOutputLocator(count - 1);
  await expect(last!.locator('img')).toBeVisible();
});
