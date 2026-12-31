import assert from 'node:assert/strict';
import { spawn, type ChildProcess } from 'node:child_process';
import { existsSync } from 'node:fs';
import { writeFile } from 'node:fs/promises';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium, type Browser } from 'playwright';

type BrowserSuiteName = 'ui' | 'llm' | 'wasm';

interface UiViewportReport {
  viewport: string;
  horizontalOverflow: boolean;
  composerWithinViewport: boolean;
  navigation: 'mobile-drawer' | 'desktop-sidebar';
  learningDialog: 'passed';
  themeToggle: 'passed';
}

interface LlmBrowserReport {
  modelId: string;
  revision: string;
  device: string;
  dtype: string;
  cached: boolean;
  generatedText: string;
  generatedCharacters: number;
  generationMs: number;
  progressEvents: number;
  workerEvents: Array<{ type: string; progress?: number; device?: string; dtype?: string }>;
  userAgent: string;
  storage: StorageEstimate | null;
  completedAt: string;
}

interface WasmDemfResult {
  version: string;
  normalized: string;
  folded: string;
  ranked: number[];
}

interface UsearchBrowserReport {
  version: string;
  inserted: number;
  nearestKey: number;
  restoredNearestKey: number;
  checkpointBytes: number;
  restoredCount: number;
  removalVerified: boolean;
  memoryUsageBytes: number;
}

interface UsearchHnswE2eReport {
  usearchIndexed: number;
  processed: number;
  usearchError: string | null;
  metadata: unknown;
  retrievalBackend: string | null;
  ids: string[];
}

function resolveChromiumExecutablePath(): string | undefined {
  const defaultExecutable = chromium.executablePath();
  const fallbackExecutable = '/ms-playwright/chrome-headless-shell-linux64/chrome-headless-shell';
  return (
    process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH ||
    (existsSync(defaultExecutable)
      ? defaultExecutable
      : existsSync(fallbackExecutable)
        ? fallbackExecutable
        : undefined)
  );
}

async function waitForHttpReady(
  server: ChildProcess,
  url: string,
  exitMessage: string,
  timeoutMessage: string,
): Promise<void> {
  let ready = false;
  for (let attempt = 0; attempt < 120; attempt += 1) {
    if (server.exitCode !== null) throw new Error(exitMessage);
    try {
      const response = await fetch(url);
      if (response.ok) {
        ready = true;
        break;
      }
    } catch {
      // Server is still starting; retry on the next tick.
    }
    await delay(500);
  }
  assert.equal(ready, true, timeoutMessage);
}

async function stopChildServer(server: ChildProcess | undefined): Promise<void> {
  if (!server || server.exitCode !== null || server.signalCode !== null) return;
  const stopped = new Promise<void>((resolve) => {
    server.once('exit', () => resolve());
  });
  server.kill('SIGTERM');
  const exitedInTime = await Promise.race([
    stopped.then(() => true),
    delay(5000).then(() => false),
  ]);
  if (!exitedInTime) {
    server.kill('SIGKILL');
    await stopped;
  }
}

function spawnViteDev(port: number): ChildProcess {
  return spawn(
    process.execPath,
    [
      'node_modules/vite/bin/vite.js',
      '--host',
      '127.0.0.1',
      '--port',
      String(port),
      '--strictPort',
      '--bypass-lock',
    ],
    {
      stdio: 'inherit',
      env: {
        ...process.env,
        DISABLE_HMR: 'true',
        GITHUB_ACTIONS: 'false',
        GITHUB_REPOSITORY: '',
      },
    },
  );
}

async function readStreamToBuffer(
  stream: NodeJS.ReadableStream | null,
): Promise<Buffer> {
  if (!stream) throw new Error('Download stream is unavailable.');
  const chunks: Buffer[] = [];
  for await (const chunk of stream) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }
  return Buffer.concat(chunks);
}

async function runUiSuite(): Promise<void> {
  const port = Number.parseInt(process.env.DEMI_UI_TEST_PORT || '4176', 10);
  const url = `http://127.0.0.1:${port}`;
  const server = spawnViteDev(port);
  let browser: Browser | undefined;

  try {
    await waitForHttpReady(
      server,
      url,
      'Máy chủ Vite đã dừng trước khi sẵn sàng.',
      'Hết thời gian chờ máy chủ Vite.',
    );

    const executablePath = resolveChromiumExecutablePath();
    browser = await chromium.launch({
      headless: true,
      ...(executablePath ? { executablePath } : {}),
    });
    const failures: string[] = [];
    const reports: UiViewportReport[] = [];

    const waitForChatReady = async (
      page: Awaited<ReturnType<Browser['newPage']>>,
      label: string,
    ): Promise<void> => {
      const button = page.getByRole('button', { name: 'Dạy /learn' });
      await button.waitFor({ state: 'visible' });
      try {
        await page.waitForFunction(
          () => {
            const current = Array.from(document.querySelectorAll('button')).find((item) =>
              item.textContent?.includes('Dạy /learn'),
            );
            return Boolean(current && !current.disabled);
          },
          null,
          { timeout: 150000 },
        );
      } catch (error) {
        const diagnostics = await page.evaluate(() => ({
          learnButton:
            Array.from(document.querySelectorAll('button')).find((item) =>
              item.textContent?.includes('Dạy /learn'),
            )?.outerHTML ?? null,
          statusText: document.body.innerText.slice(0, 1800),
        }));
        throw new Error(
          `${label} bootstrap did not enable /learn within 150s: ${JSON.stringify({
            ...diagnostics,
            pageErrors: failures,
          })}; ${error instanceof Error ? error.message : String(error)}`,
        );
      }
    };

    for (const width of [320, 375, 768, 1024, 1440, 1920]) {
      const page = await browser.newPage({
        viewport: { width, height: 900 },
        deviceScaleFactor: 1,
        isMobile: width < 768,
        hasTouch: width < 768,
      });
      page.on('pageerror', (error) => failures.push(`[${width}px] ${error.message}`));
      await page.goto(url, { waitUntil: 'domcontentloaded' });
      await page.getByLabel('Nhập câu hỏi cho trợ lý AI Demi').waitFor({ state: 'visible' });
      await page.getByRole('heading', { name: 'Trợ lý AI đa lĩnh vực - Demi' }).waitFor();

      const dimensions = (await page.evaluate(`
        ({
          viewport: window.innerWidth,
          document: document.documentElement.scrollWidth,
          body: document.body.scrollWidth,
          main: document.querySelector('main')?.scrollWidth ?? 0,
          mainClient: document.querySelector('main')?.clientWidth ?? 0,
          composer: document.querySelector('#chat-message-input')?.getBoundingClientRect().toJSON(),
        })
      `)) as {
        viewport: number;
        document: number;
        body: number;
        main: number;
        mainClient: number;
        composer: { left: number; right: number };
      };

      assert.ok(
        dimensions.document <= dimensions.viewport,
        `Tràn ngang tài liệu ở ${width}px: ${JSON.stringify(dimensions)}`,
      );
      assert.ok(
        dimensions.body <= dimensions.viewport,
        `Tràn ngang body ở ${width}px: ${JSON.stringify(dimensions)}`,
      );
      assert.ok(
        dimensions.main <= dimensions.mainClient + 1,
        `Tràn ngang vùng chat ở ${width}px: ${JSON.stringify(dimensions)}`,
      );
      assert.ok(
        dimensions.composer.left >= 0 && dimensions.composer.right <= width + 1,
        `Ô nhập vượt khỏi màn hình ở ${width}px: ${JSON.stringify(dimensions.composer)}`,
      );

      if (width < 1024) {
        await page.getByRole('button', { name: 'Mở danh sách chủ đề gợi ý' }).click();
        const mobileDialog = page.getByRole('dialog', { name: 'Menu gợi ý câu hỏi' });
        await mobileDialog.waitFor({ state: 'visible' });
        const closeSidebarButton = mobileDialog.getByRole('button', { name: 'Đóng thanh bên' });
        const lastFocusableButton = mobileDialog.getByRole('button', { name: 'Mở quản lý tri thức' });
        await closeSidebarButton.waitFor({ state: 'visible' });
        await lastFocusableButton.waitFor({ state: 'visible' });
        await page.waitForFunction(
          () => {
            const dialog = document.querySelector('[role="dialog"][aria-label="Menu gợi ý câu hỏi"]');
            const closeButton = dialog?.querySelector('button[aria-label="Đóng thanh bên"]');
            return Boolean(closeButton && document.activeElement === closeButton);
          },
          null,
          { timeout: 5000 },
        );

        await lastFocusableButton.focus();
        assert.equal(
          await lastFocusableButton.evaluate((element) => element === document.activeElement),
          true,
          'Phần tử focus cuối cùng của menu phải nhận được focus.',
        );
        await page.keyboard.press('Tab');
        assert.equal(
          await closeSidebarButton.evaluate((element) => element === document.activeElement),
          true,
          'Focus phải quay về nút Đóng thanh bên khi Tab tại phần tử cuối.',
        );
        await page.keyboard.press('Shift+Tab');
        assert.equal(
          await lastFocusableButton.evaluate((element) => element === document.activeElement),
          true,
          'Focus phải quay về phần tử cuối khi Shift+Tab tại nút Đóng thanh bên.',
        );
        await page.keyboard.press('Escape');
        await mobileDialog.waitFor({ state: 'detached' });
        assert.equal(
          await page.evaluate(() => document.activeElement?.getAttribute('aria-label')),
          'Mở danh sách chủ đề gợi ý',
          'Khi đóng menu, focus phải quay lại nút mở menu.',
        );

        await page.getByRole('button', { name: 'Mở danh sách chủ đề gợi ý' }).click();
        await mobileDialog.getByRole('button', { name: 'Đóng thanh bên' }).click();
        await mobileDialog.waitFor({ state: 'detached' });
      } else {
        await page.getByRole('complementary', { name: 'Thanh điều hướng trợ lý AI' }).waitFor({ state: 'visible' });
      }

      await page.getByRole('button', { name: 'Quản lý kiến thức đã học' }).click();
      await page.getByRole('dialog', { name: 'Quản lý kiến thức học được' }).waitFor({ state: 'visible' });
      await page.getByRole('button', { name: 'Đóng', exact: true }).click();
      await page.getByRole('dialog', { name: 'Quản lý kiến thức học được' }).waitFor({ state: 'detached' });

      await page.getByRole('button', { name: 'Chuyển sang chế độ sáng' }).click();
      assert.equal(await page.locator('#root > div[data-theme]').getAttribute('data-theme'), 'light');
      await page.getByRole('button', { name: 'Chuyển sang chế độ tối' }).click();
      assert.equal(await page.locator('#root > div[data-theme]').getAttribute('data-theme'), 'dark');

      reports.push({
        viewport: `${width}x900`,
        horizontalOverflow: false,
        composerWithinViewport: true,
        navigation: width < 1024 ? 'mobile-drawer' : 'desktop-sidebar',
        learningDialog: 'passed',
        themeToggle: 'passed',
      });
      await page.close();
    }

    const deviceA = await browser.newContext();
    const pageA = await deviceA.newPage();
    pageA.on('pageerror', (error) => failures.push(`[deviceA] ${error.message}`));
    pageA.on('dialog', async (dialog) => {
      await dialog.accept();
    });
    await pageA.goto(url, { waitUntil: 'domcontentloaded' });
    const composerA = pageA.getByLabel('Nhập câu hỏi cho trợ lý AI Demi');
    await composerA.waitFor({ state: 'visible' });
    await waitForChatReady(pageA, 'deviceA');
    await composerA.fill(
      '/learn Bảng chữ cái tiếng Anh có mấy chữ? | Bảng chữ cái tiếng Anh gồm 26 chữ cái từ A đến Z và phiên âm.',
    );
    await pageA.getByRole('button', { name: 'Gửi tin nhắn' }).click();
    await pageA.getByText(/Đã học câu hỏi mới thành công!/).waitFor({ state: 'visible' });

    await pageA.getByRole('button', { name: 'Quản lý kiến thức đã học' }).click();
    await pageA.getByRole('dialog', { name: 'Quản lý kiến thức học được' }).waitFor({ state: 'visible' });
    await pageA.getByRole('button', { name: 'Export JSON' }).click();
    await pageA.getByRole('region', { name: 'Giải quyết xung đột Export' }).waitFor({ state: 'visible' });

    await pageA.locator('[data-conflict-index="0"]').selectOption('keep_separate');
    await pageA.locator('[data-conflict-delete-old="0"]').check();
    const [download] = await Promise.all([
      pageA.waitForEvent('download'),
      pageA.getByRole('button', { name: 'Áp dụng và tải JSON' }).click(),
    ]);
    const exportedJsonText = (await readStreamToBuffer(await download.createReadStream())).toString('utf8');
    const exportedData = JSON.parse(exportedJsonText) as {
      demiResolution?: {
        algorithm?: string;
        resolutions?: Array<{ action?: string; deleteOld?: boolean }>;
      };
    };
    assert.equal(exportedData.demiResolution?.algorithm, 'SHA-256');
    assert.equal(exportedData.demiResolution?.resolutions?.[0]?.action, 'keep_separate');
    assert.equal(exportedData.demiResolution?.resolutions?.[0]?.deleteOld, true);

    const deviceB = await browser.newContext();
    const pageB = await deviceB.newPage();
    pageB.on('pageerror', (error) => failures.push(`[deviceB] ${error.message}`));
    pageB.on('dialog', async (dialog) => {
      await dialog.accept();
    });
    await pageB.goto(url, { waitUntil: 'domcontentloaded' });
    await pageB.getByLabel('Nhập câu hỏi cho trợ lý AI Demi').waitFor({ state: 'visible' });
    await waitForChatReady(pageB, 'deviceB');

    await pageB.locator('#demi-knowledge-import-input').setInputFiles({
      name: 'demi-knowledge.json',
      mimeType: 'application/json',
      buffer: Buffer.from(exportedJsonText, 'utf8'),
    });
    await pageB.getByText(/Đã nhập \d+ mục, đã xác minh và khôi phục quyết định xử lý xung đột/).waitFor({ state: 'visible' });

    await pageB.locator('#demi-knowledge-import-input').setInputFiles({
      name: 'demi-knowledge.json',
      mimeType: 'application/json',
      buffer: Buffer.from(exportedJsonText, 'utf8'),
    });
    await pageB.getByText(/Đã nhập \d+ mục, đã xác minh và khôi phục quyết định xử lý xung đột/).nth(1).waitFor({ state: 'visible' });

    await deviceA.close();
    await deviceB.close();

    const deviceScale = await browser.newContext();
    const pageScale = await deviceScale.newPage();
    pageScale.on('pageerror', (error) => failures.push(`[deviceScale] ${error.message}`));
    const syllables = [
      'ba', 'ca', 'da', 'fa', 'ga', 'ha', 'ka', 'la', 'ma', 'na', 'pa', 'ra', 'sa', 'ta', 'va', 'xa',
      'be', 'ce', 'de', 'fe', 'ge', 'he', 'ke', 'le', 'me', 'ne', 'pe', 're', 'se', 'te', 've', 'xe',
    ];
    const hashWord = (n: number): string =>
      `${syllables[n & 31]}${syllables[(n >> 5) & 31]}${syllables[(n >> 10) & 31]}`;
    const entries = Array.from({ length: 450 }, (_, index) => {
      const w1 = hashWord(index * 37 + 3);
      const w2 = hashWord(index * 73 + 11);
      const w3 = hashWord(index * 131 + 29);
      const w4 = hashWord(index * 257 + 61);
      return {
        id: `e2e-scale-${index}`,
        question: `${w1} ${w2} ${w3} ${w4}`,
        keywords: [`${w2} ${w4}`],
        answer: `Nội dung trả lời chi tiết cho câu hỏi thứ ${index}.`,
        status: 'approved',
      };
    });
    await pageScale.goto(url, { waitUntil: 'domcontentloaded' });
    await pageScale.getByLabel('Nhập câu hỏi cho trợ lý AI Demi').waitFor({ state: 'visible' });
    await waitForChatReady(pageScale, 'deviceScale');
    await pageScale.evaluate(`
      (async (seedEntries) => {
        const { putKnowledgeRecords } = await import('/src/infrastructure/knowledgeStore.ts');
        await putKnowledgeRecords(seedEntries, { source: 'learned', batchSize: 100 });
      })(${JSON.stringify(entries)})
    `);
    await pageScale.getByRole('button', { name: 'Quản lý kiến thức đã học' }).click();
    await pageScale.getByRole('dialog', { name: 'Quản lý kiến thức học được' }).waitFor({ state: 'visible' });

    const scaleExportStart = Date.now();
    await pageScale.getByRole('button', { name: 'Export JSON' }).click();
    await pageScale.getByRole('region', { name: 'Xác nhận tải JSON Export' }).waitFor({ state: 'visible', timeout: 10000 });
    const scaleExportMs = Date.now() - scaleExportStart;
    assert.ok(scaleExportMs < 5000, `450-entry browser export took ${scaleExportMs}ms`);

    const [scaleDownload] = await Promise.all([
      pageScale.waitForEvent('download'),
      pageScale.getByRole('button', { name: 'Tải demi-knowledge.json' }).click(),
    ]);
    const scaleJson = JSON.parse(
      (await readStreamToBuffer(await scaleDownload.createReadStream())).toString('utf8'),
    ) as { qaData: unknown[] };
    assert.ok(scaleJson.qaData.length >= 450, `Expected >= 450 records, got ${scaleJson.qaData.length}`);
    await deviceScale.close();

    assert.deepEqual(failures, [], `Lỗi JavaScript trên trình duyệt: ${failures.join(' | ')}`);
    process.stdout.write(
      `${JSON.stringify(
        {
          suite: 'Demi responsive + cross-device + 450-entry Export E2E test',
          browser: 'Chromium',
          reports,
          crossDeviceImportExport: 'passed',
          scale450ExportMs: scaleExportMs,
        },
        null,
        2,
      )}\n`,
    );
  } catch (error) {
    console.error(error);
    process.exitCode = 1;
  } finally {
    await browser?.close();
    await stopChildServer(server);
  }
}

async function runLlmSuite(): Promise<void> {
  const port = Number.parseInt(process.env.DEMI_LLM_TEST_PORT || '4178', 10);
  const timeoutMs = Number.parseInt(process.env.DEMI_LLM_TEST_TIMEOUT_MS || '1800000', 10);
  const url = `http://127.0.0.1:${port}`;
  let server: ChildProcess | undefined;
  let browser: Browser | undefined;

  try {
    server = spawnViteDev(port);
    await waitForHttpReady(
      server,
      url,
      'Vite exited before LLM inference test.',
      'Timed out waiting for Vite.',
    );
    browser = await chromium.launch({ headless: true });
    const context = await browser.newContext({ serviceWorkers: 'allow' });
    const page = await context.newPage();
    const pageErrors: string[] = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    await page.goto(url, { waitUntil: 'domcontentloaded' });

    const report = (await page.evaluate(`
      (async ({ timeoutMs }) => {
        const modelModule = await import('/src/engines/engines.ts');
        const model = modelModule.DEFAULT_LLM_MODEL;
        const worker = new Worker('/src/infrastructure/workers/llm.worker.ts', { type: 'module' });
        const events = [];
        let progressEvents = 0;
        const request = (requestId, type, payload, terminalTypes) => new Promise((resolve, reject) => {
          const cleanup = () => {
            clearTimeout(timer);
            worker.removeEventListener('message', onMessage);
            worker.removeEventListener('error', onWorkerError);
            worker.removeEventListener('messageerror', onWorkerMessageError);
          };
          const timer = setTimeout(() => {
            cleanup();
            reject(new Error('LLM worker request ' + type + ' timed out after ' + timeoutMs + 'ms.'));
          }, timeoutMs);
          const onMessage = (event) => {
            if (event.data?.requestId !== requestId) return;
            const data = event.data;
            if (data.type === 'progress') progressEvents += 1;
            else events.push({ requestId, ...data, timestamp: new Date().toISOString() });
            if (data.type === 'error') {
              cleanup();
              reject(new Error(data.error || 'LLM worker returned an error.'));
              return;
            }
            if (terminalTypes.includes(data.type)) {
              cleanup();
              resolve(data);
            }
          };
          const onWorkerError = (event) => {
            cleanup();
            reject(new Error(event.message || 'LLM worker crashed during ' + type + '.'));
          };
          const onWorkerMessageError = () => {
            cleanup();
            reject(new Error('LLM worker returned an unreadable message during ' + type + '.'));
          };
          worker.addEventListener('message', onMessage);
          worker.addEventListener('error', onWorkerError, { once: true });
          worker.addEventListener('messageerror', onWorkerMessageError, { once: true });
          worker.postMessage({ requestId, type, ...payload });
        });

        try {
          const loaded = await request('model-load-smoke', 'load', { model }, ['loaded']);
          const generationStartedAt = performance.now();
          const generated = await request('model-generate-smoke', 'generate', {
            prompt: 'Trả lời bằng tiếng Việt trong một câu: IndexedDB dùng để làm gì?',
            history: [],
            context: [],
            maxNewTokens: 32,
            temperature: 0.1,
          }, ['complete', 'cancelled']);
          const generationMs = Number((performance.now() - generationStartedAt).toFixed(2));
          if (generated.type !== 'complete' || typeof generated.text !== 'string' || !generated.text.trim()) {
            throw new Error('Gemma 3 270M inference completed without non-empty generated text.');
          }
          return {
            modelId: loaded.modelId,
            revision: loaded.revision,
            device: loaded.device,
            dtype: loaded.dtype,
            cached: loaded.cached,
            generatedText: generated.text,
            generatedCharacters: generated.text.length,
            generationMs,
            progressEvents,
            workerEvents: events.map(({ type, progress, device, dtype }) => ({ type, progress, device, dtype })),
            userAgent: navigator.userAgent,
            storage: (await navigator.storage?.estimate?.()) ?? null,
            completedAt: new Date().toISOString(),
          };
        } finally {
          worker.terminate();
        }
      })(${JSON.stringify({ timeoutMs })})
    `)) as LlmBrowserReport;

    assert.equal(report.modelId, 'onnx-community/gemma-3-270m-it-ONNX');
    assert.equal(report.revision, 'main');
    assert.ok(report.generatedCharacters > 0);
    if (pageErrors.length) throw new Error(`Browser page errors: ${pageErrors.join(' | ')}`);
    const artifact = { benchmark: 'real-chromium-gemma3-inference', ...report };
    await writeFile('gemma3-browser-inference.json', JSON.stringify(artifact, null, 2));
    process.stdout.write(`${JSON.stringify(artifact, null, 2)}\n`);
  } catch (error) {
    console.error(error);
    process.exitCode = 1;
  } finally {
    await browser?.close();
    await stopChildServer(server);
  }
}

async function runWasmSuite(): Promise<void> {
  const port = Number.parseInt(process.env.DEMI_WASM_TEST_PORT || '4182', 10);
  const origin = `http://127.0.0.1:${port}`;
  const repositoryName = process.env.GITHUB_REPOSITORY?.split('/')[1];
  const basePath =
    process.env.GITHUB_ACTIONS === 'true' && repositoryName
      ? `/${repositoryName}/`
      : '/';
  const server = spawn(
    process.execPath,
    ['node_modules/vite/bin/vite.js', 'preview', '--host', '127.0.0.1', '--port', String(port), '--strictPort'],
    { stdio: 'inherit', env: process.env },
  );
  let browser: Browser | undefined;

  try {
    await waitForHttpReady(
      server,
      `${origin}${basePath}`,
      'Vite preview stopped before becoming ready.',
      'Timed out waiting for Vite preview.',
    );
    const executablePath = resolveChromiumExecutablePath();
    browser = await chromium.launch({
      headless: true,
      ...(executablePath ? { executablePath } : {}),
    });

    const page = await browser.newPage();
    const pageErrors: string[] = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    await page.goto(`${origin}${basePath}`, { waitUntil: 'domcontentloaded' });
    await page.getByLabel('Nhập câu hỏi cho trợ lý AI Demi').waitFor({ state: 'visible' });
    await page.waitForFunction(
      () => document.documentElement.dataset.demiWasm === 'ready',
      null,
      { timeout: 15000 },
    );

    const result = (await page.evaluate(`
      (async (path) => {
        const moduleUrl = new URL(path + 'wasm/demi_wasm.js', location.origin).href;
        const wasmUrl = new URL(path + 'wasm/demi_wasm_bg.wasm', location.origin).href;
        const wasm = await import(moduleUrl);
        await wasm.default(wasmUrl);
        const records = [
          { id: 'duplicate', question: 'Xin chào', answer: 'Bản gốc', status: 'approved', source: 'bundled', normalizedQuestion: 'xin chao', normalizedAliases: [], tokens: ['xin', 'chao'] },
          { id: 'duplicate', question: 'Xin chào', answer: 'Bản đã học', status: 'approved', source: 'learned', normalizedQuestion: 'xin chao', normalizedAliases: [], tokens: ['xin', 'chao', 'demi'] },
          { id: 'rejected', question: 'Xin chào', answer: 'Không được chọn', status: 'rejected', source: 'learned', normalizedQuestion: 'xin chao', normalizedAliases: [], tokens: ['xin', 'chao', 'demi'] },
        ];
        return {
          version: wasm.wasm_api_version(),
          normalized: wasm.normalize_text('  Xin, chào! 🚀  '),
          folded: wasm.normalize_search_text('Xin chào, thế giới!'),
          ranked: JSON.parse(wasm.rank_lexical_candidates(JSON.stringify(records), JSON.stringify(['xin', 'chao']), 'xin chao', null, 10)),
        };
      })(${JSON.stringify(basePath)})
    `)) as WasmDemfResult;

    const usearchReport = (await page.evaluate(`
      (async (path) => {
        const moduleUrl = new URL(path + 'wasm/usearch.js', location.origin).href;
        const generated = await import(moduleUrl);
        const module = await generated.default({
          locateFile: (file) => /^(?:https?:|blob:|data:)/.test(file) ? file : new URL(path + 'wasm/' + file, location.origin).href,
        });
        if (typeof module.loadDynamicLibrary !== 'function') {
          throw new Error('USearch host WASM was not built with dynamic-library support.');
        }
        const sideModuleResponse = await fetch(new URL(path + 'wasm/libusearch_c.so', location.origin).href);
        if (!sideModuleResponse.ok) throw new Error('USearch side module HTTP ' + sideModuleResponse.status);
        const sideModuleBytes = new Uint8Array(await sideModuleResponse.arrayBuffer());
        if (sideModuleBytes[0] !== 0 || sideModuleBytes[1] !== 0x61 || sideModuleBytes[2] !== 0x73 || sideModuleBytes[3] !== 0x6d) {
          throw new Error('USearch side module asset did not return WebAssembly bytes.');
        }
        await module.loadDynamicLibrary('libusearch_c.so', { loadAsync: true, global: true, nodelete: true });
        const readError = () => String(module.cwrap('demi_usearch_last_error', 'string', [])() || 'USearch WASM failed.');
        const version = module.cwrap('demi_usearch_version', 'string', [])();
        if (version !== '2.26.2') throw new Error('Expected USearch 2.26.2, received ' + (version || 'no version') + '.');
        const handle = module.cwrap('demi_usearch_create', 'number', ['number'])(3);
        if (!handle) throw new Error(readError());
        if (module.cwrap('demi_usearch_reserve', 'number', ['number', 'number'])(handle, 2) !== 0) throw new Error(readError());
        const add = module.cwrap('demi_usearch_add', 'number', ['number', 'number', 'number']);
        const addVector = (key, values) => {
          const pointer = module._malloc(values.byteLength);
          if (!pointer) throw new Error('USearch test could not allocate vector memory.');
          try {
            module.HEAPF32.set(values, pointer >>> 2);
            if (add(handle, key, pointer) !== 0) throw new Error(readError());
          } finally {
            module._free(pointer);
          }
        };
        addVector(101, new Float32Array([1, 0, 0]));
        addVector(202, new Float32Array([0, 1, 0]));
        const search = module.cwrap('demi_usearch_search', 'number', ['number', 'number', 'number', 'number', 'number']);
        const runSearch = (indexHandle, query, wanted) => {
          const qp = module._malloc(query.byteLength);
          const kp = module._malloc(wanted * Uint32Array.BYTES_PER_ELEMENT);
          const dp = module._malloc(wanted * Float32Array.BYTES_PER_ELEMENT);
          if (!qp || !kp || !dp) throw new Error('USearch test could not allocate search buffers.');
          try {
            module.HEAPF32.set(query, qp >>> 2);
            const found = search(indexHandle, qp, wanted, kp, dp);
            if (found < 0) throw new Error(readError());
            return Array.from(module.HEAPU32.slice(kp >>> 2, (kp >>> 2) + found));
          } finally {
            module._free(qp);
            module._free(kp);
            module._free(dp);
          }
        };
        const nearest = runSearch(handle, new Float32Array([0.99, 0.01, 0]), 2);
        if (nearest[0] !== 101) throw new Error('USearch nearest key mismatch: ' + nearest[0]);
        const length = module.cwrap('demi_usearch_serialized_length', 'number', ['number'])(handle);
        if (!length) throw new Error(readError());
        const outPtr = module._malloc(length);
        if (!outPtr) throw new Error('USearch test could not allocate checkpoint buffer.');
        let checkpoint;
        try {
          if (module.cwrap('demi_usearch_save_buffer', 'number', ['number', 'number', 'number'])(handle, outPtr, length) !== 0) throw new Error(readError());
          checkpoint = module.HEAPU8.slice(outPtr, outPtr + length);
        } finally {
          module._free(outPtr);
        }
        const inPtr = module._malloc(checkpoint.byteLength);
        if (!inPtr) throw new Error('USearch test could not allocate restore buffer.');
        let restored;
        try {
          module.HEAPU8.set(checkpoint, inPtr);
          restored = module.cwrap('demi_usearch_restore', 'number', ['number', 'number', 'number'])(3, inPtr, checkpoint.byteLength);
          if (!restored) throw new Error(readError());
        } finally {
          module._free(inPtr);
        }
        const size = module.cwrap('demi_usearch_size', 'number', ['number']);
        if (size(restored) !== 2) throw new Error('USearch checkpoint did not restore two vectors.');
        const restoredNearest = runSearch(restored, new Float32Array([0.99, 0.01, 0]), 1);
        if (module.cwrap('demi_usearch_remove', 'number', ['number', 'number'])(restored, 202) !== 1 || size(restored) !== 1) throw new Error(readError());
        const memoryUsage = module.cwrap('demi_usearch_memory_usage', 'number', ['number']);
        const report = {
          version,
          inserted: size(handle),
          nearestKey: nearest[0],
          restoredNearestKey: restoredNearest[0],
          checkpointBytes: checkpoint.byteLength,
          restoredCount: 2,
          removalVerified: size(restored) === 1,
          memoryUsageBytes: memoryUsage(restored),
        };
        const free = module.cwrap('demi_usearch_free', null, ['number']);
        free(restored);
        free(handle);
        return report;
      })(${JSON.stringify(basePath)})
    `)) as UsearchBrowserReport;

    assert.match(result.version, /^demi-wasm\//);
    assert.equal(result.normalized, 'xin chào');
    assert.equal(result.folded, 'xin chao the gioi');
    assert.deepEqual(
      result.ranked,
      [1],
      'WASM ranking must keep the higher-priority learned record and exclude rejected records.',
    );
    assert.deepEqual(pageErrors, [], `Browser page errors: ${pageErrors.join('; ')}`);
    assert.equal(usearchReport.nearestKey, 101);
    assert.equal(usearchReport.restoredNearestKey, 101);
    assert.equal(usearchReport.removalVerified, true);

    const e2ePort = Number.parseInt(process.env.DEMI_WASM_E2E_PORT || '4183', 10);
    const e2eServer = spawnViteDev(e2ePort);
    try {
      await waitForHttpReady(
        e2eServer,
        `http://127.0.0.1:${e2ePort}/benchmark.html`,
        'Vite dev server stopped before becoming ready.',
        'Timed out waiting for Vite dev server.',
      );

      const e2ePage = await browser.newPage();
      const e2eErrors: string[] = [];
      e2ePage.on('pageerror', (error) => e2eErrors.push(error.message));
      e2ePage.setDefaultTimeout(30 * 60 * 1000);
      await e2ePage.goto(`http://127.0.0.1:${e2ePort}/benchmark.html`, { waitUntil: 'domcontentloaded' });

      const hnsw = (await e2ePage.evaluate(`
        (async () => {
          await import('/src/infrastructure/workers/workerClients.ts');
          const model = await import('/src/engines/engines.ts');
          await model.installPretrainedEmbeddingModel(() => {});
          const database = await import('/src/infrastructure/knowledgeStore.ts');
          await database.deleteKnowledgeDatabase();
          const texts = [
            'A recursive function calls itself with a smaller input until it reaches a base case.',
            'Hàm đệ quy gọi lại chính nó với đầu vào nhỏ hơn cho đến khi gặp điều kiện dừng.',
            'Cây xanh phát triển khỏe mạnh khi được tưới nước đều đặn.',
          ];
          await model.embedTextsPretrained(texts);
          await database.setKnowledgeMetadata('pretrained-embedding-v1', {
            ready: true, model: 'e2e-hnsw', dtype: 'fp32', dimensions: 384,
          });
          await database.putKnowledgeRecords([
            { id: 'recursion-english', question: 'How does a recursive function work?', answer: texts[0], status: 'approved' },
            { id: 'recursion-vietnamese', question: 'Hàm đệ quy hoạt động như thế nào?', answer: texts[1], status: 'approved' },
            { id: 'tree-care', question: 'Cách chăm sóc cây xanh', answer: texts[2], status: 'approved' },
          ], { source: 'learned' });
          const index = await database.rebuildPretrainedEmbeddingIndex({ batchSize: 16 });
          const metadata = await database.getKnowledgeMetadata('pretrained-embedding-v1');
          const results = await database.searchPretrainedKnowledgeVectors(texts[0], {
            source: 'learned', limit: 5, candidateLimit: 100, minScore: -1,
          });
          return {
            usearchIndexed: index.usearchIndexed,
            processed: index.processed,
            usearchError: index.usearchError || null,
            metadata,
            retrievalBackend: results?.[0]?.retrievalBackend || null,
            ids: (results || []).map((item) => item.record.id),
          };
        })()
      `)) as UsearchHnswE2eReport;

      assert.ok(
        hnsw.usearchIndexed > 0,
        `rebuildPretrainedEmbeddingIndex must build a real USearch HNSW index, got ${JSON.stringify(hnsw)}.`,
      );
      assert.equal(
        hnsw.retrievalBackend,
        'usearch-hnsw',
        `searchPretrainedKnowledgeVectors must execute a USearch HNSW query, got ${JSON.stringify(hnsw)}.`,
      );
      assert.equal(
        hnsw.ids[0],
        'recursion-english',
        'HNSW-backed pretrained vector search should rank the matching concept first.',
      );
      assert.deepEqual(e2eErrors, [], `Browser page errors: ${e2eErrors.join('; ')}`);
      console.log('USearch HNSW end-to-end validation passed:', JSON.stringify(hnsw));
      await e2ePage.close();
    } finally {
      await stopChildServer(e2eServer);
    }

    console.log(
      'Demi + USearch WASM browser validation passed:',
      JSON.stringify({ demi: result, usearch: usearchReport }),
    );
  } finally {
    await browser?.close();
    await stopChildServer(server);
  }
}

const suiteArg = process.argv[2] ?? '';
const suiteRunners: Record<BrowserSuiteName, () => Promise<void>> = {
  ui: runUiSuite,
  llm: runLlmSuite,
  wasm: runWasmSuite,
};

assert.ok(
  Object.hasOwn(suiteRunners, suiteArg),
  `Unknown browser test suite "${suiteArg}". Choose ui, llm, or wasm.`,
);
await suiteRunners[suiteArg as BrowserSuiteName]();
