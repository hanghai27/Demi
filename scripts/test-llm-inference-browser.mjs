import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import { writeFile } from 'node:fs/promises';
import { chromium } from 'playwright';

const port = Number.parseInt(process.env.DEMI_LLM_TEST_PORT || '4178', 10);
const timeoutMs = Number.parseInt(process.env.DEMI_LLM_TEST_TIMEOUT_MS || '1800000', 10);
const url = `http://127.0.0.1:${port}`;
let server;
let browser;

function startServer() {
  return spawn(process.execPath, [
    'node_modules/vite/bin/vite.js', '--host', '127.0.0.1',
    '--port', String(port), '--strictPort',
  ], {
    stdio: 'inherit',
    env: { ...process.env, DISABLE_HMR: 'true', GITHUB_ACTIONS: 'false', GITHUB_REPOSITORY: '' },
  });
}

async function stopServer() {
  if (!server || server.exitCode !== null || server.signalCode !== null) return;
  server.kill('SIGTERM');
  await Promise.race([
    new Promise((resolve) => server.once('exit', resolve)),
    delay(5000).then(() => server.kill('SIGKILL')),
  ]);
}

async function waitForServer() {
  for (let attempt = 0; attempt < 120; attempt += 1) {
    if (server.exitCode !== null) throw new Error('Vite exited before LLM inference test.');
    try {
      const response = await fetch(url);
      if (response.ok) return;
    } catch {
      // Vite is still starting.
    }
    await delay(500);
  }
  throw new Error('Timed out waiting for Vite.');
}

try {
  server = startServer();
  await waitForServer();
  browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({ serviceWorkers: 'allow' });
  const page = await context.newPage();
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await page.goto(url, { waitUntil: 'domcontentloaded' });

  const report = await page.evaluate(async ({ timeoutMs }) => {
    const modelModule = await import('/src/engines/llm/modelCatalog.js');
    const model = modelModule.DEFAULT_LLM_MODEL;
    const worker = new globalThis.Worker('/src/infrastructure/workers/llm.worker.js', { type: 'module' });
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
        reject(new Error(`LLM worker request ${type} timed out after ${timeoutMs}ms.`));
      }, timeoutMs);
      const onMessage = (event) => {
        if (event.data?.requestId !== requestId) return;
        const data = event.data;
        if (data.type === 'progress') {
          progressEvents += 1;
        } else {
          events.push({ requestId, ...data, timestamp: new Date().toISOString() });
        }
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
        reject(new Error(event.message || `LLM worker crashed during ${type}.`));
      };
      const onWorkerMessageError = () => {
        cleanup();
        reject(new Error(`LLM worker returned an unreadable message during ${type}.`));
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
        throw new Error('Qwen2.5 inference completed without non-empty generated text.');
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
        storage: await navigator.storage?.estimate?.() ?? null,
        completedAt: new Date().toISOString(),
      };
    } finally {
      worker.terminate();
    }
  }, { timeoutMs });

  assert.equal(report.modelId, 'onnx-community/Qwen2.5-0.5B-Instruct');
  assert.equal(report.revision, '22942cb7d7ba4cc81bb4673549ca4d4614469b5e');
  assert.ok(report.generatedCharacters > 0);
  if (pageErrors.length) throw new Error('Browser page errors: ' + pageErrors.join(' | '));
  const artifact = {
    benchmark: 'real-chromium-qwen25-inference',
    ...report,
  };
  await writeFile('qwen25-browser-inference.json', JSON.stringify(artifact, null, 2));
  process.stdout.write(JSON.stringify(artifact, null, 2) + '\n');
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  await browser?.close();
  await stopServer();
}
