import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright';

const port = Number.parseInt(process.env.DEMI_MODEL_TEST_PORT || '4175', 10);
const url = `http://127.0.0.1:${port}`;

async function stopServer(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;
  const exited = new Promise((resolve) => child.once('exit', resolve));
  child.kill('SIGTERM');
  const stopped = await Promise.race([exited.then(() => true), delay(5000).then(() => false)]);
  if (!stopped) {
    child.kill('SIGKILL');
    await exited;
  }
}
const server = spawn(process.execPath, ['node_modules/vite/bin/vite.js', '--host', '127.0.0.1', '--port', String(port), '--strictPort'], {
  stdio: 'inherit',
  env: { ...process.env, DISABLE_HMR: 'true', GITHUB_ACTIONS: 'false', GITHUB_REPOSITORY: '' },
});
let browser;
try {
  let ready = false;
  for (let attempt = 0; attempt < 120; attempt += 1) {
    if (server.exitCode !== null) throw new Error('Vite server exited before model test.');
    try {
      const response = await fetch(url);
      if (response.ok) { ready = true; break; }
    } catch {
      // The local server may still be starting; retry on the next interval.
    }
    await delay(500);
  }
  if (!ready) throw new Error('Timed out waiting for Vite model-test server.');

  browser = await chromium.launch({ headless: true, args: ['--enable-precise-memory-info'] });
  const context = await browser.newContext();
  const page = await context.newPage();
  const pageErrors = [];
  page.setDefaultTimeout(30 * 60 * 1000);
  page.on('console', (message) => {
    if (/modelProgress|semanticCheck/.test(message.text())) process.stdout.write('[browser] ' + message.text() + '\\n');
  });
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await page.goto(url + '/benchmark.html', { waitUntil: 'domcontentloaded' });

  const online = await page.evaluate(async () => {
    const model = await import('/src/storage/pretrainedEmbedding.js');
    let lastProgressBucket = -1;
    const installed = await model.installPretrainedEmbeddingModel((event) => {
      if (event.status === 'progress_total') {
        const bucket = Math.floor(event.progress / 10);
        if (bucket > lastProgressBucket) {
          lastProgressBucket = bucket;
          console.log(JSON.stringify({ modelProgress: event.status, progress: event.progress }));
        }
      }
    });
    const texts = [
      'Người điều khiển xe mô tô phải đội mũ bảo hiểm đúng quy chuẩn khi tham gia giao thông.',
      'Người lái xe máy cần đội mũ bảo hiểm đạt chuẩn khi lưu thông trên đường.',
      'Cây xanh cần được tưới nước đều đặn vào buổi sáng để phát triển.',
    ];
    const vectors = await model.embedTextsPretrained(texts);
    const database = await import('/src/storage/knowledgeDatabase.js');
    await database.deleteKnowledgeDatabase();
    await database.setKnowledgeMetadata('pretrained-embedding-v1', {
      ready: true,
      model: installed.model,
      dtype: installed.dtype,
      dimensions: installed.dimensions,
    });
    await database.putKnowledgeRecords([
      {
        id: 'helmet-rule-1',
        question: 'Quy định đội mũ bảo hiểm xe máy',
        answer: texts[0],
        status: 'approved',
      },
      {
        id: 'helmet-rule-2',
        question: 'Bắt buộc đội mũ bảo hiểm khi đi xe máy',
        answer: texts[1],
        status: 'approved',
      },
      {
        id: 'tree-care',
        question: 'Cách chăm sóc cây xanh',
        answer: texts[2],
        status: 'approved',
      },
    ], { source: 'learned' });
    const vectorResults = await database.searchPretrainedKnowledgeVectors(texts[0], {
      source: 'learned',
      limit: 5,
      candidateLimit: 100,
      minScore: -1,
    });
    const vectorSearchIds = vectorResults.map((item) => item.record.id);
    const vectorSearchScores = vectorResults.map((item) => item.score);
    const cosine = (left, right) => left.reduce((sum, value, index) => sum + value * right[index], 0);
    const relatedCosine = cosine(vectors[0], vectors[1]);
    const unrelatedCosine = cosine(vectors[0], vectors[2]);
    console.log(JSON.stringify({ semanticCheck: { relatedCosine, unrelatedCosine } }));
    return {
      installed,
      dimensions: vectors.map((vector) => vector.length),
      relatedCosine,
      unrelatedCosine,
      vectorSearchIds,
      vectorSearchScores,
      storage: await navigator.storage?.estimate?.() ?? null,
      userAgent: navigator.userAgent,
    };
  });
  if (pageErrors.length) throw new Error('Browser page errors: ' + pageErrors.join(' | '));
  assert.equal(online.installed.ready, true);
  assert.deepEqual(online.dimensions, [384, 384, 384]);
  assert.ok(Number.isFinite(online.relatedCosine) && Number.isFinite(online.unrelatedCosine));
  assert.ok(online.relatedCosine > online.unrelatedCosine,
    'Vietnamese semantically related sentences should rank above unrelated text');
  assert.equal(online.vectorSearchIds[0], 'helmet-rule-1',
    'Indexed pretrained Vector Search should rank the matching safety record first');

  await context.route('**/*', async (route) => {
    const requestUrl = route.request().url();
    if (requestUrl.startsWith(url) || requestUrl.startsWith('data:') || requestUrl.startsWith('blob:')) {
      await route.continue();
    } else {
      await route.abort('internetdisconnected');
    }
  });
  await page.reload({ waitUntil: 'domcontentloaded' });
  const offline = await page.evaluate(async () => {
    const model = await import('/src/storage/pretrainedEmbedding.js');
    const vectors = await model.embedTextsPretrained([
      'Người đi xe máy phải đội mũ bảo hiểm.',
      'Một câu kiểm tra mô hình đã cache.',
    ]);
    const database = await import('/src/storage/knowledgeDatabase.js');
    const vectorResults = await database.searchPretrainedKnowledgeVectors(
      'Người điều khiển xe mô tô phải đội mũ bảo hiểm đúng quy chuẩn khi tham gia giao thông.',
      { source: 'learned', limit: 5, candidateLimit: 100, minScore: -1 }
    );
    return {
      available: Array.isArray(vectors),
      dimensions: vectors?.map((vector) => vector.length) ?? [],
      vectorSearchIds: vectorResults.map((item) => item.record.id),
      vectorSearchScores: vectorResults.map((item) => item.score),
    };
  });
  if (pageErrors.length) throw new Error('Browser page errors: ' + pageErrors.join(' | '));
  assert.equal(offline.available, true, 'Cached model must load with all external network requests blocked');
  assert.deepEqual(offline.dimensions, [384, 384]);
  assert.equal(offline.vectorSearchIds[0], 'helmet-rule-1',
    'Pretrained vector search must still work with all external requests blocked');

  const report = {
    benchmark: 'real-chromium-pretrained-embedding',
    model: online.installed,
    onlineValidation: {
      dimensions: online.dimensions,
      vectorSearchIds: online.vectorSearchIds,
      vectorSearchScores: online.vectorSearchScores,
      relatedCosine: online.relatedCosine,
      unrelatedCosine: online.unrelatedCosine,
      semanticOrderingPassed: online.relatedCosine > online.unrelatedCosine,
    },
    offlineValidation: {
      externalNetworkBlocked: true,
      cachedModelLoaded: offline.available,
      dimensions: offline.dimensions,
      vectorSearchIds: offline.vectorSearchIds,
      vectorSearchScores: offline.vectorSearchScores,
    },
    storage: online.storage,
    userAgent: online.userAgent,
    completedAt: new Date().toISOString(),
  };
  const { writeFile } = await import('node:fs/promises');
  await writeFile('pretrained-embedding-browser-test.json', JSON.stringify(report, null, 2));
  process.stdout.write(JSON.stringify(report, null, 2) + '\\n');
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  await browser?.close();
  await stopServer(server);
}
