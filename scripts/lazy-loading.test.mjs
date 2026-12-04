import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const modules = [
  'src/infrastructure/workers/llm.worker.js',
  'src/engines/retrieval/pretrainedEmbedding.js',
];

for (const path of modules) {
  test(`${path} defers Transformers until runtime initialization`, async () => {
    const source = await readFile(new URL(`../${path}`, import.meta.url), 'utf8');

    assert.doesNotMatch(
      source,
      /^\s*import\s+(?:\{[^}]*\}|[\w$]+)\s+from\s+['"]@huggingface\/transformers['"]/m,
      'Transformers must not be part of the module eager dependency graph'
    );
    assert.match(
      source,
      /import\(['"]@huggingface\/transformers['"]\)/,
      'Transformers must be loaded with a dynamic import when the feature is requested'
    );
    assert.match(
      source,
      /transformersPromise\s*\?\?=/,
      'Concurrent callers must share one in-flight runtime initialization'
    );
    assert.match(
      source,
      /transformersPromise\s*=\s*null/,
      'A rejected initialization must be retryable'
    );
  });
}
