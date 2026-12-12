import { formatErrorMessage, sliceTextHeadSafe } from './../../utils/textNormalization.ts';
import { installWasmEngines, loadDemiWasm } from '../../bindings/demiWasm.ts';
import { findBestAnswer } from './../../engines/retrieval/chatbotEngine.ts';
import {
  installPretrainedEmbeddingModel,
  removePretrainedEmbeddingModel,
} from './../../engines/retrieval/embeddingEngine.ts';
import {
  installKnowledgePack,
  prepareVerifiedExportReport,
  resolveVerifiedExportReport,
  type ExportProgressInfo,
} from './../../features/knowledge/knowledgePack.ts';
import {
  clearPretrainedEmbeddingIndex,
  rebuildPretrainedEmbeddingIndex,
  searchKnowledgeHybridCandidates,
  setKnowledgeMetadata,
  type KnowledgeProgress,
} from './../database/knowledgeDatabase.ts';

const wasmRuntimeReady = loadDemiWasm().then((wasm) => {
  installWasmEngines(wasm);
});

const SUPPORTED_WORKER_TYPES = new Set([
  'search',
  'install-pack',
  'install-embedding-model',
  'remove-embedding-model',
  'prepare-export-report',
  'resolve-export-report',
]);

self.addEventListener('message', async (event) => {
  await wasmRuntimeReady;
  const {
    requestId,
    type,
    query,
    manifest,
    buffer,
    includeCandidates,
    baseData,
    entries,
    choices,
    precomputedReport,
  } = event.data || {};
  if (!Number.isSafeInteger(requestId) || requestId < 1) return;
  if (!SUPPORTED_WORKER_TYPES.has(type)) {
    self.postMessage({ requestId, error: 'Loại yêu cầu worker không hợp lệ.' });
    return;
  }

  try {
    if (type === 'prepare-export-report') {
      const result = await prepareVerifiedExportReport(baseData, entries, {
        chunkSize: 25,
        yieldBetweenChunks: false,
        onProgress: (progress: { stage: string; processed: number; total: number }) => self.postMessage({ requestId, progress }),
      });
      self.postMessage({ requestId, result });
      return;
    }

    if (type === 'resolve-export-report') {
      const result = await resolveVerifiedExportReport(
        baseData,
        entries,
        choices,
        precomputedReport,
        (progress: ExportProgressInfo) => self.postMessage({ requestId, progress }),
      );
      self.postMessage({ requestId, result });
      return;
    }

    if (type === 'remove-embedding-model') {
      const index = await clearPretrainedEmbeddingIndex({
        onProgress: (progress: KnowledgeProgress) => self.postMessage({
          requestId,
          progress: { stage: 'remove-index', ...progress },
        }),
      });
      const cache = await removePretrainedEmbeddingModel();
      self.postMessage({ requestId, result: { index, cache } });
      return;
    }

    if (type === 'install-embedding-model') {
      const model = await installPretrainedEmbeddingModel((progress: unknown) => {
        self.postMessage({ requestId, progress: { stage: 'download', ...(progress as Record<string, unknown>) } });
      });
      // Do not advertise an old or partially rebuilt index as ready.
      await setKnowledgeMetadata('pretrained-embedding-v1', { ready: false, indexed: 0 });
      const index = await rebuildPretrainedEmbeddingIndex({
        batchSize: 16,
        onProgress: (progress: KnowledgeProgress) => self.postMessage({
          requestId,
          progress: { stage: 'index', ...progress },
        }),
      });
      if (index.skipped > 0) {
        throw new Error(
          `Embedding index changed while rebuilding (${index.skipped} records skipped). Retry model indexing.`
        );
      }
      await setKnowledgeMetadata('pretrained-embedding-v1', {
        ready: true,
        model: model.model,
        dtype: model.dtype,
        dimensions: model.dimensions,
        indexed: index.processed,
        installedAt: new Date().toISOString(),
      });
      self.postMessage({ requestId, result: { model, index } });
      return;
    }

    if (type === 'install-pack') {
      if (!(buffer instanceof ArrayBuffer || ArrayBuffer.isView(buffer)) || buffer.byteLength <= 0) {
        throw new TypeError('Dữ liệu gói kiến thức không hợp lệ hoặc rỗng.');
      }
      const file = new Blob([buffer as BlobPart]);
      const result = await installKnowledgePack({ manifest, file });
      self.postMessage({ requestId, result });
      return;
    }

    if (typeof query !== 'string' || !query.trim()) {
      self.postMessage({ requestId, error: 'Câu hỏi tìm kiếm không hợp lệ.' });
      return;
    }
    const candidates = await searchKnowledgeHybridCandidates(query);
    const result = findBestAnswer(query, candidates);
    const context = includeCandidates
      ? candidates.slice(0, 3).map((item) => ({
          id: item.id,
          question: item.question || '',
          keywords: Array.isArray(item.keywords) ? item.keywords.slice(0, 12) : [],
          answer: typeof item.answer === 'string' ? sliceTextHeadSafe(item.answer, 2400) : '',
          source: item.source || '',
          category: item.category || item.categoryId || '',
          categoryId: item.categoryId || item.category || '',
        }))
      : undefined;
    self.postMessage({
      requestId,
      result,
      candidateCount: candidates.length,
      ...(context ? { candidates: context } : {}),
    });
  } catch (error) {
    self.postMessage({
      requestId,
      error: formatErrorMessage(error, 'Không thể tìm kiếm kho kiến thức.'),
    });
  }
});
