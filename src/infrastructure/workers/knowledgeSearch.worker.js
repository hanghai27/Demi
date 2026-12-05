import { findBestAnswer } from '../../engines/retrieval/chatbotEngine.js';
import { installKnowledgePack } from '../../features/knowledge/knowledgePack.js';
import {
  clearPretrainedEmbeddingIndex,
  rebuildPretrainedEmbeddingIndex,
  searchKnowledgeHybridCandidates,
  setKnowledgeMetadata,
} from '../database/knowledgeDatabase.js';

self.addEventListener('message', async (event) => {
  const { requestId, type, query, manifest, buffer, includeCandidates } = event.data || {};
  if (!Number.isSafeInteger(requestId) || requestId < 1) return;
  if (type !== 'search' && type !== 'install-pack' &&
    type !== 'install-embedding-model' && type !== 'remove-embedding-model') {
    self.postMessage({ requestId, error: 'Loại yêu cầu worker không hợp lệ.' });
    return;
  }

  try {
    if (type === 'remove-embedding-model') {
      const index = await clearPretrainedEmbeddingIndex({
        onProgress: (progress) => self.postMessage({
          requestId,
          progress: { stage: 'remove-index', ...progress },
        }),
      });
      const { removePretrainedEmbeddingModel } = await import('../../engines/retrieval/pretrainedEmbedding.js');
      const cache = await removePretrainedEmbeddingModel();
      self.postMessage({ requestId, result: { index, cache } });
      return;
    }

    if (type === 'install-embedding-model') {
      const { installPretrainedEmbeddingModel } = await import('../../engines/retrieval/pretrainedEmbedding.js');
      const model = await installPretrainedEmbeddingModel((progress) => {
        self.postMessage({ requestId, progress: { stage: 'download', ...progress } });
      });
      // Do not advertise an old or partially rebuilt index as ready.
      await setKnowledgeMetadata('pretrained-embedding-v1', { ready: false, indexed: 0 });
      const index = await rebuildPretrainedEmbeddingIndex({
        batchSize: 16,
        onProgress: (progress) => self.postMessage({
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
      const file = new Blob([buffer]);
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
          answer: typeof item.answer === 'string' ? item.answer.slice(0, 2400) : '',
          category: item.category || '',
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
      error: error instanceof Error ? error.message : 'Không thể tìm kiếm kho kiến thức.',
    });
  }
});
