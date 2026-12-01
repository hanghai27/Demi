import { findBestAnswer } from '../utils/chatbotEngine.js';
import { searchKnowledgeHybridCandidates } from '../storage/knowledgeDatabase.js';
import { installKnowledgePack } from '../storage/knowledgePack.js';
import { installPretrainedEmbeddingModel } from '../storage/pretrainedEmbedding.js';
import { rebuildPretrainedEmbeddingIndex } from '../storage/knowledgeDatabase.js';

self.addEventListener('message', async (event) => {
  const { requestId, type, query, manifest, buffer } = event.data || {};
  if (type !== 'search' && type !== 'install-pack' && type !== 'install-embedding-model') return;

  try {
    if (type === 'install-embedding-model') {
      const model = await installPretrainedEmbeddingModel((progress) => {
        self.postMessage({ requestId, progress: { stage: 'download', ...progress } });
      });
      const index = await rebuildPretrainedEmbeddingIndex({
        batchSize: 16,
        onProgress: (progress) => self.postMessage({
          requestId,
          progress: { stage: 'index', ...progress },
        }),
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

    if (typeof query !== 'string') return;
    const candidates = await searchKnowledgeHybridCandidates(query);
    const result = findBestAnswer(query, candidates);
    self.postMessage({ requestId, result, candidateCount: candidates.length });
  } catch (error) {
    self.postMessage({
      requestId,
      error: error instanceof Error ? error.message : 'Không thể tìm kiếm kho kiến thức.',
    });
  }
});
