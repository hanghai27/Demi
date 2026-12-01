import { findBestAnswer } from '../utils/chatbotEngine.js';
import { searchKnowledgeHybridCandidates } from '../storage/knowledgeDatabase.js';
import { installKnowledgePack } from '../storage/knowledgePack.js';

self.addEventListener('message', async (event) => {
  const { requestId, type, query, manifest, buffer } = event.data || {};
  if (type !== 'search' && type !== 'install-pack') return;

  try {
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
