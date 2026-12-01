import { findBestAnswer } from '../utils/chatbotEngine.js';
import { searchKnowledgeCandidates } from '../storage/knowledgeDatabase.js';

self.addEventListener('message', async (event) => {
  const { requestId, type, query } = event.data || {};
  if (type !== 'search' || typeof query !== 'string') return;

  try {
    const candidates = await searchKnowledgeCandidates(query);
    const result = findBestAnswer(query, candidates);
    self.postMessage({ requestId, result, candidateCount: candidates.length });
  } catch (error) {
    self.postMessage({
      requestId,
      error: error instanceof Error ? error.message : 'Không thể tìm kiếm kho kiến thức.',
    });
  }
});
