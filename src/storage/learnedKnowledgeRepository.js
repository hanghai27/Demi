import {
  countKnowledgeRecords,
  deleteKnowledgeRecord,
  getKnowledgeMetadata,
  getKnowledgePage,
  putKnowledgeRecord,
  replaceKnowledgeSource,
  setKnowledgeMetadata,
} from './knowledgeDatabase.js';
import { loadLearnedKnowledge } from '../utils/chatStorage.js';

const MIGRATION_KEY = 'legacy-learned-migration-v1';
const PAGE_SIZE = 200;
let initializationPromise;

export async function initializeLearnedKnowledgeRepository() {
  if (initializationPromise) return initializationPromise;

  initializationPromise = (async () => {
    const migration = await getKnowledgeMetadata(MIGRATION_KEY);
    if (!migration?.completed) {
      const legacyEntries = loadLearnedKnowledge();
      const existingCount = await countKnowledgeRecords('learned');

      if (existingCount === 0 && legacyEntries.length > 0) {
        await replaceKnowledgeSource('learned', legacyEntries);
      }

      await setKnowledgeMetadata(MIGRATION_KEY, {
        completed: true,
        imported: existingCount === 0 ? legacyEntries.length : 0,
        completedAt: new Date().toISOString(),
      });
    }

    return getLearnedKnowledgeCount();
  })().catch((error) => {
    initializationPromise = undefined;
    throw error;
  });

  return initializationPromise;
}

export async function getLearnedKnowledgeCount() {
  return countKnowledgeRecords('learned');
}

export async function getLearnedKnowledgePage({ afterId = null, limit = PAGE_SIZE, query = '' } = {}) {
  await initializeLearnedKnowledgeRepository();
  return getKnowledgePage({
    source: 'learned',
    afterId,
    limit,
    query,
  });
}

export async function getAllLearnedKnowledge() {
  await initializeLearnedKnowledgeRepository();
  const records = [];
  let afterId = null;

  while (true) {
    const page = await getKnowledgePage({
      source: 'learned',
      afterId,
      limit: PAGE_SIZE,
    });
    records.push(...page.records);
    if (!page.hasMore) return records;
    afterId = page.nextCursor;
  }
}

export async function saveLearnedKnowledgeRecord(entry) {
  await initializeLearnedKnowledgeRepository();
  return putKnowledgeRecord(entry, { source: 'learned' });
}

export async function removeLearnedKnowledgeRecord(id) {
  await initializeLearnedKnowledgeRepository();
  return deleteKnowledgeRecord(id, { source: 'learned' });
}

export async function replaceAllLearnedKnowledge(entries) {
  await initializeLearnedKnowledgeRepository();
  if (!Array.isArray(entries)) {
    throw new TypeError('Danh sách kiến thức đã học phải là một mảng.');
  }
  return replaceKnowledgeSource('learned', entries);
}
