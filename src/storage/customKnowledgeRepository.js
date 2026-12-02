import {
  countKnowledgeRecords,
  getKnowledgePage,
  replaceKnowledgeSource,
} from './knowledgeDatabase.js';
import { loadCustomKnowledge } from '../utils/chatStorage.js';
import {
  createInitializationGate,
  getAllKnowledgeRecords,
  migrateLegacyKnowledgeRecords,
} from './knowledgeRepositoryUtils.js';

const MIGRATION_KEY = 'legacy-custom-migration-v1';
const PAGE_SIZE = 200;
const runInitialization = createInitializationGate();

/**
 * @param {{ legacyEntries?: Array<{ id: string, [key: string]: unknown }>, baseSignature?: string }} [options]
 */
export function initializeCustomKnowledgeRepository({
  legacyEntries,
  baseSignature,
} = {}) {
  return runInitialization(async () => {
    await migrateLegacyKnowledgeRecords({
      migrationKey: MIGRATION_KEY,
      source: 'custom',
      loadEntries: () => legacyEntries
        ?? loadCustomKnowledge(undefined, baseSignature),
      metadata: { baseSignature: baseSignature ?? null },
    });
    return getCustomKnowledgeCount();
  });
}

export async function getCustomKnowledgeCount() {
  return countKnowledgeRecords('custom');
}

export async function getCustomKnowledgePage({
  afterId = null,
  limit = PAGE_SIZE,
  query = '',
} = {}) {
  await initializeCustomKnowledgeRepository();
  return getKnowledgePage({
    source: 'custom',
    afterId,
    limit,
    query,
  });
}

export async function getAllCustomKnowledge() {
  await initializeCustomKnowledgeRepository();
  return getAllKnowledgeRecords('custom', PAGE_SIZE);
}

export async function replaceAllCustomKnowledge(entries) {
  await initializeCustomKnowledgeRepository();
  if (!Array.isArray(entries)) {
    throw new TypeError('Danh sách kiến thức tùy chỉnh phải là một mảng.');
  }
  return replaceKnowledgeSource('custom', entries);
}
