import {
  countKnowledgeRecords,
  getKnowledgeMetadata,
  getKnowledgeRecordsByIds,
  getKnowledgePage,
  putKnowledgeRecords,
  replaceKnowledgeSource,
  setKnowledgeMetadata,
} from './knowledgeDatabase.js';
import { loadCustomKnowledge } from '../utils/chatStorage.js';

const MIGRATION_KEY = 'legacy-custom-migration-v1';
const PAGE_SIZE = 200;
let initializationPromise;

/**
 * @param {{ legacyEntries?: Array<{ id: string, [key: string]: unknown }>, baseSignature?: string, baseEntries?: Array<Record<string, unknown>> }} [options]
 */
export async function initializeCustomKnowledgeRepository({
  legacyEntries,
  baseSignature,
  baseEntries = [],
} = {}) {
  if (initializationPromise) return initializationPromise;

  initializationPromise = (async () => {
    const migration = await getKnowledgeMetadata(MIGRATION_KEY);
    if (!migration?.completed) {
      const entriesToMigrate = legacyEntries
        ?? loadCustomKnowledge(undefined, baseSignature, baseEntries);
      const existing = entriesToMigrate.length
        ? await getKnowledgeRecordsByIds(
          entriesToMigrate.map((entry) => entry.id),
          { source: 'custom' }
        )
        : [];
      const existingIds = new Set(existing.map((entry) => entry.id));
      const missingEntries = entriesToMigrate.filter((entry) => !existingIds.has(entry.id));

      if (missingEntries.length > 0) {
        await putKnowledgeRecords(missingEntries, { source: 'custom' });
      }

      await setKnowledgeMetadata(MIGRATION_KEY, {
        completed: true,
        imported: missingEntries.length,
        completedAt: new Date().toISOString(),
        baseSignature: baseSignature ?? null,
      });
    }

    return getCustomKnowledgeCount();
  })().finally(() => {
    initializationPromise = undefined;
  });

  return initializationPromise;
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
  const records = [];
  let afterId = null;

  while (true) {
    const page = await getKnowledgePage({
      source: 'custom',
      afterId,
      limit: PAGE_SIZE,
    });
    records.push(...page.records);
    if (!page.hasMore) return records;
    afterId = page.nextCursor;
  }
}

export async function replaceAllCustomKnowledge(entries) {
  await initializeCustomKnowledgeRepository();
  if (!Array.isArray(entries)) {
    throw new TypeError('Danh sách kiến thức tùy chỉnh phải là một mảng.');
  }
  return replaceKnowledgeSource('custom', entries);
}
