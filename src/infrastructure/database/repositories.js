import {
  countKnowledgeRecords,
  createKnowledgeReviewProposal,
  deleteKnowledgeRecord,
  getKnowledgeMetadata,
  getKnowledgePage,
  getKnowledgeRecordsByIds,
  getKnowledgeReviewProposals,
  getKnowledgeVersions,
  normalizeKnowledgeRecord,
  putKnowledgeRecord,
  putKnowledgeRecords,
  replaceKnowledgeSource,
  resolveKnowledgeReviewProposal,
  searchKnowledgeCandidates,
  setKnowledgeMetadata,
} from './knowledgeDatabase.js';
import {
  loadCustomKnowledge,
  loadLearnedKnowledge,
} from '../../utils/chatStorage.js';

function createInitializationGate() {
  let initializationPromise;
  return (initialize) => {
    if (initializationPromise) return initializationPromise;
    initializationPromise = initialize().finally(() => {
      initializationPromise = undefined;
    });
    return initializationPromise;
  };
}

async function migrateLegacyKnowledgeRecords({
  migrationKey,
  source,
  loadEntries,
  metadata = {},
}) {
  const migration = await getKnowledgeMetadata(migrationKey);
  if (migration?.completed) return;

  const entries = loadEntries();
  if (!Array.isArray(entries)) {
    throw new TypeError('Nguồn legacy phải trả về một danh sách kiến thức.');
  }
  const existing = entries.length
    ? await getKnowledgeRecordsByIds(
      entries.map((entry) => entry.id),
      { source },
    )
    : [];
  const existingIds = new Set(existing.map((entry) => entry.id));
  const missingEntries = entries.filter((entry) => !existingIds.has(entry.id));
  let importResult = { written: 0, skipped: 0, batches: 0 };

  if (missingEntries.length > 0) {
    // The existence check and insertion are separate operations. Use the
    // transactional insert-if-absent policy so a concurrent tab cannot have
    // its newer record overwritten between those operations.
    importResult = await putKnowledgeRecords(missingEntries, {
      source,
      conflictPolicy: 'skip',
    });
  }

  const importedRecords = entries.length
    ? await getKnowledgeRecordsByIds(
      entries.map((entry) => entry.id),
      { source },
    )
    : [];
  const importedById = new Map(importedRecords.map((record) => [record.id, record]));
  for (const entry of entries) {
    const expected = normalizeKnowledgeRecord(entry, source);
    if (!importedById.has(expected.id)) {
      throw new Error(`Không xác minh được bản ghi legacy sau khi nhập: ${expected.id}.`);
    }
  }

  await setKnowledgeMetadata(migrationKey, {
    completed: true,
    imported: importResult.written,
    completedAt: new Date().toISOString(),
    ...metadata,
  });
}

async function getAllKnowledgeRecords(source, pageSize) {
  const records = [];
  let afterId = null;
  while (true) {
    const page = await getKnowledgePage({
      source,
      afterId,
      limit: pageSize,
    });
    records.push(...page.records);
    if (!page.hasMore) return records;
    afterId = page.nextCursor;
  }
}

const CUSTOM_MIGRATION_KEY = 'legacy-custom-migration-v1';
const LEARNED_MIGRATION_KEY = 'legacy-learned-migration-v1';
const CUSTOM_PAGE_SIZE = 200;
const LEARNED_PAGE_SIZE = 200;
const runCustomInitialization = createInitializationGate();
const runLearnedInitialization = createInitializationGate();

/**
 * @param {{ legacyEntries?: Array<{ id: string, [key: string]: unknown }>, baseSignature?: string }} [options]
 */
export function initializeCustomKnowledgeRepository({
  legacyEntries,
  baseSignature,
} = {}) {
  return runCustomInitialization(async () => {
    await migrateLegacyKnowledgeRecords({
      migrationKey: CUSTOM_MIGRATION_KEY,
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
  limit = CUSTOM_PAGE_SIZE,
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
  return getAllKnowledgeRecords('custom', CUSTOM_PAGE_SIZE);
}

export async function replaceAllCustomKnowledge(entries) {
  await initializeCustomKnowledgeRepository();
  if (!Array.isArray(entries)) {
    throw new TypeError('Danh sách kiến thức tùy chỉnh phải là một mảng.');
  }
  return replaceKnowledgeSource('custom', entries);
}

export function initializeLearnedKnowledgeRepository({ legacyEntries } = {}) {
  return runLearnedInitialization(async () => {
    await migrateLegacyKnowledgeRecords({
      migrationKey: LEARNED_MIGRATION_KEY,
      source: 'learned',
      loadEntries: () => legacyEntries ?? loadLearnedKnowledge(),
    });
    return getLearnedKnowledgeCount();
  });
}

export async function getLearnedKnowledgeCount() {
  return countKnowledgeRecords('learned');
}

export async function getLearnedKnowledgePage({
  afterId = null,
  limit = LEARNED_PAGE_SIZE,
  query = '',
} = {}) {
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
  return getAllKnowledgeRecords('learned', LEARNED_PAGE_SIZE);
}

export async function getLearnedKnowledgeRecord(id) {
  await initializeLearnedKnowledgeRepository();
  const [record] = await getKnowledgeRecordsByIds([id], { source: 'learned' });
  return record;
}

export async function getLearnedKnowledgeCandidates(query) {
  await initializeLearnedKnowledgeRepository();
  return searchKnowledgeCandidates(query, { source: 'learned' });
}

export async function saveLearnedKnowledgeRecord(entry) {
  await initializeLearnedKnowledgeRepository();
  return putKnowledgeRecord(entry, { source: 'learned' });
}

export async function createLearnedKnowledgeReviewProposal({ recordId, proposedRecord, similarity }) {
  await initializeLearnedKnowledgeRepository();
  return createKnowledgeReviewProposal({
    recordId,
    source: 'learned',
    proposedRecord,
    similarity,
  });
}

export async function getPendingLearnedKnowledgeReviews() {
  await initializeLearnedKnowledgeRepository();
  return getKnowledgeReviewProposals({ status: 'pending_review' });
}

export async function resolveLearnedKnowledgeReview(proposalId, decision) {
  await initializeLearnedKnowledgeRepository();
  return resolveKnowledgeReviewProposal(proposalId, decision);
}

export async function getLearnedKnowledgeVersions(recordId) {
  await initializeLearnedKnowledgeRepository();
  return getKnowledgeVersions(recordId, { source: 'learned' });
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
