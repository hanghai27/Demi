import {
  countKnowledgeRecords,
  createKnowledgeReviewProposal,
  deleteKnowledgeRecord,
  getKnowledgeReviewProposals,
  getKnowledgePage,
  getKnowledgeVersions,
  putKnowledgeRecord,
  resolveKnowledgeReviewProposal,
  replaceKnowledgeSource,
} from './knowledgeDatabase.js';
import { loadLearnedKnowledge } from '../utils/chatStorage.js';
import {
  createInitializationGate,
  getAllKnowledgeRecords,
  migrateLegacyKnowledgeRecords,
} from './knowledgeRepositoryUtils.js';

const MIGRATION_KEY = 'legacy-learned-migration-v1';
const PAGE_SIZE = 200;
const runInitialization = createInitializationGate();

export function initializeLearnedKnowledgeRepository({ legacyEntries } = {}) {
  return runInitialization(async () => {
    await migrateLegacyKnowledgeRecords({
      migrationKey: MIGRATION_KEY,
      source: 'learned',
      loadEntries: () => legacyEntries ?? loadLearnedKnowledge(),
    });
    return getLearnedKnowledgeCount();
  });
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
  return getAllKnowledgeRecords('learned', PAGE_SIZE);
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
