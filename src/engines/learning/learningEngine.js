import { calculateSimilarity } from '../retrieval/chatbotEngine.js';
import { extractKeywords } from '../../utils/textNormalization.js';

export const LEARN_DUPLICATE_THRESHOLD = 0.58;

/**
 * @typedef {{
 *   id: string,
 *   question: string,
 *   answer: string,
 *   keywords?: string[],
 *   status?: string,
 *   source?: string,
 *   createdAt?: string,
 *   updatedAt?: string,
 *   [key: string]: any,
 * }} LearnedKnowledgeEntry
 */

/**
 * @param {string} payload
 * @returns {{ ok: true, question: string, answer: string } | { ok: false, error: string }}
 */
export function parseLearnCommandPayload(payload) {
  const raw = String(payload ?? '');
  const separatorIndex = raw.indexOf('|');
  if (separatorIndex < 1) {
    return { ok: false, error: 'Cú pháp: /learn [câu hỏi] | [câu trả lời]' };
  }

  const question = raw.slice(0, separatorIndex).trim();
  const answer = raw.slice(separatorIndex + 1).trim();
  const validation = validateLearnedKnowledge({ question, answer });
  if (!validation.valid) {
    return { ok: false, error: validation.error };
  }
  return { ok: true, question, answer };
}

/**
 * @param {string} question
 * @param {Array<Record<string, any>>} [candidates]
 * @param {{ excludeId?: string | null, threshold?: number }} [options]
 * @returns {{ item: Record<string, any>, similarity: number } | null}
 */
export function findNearDuplicateKnowledge(
  question,
  candidates = [],
  { excludeId = null, threshold = LEARN_DUPLICATE_THRESHOLD } = {}
) {
  let bestMatch = null;
  let bestSimilarity = 0;

  for (const item of candidates) {
    if (!item?.question || (excludeId !== null && item.id === excludeId)) continue;
    const similarity = calculateSimilarity(question, item.question);
    if (similarity >= threshold && similarity > bestSimilarity) {
      bestMatch = item;
      bestSimilarity = similarity;
    }
  }

  return bestMatch ? { item: bestMatch, similarity: bestSimilarity } : null;
}

/**
 * @param {string} payload
 * @param {Array<Record<string, any>>} [existing]
 * @returns {
 *   | { ok: false, error: string }
 *   | { ok: true, updated: false, reviewRequired: true, duplicate: Record<string, any>, similarity: number, entry: LearnedKnowledgeEntry }
 *   | { ok: true, updated: false, reviewRequired: false, entry: LearnedKnowledgeEntry }
 * }
 */
export function learnFromCommand(payload, existing = []) {
  const parsed = parseLearnCommandPayload(payload);
  if (!parsed.ok) return parsed;

  const { question, answer } = parsed;
  const match = findNearDuplicateKnowledge(question, existing);
  const now = new Date().toISOString();

  if (match) {
    return {
      ok: true,
      updated: false,
      reviewRequired: true,
      duplicate: match.item,
      similarity: match.similarity,
      entry: {
        ...match.item,
        question,
        answer,
        keywords: extractKeywords(question),
        status: 'pending_review',
        updatedAt: now,
      },
    };
  }

  return {
    ok: true,
    updated: false,
    reviewRequired: false,
    entry: {
      id: `learn_${globalThis.crypto?.randomUUID?.() || `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`}`,
      question,
      answer,
      keywords: extractKeywords(question),
      status: 'approved',
      source: 'user_learning',
      createdAt: now,
      updatedAt: now,
    },
  };
}

/**
 * @param {{ question?: unknown, answer?: unknown } | null | undefined} entry
 * @returns {{ valid: true } | { valid: false, error: string }}
 */
export function validateLearnedKnowledge(entry) {
  if (!entry || typeof entry.question !== 'string' || !entry.question.trim()) {
    return { valid: false, error: 'Câu hỏi không được để trống.' };
  }
  if (entry.question.trim().length > 500) {
    return { valid: false, error: 'Câu hỏi tối đa 500 ký tự.' };
  }
  if (typeof entry.answer !== 'string' || !entry.answer.trim()) {
    return { valid: false, error: 'Câu trả lời không được để trống.' };
  }
  if (entry.answer.trim().length > 10000) {
    return { valid: false, error: 'Câu trả lời tối đa 10.000 ký tự.' };
  }
  return { valid: true };
}
