import { calculateSimilarity } from '../retrieval/chatbotEngine.js';
import { extractKeywords } from '../../utils/textNormalization.js';

export function learnFromCommand(payload, existing = []) {
  const raw = String(payload ?? '');
  const separatorIndex = raw.indexOf('|');
  if (separatorIndex < 1) {
    return { ok: false, error: 'Cú pháp: /learn [câu hỏi] | [câu trả lời]' };
  }

  const question = raw.slice(0, separatorIndex).trim();
  const answer = raw.slice(separatorIndex + 1).trim();
  const validation = validateLearnedKnowledge({ question, answer });
  if (!validation.valid) return { ok: false, error: validation.error };

  let duplicate;
  let duplicateSimilarity = 0;
  for (const item of existing) {
    if (!item?.question) continue;
    const similarity = calculateSimilarity(question, item.question);
    if (similarity >= 0.58) {
      duplicate = item;
      duplicateSimilarity = similarity;
      break;
    }
  }
  const now = new Date().toISOString();

  if (duplicate) {
    return {
      ok: true,
      updated: false,
      reviewRequired: true,
      duplicate,
      similarity: duplicateSimilarity,
      entry: {
        ...duplicate,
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
