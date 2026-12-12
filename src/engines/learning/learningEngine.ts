import { calculateSimilarity } from './../retrieval/chatbotEngine.ts';
import {
  extractKeywords,
  normalizeRecordKeywords,
  validateKnowledgeQuestionAndAnswer,
} from './../../utils/textNormalization.ts';

const LEARN_DUPLICATE_THRESHOLD = 0.58;

interface WasmLearningEngine {
  parseLearnCommand: (payload: string) => string;
  findNearDuplicateKnowledge?: (question: string, candidatesJson: string, excludeId: string | null, threshold: number) => string;
  learnFromCommand: (payload: string, existingJson: string, newIdReview: string, newIdFresh: string, now: string) => string;
}

let wasmLearningEngine: WasmLearningEngine | null = null;

/**
 * Install the verified Rust/WASM learning engine. Passing null restores the
 * legacy JavaScript implementation, which remains the safe fallback.
 */
export function installWasmLearningEngine(engine: WasmLearningEngine | null) {
  if (engine === null) {
    wasmLearningEngine = null;
    return;
  }
  if (
    typeof engine.parseLearnCommand !== 'function' ||
    typeof engine.learnFromCommand !== 'function'
  ) {
    throw new TypeError('Demi WASM learning engine không tương thích.');
  }
  wasmLearningEngine = engine;
}

function warnLearningFallback(error: unknown) {
  console.warn('Demi: Rust/WASM learning thất bại; dùng bộ xử lý JavaScript an toàn.', error);
}

/** Runs a WASM engine call, warning and returning undefined on failure. */
function tryWasm<T>(invoke: () => T): T | undefined {
  try {
    return invoke();
  } catch (error) {
    warnLearningFallback(error);
    return undefined;
  }
}

/**
 * @typedef {{
 *   id: string,
 *   targetId?: string,
 *   question: string,
 *   answer: string,
 *   keywords?: string[],
 *   status?: string,
 *   source?: string,
 *   createdAt?: string,
 *   updatedAt?: string,
 *   [key: string]: unknown,
 * }} LearnedKnowledgeEntry
 */

function createLearnedRecordId(prefix = 'learn') {
  return `${prefix}_${globalThis.crypto?.randomUUID?.() || `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`}`;
}

/**
 * @param {string} payload
 * @returns {{ ok: true, question: string, answer: string } | { ok: false, error: string }}
 */
export function parseLearnCommandPayload(payload: string): { ok: true; question: string; answer: string } | { ok: false; error: string } {
  const raw = String(payload ?? '');
  const parseLearn = wasmLearningEngine?.parseLearnCommand;
  if (parseLearn) {
    const parsed = tryWasm(() => JSON.parse(parseLearn(raw)));
    if (parsed && typeof parsed.ok === 'boolean') {
      return parsed.ok
        ? { ok: true, question: parsed.question, answer: parsed.answer }
        : { ok: false, error: parsed.error };
    }
  }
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
 * @param {Array<Record<string, unknown>>} [candidates]
 * @param {{ excludeId?: string | null, threshold?: number }} [options]
 * @returns {{ item: Record<string, unknown>, similarity: number } | null}
 */
export function findNearDuplicateKnowledge(
  question: string,
  candidates: Array<Record<string, unknown>> = [],
  { excludeId = null, threshold = LEARN_DUPLICATE_THRESHOLD }: { excludeId?: string | null; threshold?: number } = {}
): { item: Record<string, unknown>; similarity: number } | null {
  const list = Array.isArray(candidates) ? candidates : [];
  const findDuplicate = wasmLearningEngine?.findNearDuplicateKnowledge;
  if (findDuplicate && typeof question === 'string') {
    const matched = tryWasm(() => JSON.parse(findDuplicate(
      question,
      JSON.stringify(list),
      excludeId === null || excludeId === undefined ? null : String(excludeId),
      threshold,
    )));
    if (matched && Number.isSafeInteger(matched.index)) {
      const item = list[matched.index];
      if (item) return { item, similarity: matched.similarity };
    } else if (matched === null) {
      return null;
    }
  }
  let bestMatch: Record<string, unknown> | null = null;
  let bestSimilarity = 0;

  for (const item of list) {
    if (!item || typeof item.question !== 'string' || !item.question || (excludeId !== null && item.id === excludeId)) continue;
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
 * @param {Array<Record<string, unknown>>} [existing]
 * @returns {
 *   | { ok: false, error: string }
 *   | { ok: true, updated: false, reviewRequired: true, duplicate: Record<string, unknown>, similarity: number, entry: LearnedKnowledgeEntry }
 *   | { ok: true, updated: false, reviewRequired: false, entry: LearnedKnowledgeEntry }
 * }
 */
function learnFromCommandJs(payload: string, existing: Array<Record<string, unknown>> = []) {
  const parsed = parseLearnCommandPayload(payload);
  if (!parsed.ok) return parsed;

  const { question, answer } = parsed;
  const match = findNearDuplicateKnowledge(question, existing);
  const now = new Date().toISOString();

  if (match) {
    const existingKeywords = Array.isArray(match.item.keywords) ? match.item.keywords : [];
    const mergedKeywords = normalizeRecordKeywords(
      [...existingKeywords, ...extractKeywords(question)],
      { fallbackText: question },
    );
    return {
      ok: true,
      updated: false,
      reviewRequired: true,
      duplicate: match.item,
      similarity: match.similarity,
      entry: {
        id: createLearnedRecordId('learn_review'),
        targetId: typeof match.item.id === 'string' ? match.item.id : String(match.item.id ?? ''),
        question,
        answer,
        keywords: mergedKeywords,
        status: 'pending_review',
        source: typeof match.item.source === 'string' ? match.item.source : 'user_learning',
        createdAt: typeof match.item.createdAt === 'string' ? match.item.createdAt : now,
        updatedAt: now,
      },
    };
  }

  return {
    ok: true,
    updated: false,
    reviewRequired: false,
    entry: {
      id: createLearnedRecordId('learn'),
      question,
      answer,
      keywords: normalizeRecordKeywords([], { fallbackText: question }),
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
export function validateLearnedKnowledge(entry: { question?: unknown; answer?: unknown } | null | undefined): { valid: true } | { valid: false; error: string } {
  const result = validateKnowledgeQuestionAndAnswer(entry);
  return result.valid
    ? { valid: true }
    : { valid: false, error: typeof result.error === 'string' ? result.error : 'Nội dung không hợp lệ.' };
}

export function learnFromCommand(payload: string, existing: Array<Record<string, unknown>> = []) {
  const list = Array.isArray(existing) ? existing : [];
  const learn = wasmLearningEngine?.learnFromCommand;
  if (learn) {
    const result = tryWasm(() => {
      const now = new Date().toISOString();
      return JSON.parse(learn(
        String(payload ?? ''),
        JSON.stringify(list),
        createLearnedRecordId('learn_review'),
        createLearnedRecordId('learn'),
        now,
      ));
    });
    if (result && typeof result.ok === 'boolean') {
      if (!result.ok) return { ok: false, error: result.error };
      if (result.reviewRequired) {
        const duplicate = Number.isSafeInteger(result.duplicateIndex)
          ? list[result.duplicateIndex]
          : undefined;
        return {
          ok: true,
          updated: false,
          reviewRequired: true,
          duplicate,
          similarity: result.similarity,
          entry: result.entry,
        };
      }
      return {
        ok: true,
        updated: false,
        reviewRequired: false,
        entry: result.entry,
      };
    }
  }
  return learnFromCommandJs(payload, list);
}
