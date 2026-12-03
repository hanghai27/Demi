import { extractKeywords, normalizeText } from '../../utils/textNormalization.js';

const FALLBACK_MESSAGE =
  'Xin lỗi, mình chưa có thông tin về câu hỏi này. Bạn có muốn dạy mình không? Hãy gõ: /learn [câu hỏi] | [câu trả lời]';

const MEDIUM_MATCH_MESSAGE =
  'Mình tìm thấy nội dung tương tự nhưng chưa đủ chắc chắn để trả lời chính xác. Bạn có thể diễn đạt rõ hơn hoặc thêm ngữ cảnh không?';

export function calculateLevenshtein(left, right) {
  const normalizeComparable = (value) =>
    typeof value === 'string' ? value.normalize('NFC').toLowerCase() : '';
  const a = Array.from(normalizeComparable(left));
  const b = Array.from(normalizeComparable(right));
  if (!a.length) return b.length;
  if (!b.length) return a.length;

  let previous = Array.from({ length: b.length + 1 }, (_, index) => index);
  for (let row = 1; row <= a.length; row += 1) {
    const current = [row];
    for (let column = 1; column <= b.length; column += 1) {
      current[column] = Math.min(
        current[column - 1] + 1,
        previous[column] + 1,
        previous[column - 1] + (a[row - 1] === b[column - 1] ? 0 : 1),
      );
    }
    previous = current;
  }
  return previous[b.length];
}
/**
 * Split normalized text into overlapping character n-grams.
 * This works across Vietnamese accents, Latin alphabets and other scripts
 * without requiring a hand-maintained list of compound keywords.
 */
export function extractCharacterNgrams(text, size = 3) {
  const value = normalizeText(text);
  if (!value) return [];
  const characters = Array.from(value.replace(/\s+/g, ' '));
  const width = Math.max(1, Math.min(5, Math.trunc(size) || 3));
  if (characters.length <= width) return [characters.join('')];
  const grams = new Set();
  for (let index = 0; index <= characters.length - width; index += 1) {
    const gram = characters.slice(index, index + width).join('');
    if (gram.trim()) grams.add(gram);
  }
  return [...grams];
}

export function calculateCharacterSimilarity(left, right, size = 3) {
  const a = new Set(extractCharacterNgrams(left, size));
  const b = new Set(extractCharacterNgrams(right, size));
  if (!a.size || !b.size) return 0;
  let overlap = 0;
  for (const gram of a) if (b.has(gram)) overlap += 1;
  return (2 * overlap) / (a.size + b.size);
}

export function calculateSimilarity(left, right) {
  const a = normalizeText(left);
  const b = normalizeText(right);
  if (!a || !b) return 0;
  if (a === b) return 1;

  const editSimilarity =
    1 - calculateLevenshtein(a, b) / Math.max(a.length, b.length);
  const leftTokens = new Set(extractKeywords(a));
  const rightTokens = new Set(extractKeywords(b));
  const union = new Set([...leftTokens, ...rightTokens]);
  const intersection = [...leftTokens].filter((token) => rightTokens.has(token));
  const keywordSimilarity = intersection.length / Math.max(1, union.size);
  const characterSimilarity = calculateCharacterSimilarity(a, b);

  // Character n-grams provide the language-level signal; token overlap and
  // edit distance remain supporting signals rather than fixed phrase rules.
  return Math.max(0, Math.min(
    1,
    characterSimilarity * 0.5 + keywordSimilarity * 0.3 + editSimilarity * 0.2,
  ));
}

export function findBestAnswer(question, entries = [], options = {}) {
  if (typeof question !== 'string' || !question.trim() || !Array.isArray(entries)) {
    return { status: 'unknown', answer: FALLBACK_MESSAGE, question };
  }
  // Exact normalized matches must be resolved before semantic filtering.
  // This also covers short questions whose words are all filtered as stopwords,
  // so correctness does not depend on keyword extraction.
  const normalizedQuestion = normalizeText(question);
  for (const item of entries) {
    if (!item || (item.status && item.status !== 'approved') ||
      typeof item.answer !== 'string' || !item.answer.trim()) continue;

    const exactCandidates = [
      item.question,
      ...(Array.isArray(item.keywords) ? item.keywords : []),
    ];
    if (exactCandidates.some((candidate) =>
      typeof candidate === 'string' &&
      normalizeText(candidate) === normalizedQuestion
    )) {
      return {
        status: 'matched',
        answer: item.answer,
        entry: item,
        score: 1,
        question,
      };
    }
  }

  let bestMatch = null;
  let bestScore = 0;

  for (const item of entries) {
    if (!item || (item.status && item.status !== 'approved') || typeof item.answer !== 'string' || !item.answer.trim()) continue;

    const keywords = Array.isArray(item.keywords) ? item.keywords.filter(Boolean) : [];
    const candidates = [item.question, ...keywords].filter(
      (candidate) => typeof candidate === 'string' && candidate.trim(),
    );
    if (!candidates.length) continue;

    const score = Math.max(...candidates.map((candidate) =>
      calculateSimilarity(question, candidate)
    ));
    if (score > bestScore) {
      bestScore = score;
      bestMatch = item;
    }
  }

  const highThreshold = options.highThreshold ?? 0.62;
  const mediumThreshold = options.mediumThreshold ?? 0.38;

  if (bestMatch && bestScore >= highThreshold) {
    return {
      status: 'matched',
      answer: bestMatch.answer,
      entry: bestMatch,
      score: bestScore,
      question,
    };
  }

  if (bestMatch && bestScore >= mediumThreshold) {
    return {
      status: 'ambiguous',
      answer: MEDIUM_MATCH_MESSAGE,
      entry: bestMatch,
      score: bestScore,
      question,
    };
  }

  return { status: 'unknown', answer: FALLBACK_MESSAGE, question };
}
