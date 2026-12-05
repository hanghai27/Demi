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

  let previous = new Uint16Array(b.length + 1);
  let current = new Uint16Array(b.length + 1);
  for (let index = 0; index <= b.length; index += 1) {
    previous[index] = index;
  }

  for (let row = 1; row <= a.length; row += 1) {
    current[0] = row;
    const charA = a[row - 1];
    for (let column = 1; column <= b.length; column += 1) {
      const substitutionCost = charA === b[column - 1] ? 0 : 1;
      const insertCost = current[column - 1] + 1;
      const deleteCost = previous[column] + 1;
      const replaceCost = previous[column - 1] + substitutionCost;
      current[column] = Math.min(insertCost, deleteCost, replaceCost);
    }
    const swap = previous;
    previous = current;
    current = swap;
  }
  return previous[b.length];
}

function buildNgramSet(normalizedText, size = 3) {
  if (!normalizedText) return new Set();
  const characters = Array.from(normalizedText.replace(/\s+/g, ' '));
  const width = Math.max(1, Math.min(5, Math.trunc(size) || 3));
  if (characters.length <= width) return new Set([characters.join('')]);
  const grams = new Set();
  for (let index = 0; index <= characters.length - width; index += 1) {
    const gram = characters.slice(index, index + width).join('');
    if (gram.trim()) grams.add(gram);
  }
  return grams;
}

/**
 * Split normalized text into overlapping character n-grams.
 * This works across Vietnamese accents, Latin alphabets and other scripts
 * without requiring a hand-maintained list of compound keywords.
 */
export function extractCharacterNgrams(text, size = 3) {
  return [...buildNgramSet(normalizeText(text), size)];
}

function diceSimilaritySets(a, b) {
  if (!a.size || !b.size) return 0;
  let overlap = 0;
  const [smaller, larger] = a.size <= b.size ? [a, b] : [b, a];
  for (const gram of smaller) if (larger.has(gram)) overlap += 1;
  return (2 * overlap) / (a.size + b.size);
}

export function calculateCharacterSimilarity(left, right, size = 3) {
  return diceSimilaritySets(
    buildNgramSet(normalizeText(left), size),
    buildNgramSet(normalizeText(right), size),
  );
}

function hasAlignedPhraseContainment(shorter, longer) {
  if (shorter.length >= longer.length) return false;
  const paddedLonger = ` ${longer} `;
  return paddedLonger.includes(` ${shorter} `);
}

function scoreNormalizedPair(a, aTokens, aNgrams, b) {
  if (!a || !b) return 0;
  if (a === b) return 1;

  const editSimilarity =
    1 - calculateLevenshtein(a, b) / Math.max(a.length, b.length);
  const bTokens = new Set(extractKeywords(b));
  let intersectionCount = 0;
  for (const token of aTokens) {
    if (bTokens.has(token)) intersectionCount += 1;
  }
  const unionSize = aTokens.size + bTokens.size - intersectionCount;
  const keywordSimilarity = intersectionCount / Math.max(1, unionSize);
  const characterSimilarity = diceSimilaritySets(aNgrams, buildNgramSet(b));

  const minTokenCount = Math.min(aTokens.size, bTokens.size);
  const phraseContainmentBonus =
    minTokenCount >= 2 &&
    (hasAlignedPhraseContainment(a, b) || hasAlignedPhraseContainment(b, a))
      ? 0.15
      : 0;

  // Character n-grams provide the language-level signal; token overlap,
  // edit distance, and aligned phrase containment support multi-word matching.
  return Math.max(0, Math.min(
    1,
    characterSimilarity * 0.5 + keywordSimilarity * 0.3 + editSimilarity * 0.2 + phraseContainmentBonus,
  ));
}

export function calculateSimilarity(left, right) {
  const a = normalizeText(left);
  const b = normalizeText(right);
  if (!a || !b) return 0;
  if (a === b) return 1;
  return scoreNormalizedPair(a, new Set(extractKeywords(a)), buildNgramSet(a), b);
}

function isApprovedKnowledgeEntry(item) {
  return Boolean(
    item &&
    (!item.status || item.status === 'approved') &&
    typeof item.answer === 'string' &&
    item.answer.trim()
  );
}

function getEntryComparablePhrases(item) {
  return [
    item.question,
    ...(Array.isArray(item.keywords) ? item.keywords : []),
  ].filter((candidate) => typeof candidate === 'string' && candidate.trim());
}

export function findBestAnswer(question, entries = [], options = {}) {
  if (typeof question !== 'string' || !question.trim() || !Array.isArray(entries)) {
    return { status: 'unknown', answer: FALLBACK_MESSAGE, question };
  }
  // Exact normalized matches must be resolved before semantic filtering.
  // This also covers short questions whose words are all filtered as stopwords,
  // so correctness does not depend on keyword extraction.
  const normalizedQuestion = normalizeText(question);
  const approvedEntries = entries.filter(isApprovedKnowledgeEntry);
  const preparedEntries = [];

  for (const item of approvedEntries) {
    const candidates = getEntryComparablePhrases(item);
    if (!candidates.length) continue;
    const normalizedCandidates = [];
    for (const candidate of candidates) {
      const normalized = normalizeText(candidate);
      if (normalized === normalizedQuestion) {
        return {
          status: 'matched',
          answer: item.answer,
          entry: item,
          score: 1,
          question,
        };
      }
      if (normalized) normalizedCandidates.push(normalized);
    }
    if (normalizedCandidates.length) {
      preparedEntries.push({ item, normalizedCandidates });
    }
  }

  const queryTokens = new Set(extractKeywords(normalizedQuestion));
  const queryNgrams = buildNgramSet(normalizedQuestion);
  let bestMatch = null;
  let bestScore = 0;

  for (const { item, normalizedCandidates } of preparedEntries) {
    let entryBest = 0;
    for (const candidate of normalizedCandidates) {
      const score = scoreNormalizedPair(normalizedQuestion, queryTokens, queryNgrams, candidate);
      if (score > entryBest) entryBest = score;
    }
    if (entryBest > bestScore) {
      bestScore = entryBest;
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
