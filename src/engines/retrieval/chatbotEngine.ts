import { extractKeywords, normalizeText } from './../../utils/textNormalization.ts';

const FALLBACK_MESSAGE =
  'Xin lỗi, mình chưa có thông tin về câu hỏi này. Bạn có muốn dạy mình không? Hãy gõ: /learn [câu hỏi] | [câu trả lời]';

const MEDIUM_MATCH_MESSAGE =
  'Mình tìm thấy nội dung tương tự nhưng chưa đủ chắc chắn để trả lời chính xác. Bạn có thể diễn đạt rõ hơn hoặc thêm ngữ cảnh không?';

const GENERIC_KEYWORD_TOKENS = new Set([
  'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
  'what', 'which', 'who', 'whom', 'whose', 'when', 'where', 'why', 'how',
  'do', 'does', 'did', 'can', 'could', 'should', 'would', 'will',
  'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'and', 'or',
  'la', 'là', 'gì', 'gi', 'nào', 'nao', 'sao', 'của', 'cua', 'và', 'va',
  'có', 'co', 'không', 'khong', 'cách', 'cach', 'thế', 'the', 'như', 'nhu',
  'về', 've', 'cho', 'tại', 'tai', 'vì', 'vi', 'khi', 'nếu', 'neu',
  'ai', 'đâu', 'dau', 'bao', 'nhiêu', 'nhieu', 'mấy', 'may',
  'tôi', 'toi', 'bạn', 'ban', 'mình', 'minh', 'này', 'nay', 'đó', 'do', 'kia',
  'được', 'duoc', 'trong', 'ngoài', 'ngoai', 'trên', 'tren', 'dưới', 'duoi',
  'với', 'voi', 'hay', 'thì', 'thi', 'mà', 'ma', 'nên', 'nen', 'phải', 'phai',
  'làm', 'lam', 'một', 'hai', 'ba', 'các', 'những', 'nói', 'biết', 'xem', 'dùng',
  'tìm', 'hỏi', 'trả', 'lời',
]);

const preparedEntryCache = new WeakMap<object, { cacheKey: string; comparables: PreparedComparable[] }>();

interface WasmSimilarityEngine {
  calculateLevenshtein?: (left: string, right: string) => number;
  calculateSimilarity: (left: string, right: string) => number;
  calculateCharacterSimilarity?: (left: string, right: string, size: number) => number;
  extractCharacterNgrams?: (text: string, size: number) => string;
  findBestAnswer: (question: string, entriesJson: string, highThreshold: number, mediumThreshold: number) => string;
}

let wasmSimilarityEngine: WasmSimilarityEngine | null = null;

/**
 * Install the verified Rust/WASM similarity engine. Passing null restores the
 * legacy JavaScript implementation, which remains the safe fallback.
 */
export function installWasmSimilarityEngine(engine: WasmSimilarityEngine | null) {
  if (engine === null) {
    wasmSimilarityEngine = null;
    return;
  }
  if (
    typeof engine.calculateSimilarity !== 'function' ||
    typeof engine.findBestAnswer !== 'function'
  ) {
    throw new TypeError('Demi WASM similarity engine không tương thích.');
  }
  wasmSimilarityEngine = engine;
}

function warnSimilarityFallback(error: unknown) {
  console.warn('Demi: Rust/WASM similarity thất bại; dùng bộ xử lý JavaScript an toàn.', error);
}

/** Runs a WASM engine call, warning and returning undefined on failure. */
function tryWasm<T>(invoke: () => T): T | undefined {
  try {
    return invoke();
  } catch (error) {
    warnSimilarityFallback(error);
    return undefined;
  }
}

function calculateLevenshteinFromChars(a: readonly string[], b: readonly string[]) {
  if (!a.length) return b.length;
  if (!b.length) return a.length;

  let previous = new Uint32Array(b.length + 1);
  let current = new Uint32Array(b.length + 1);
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

export function calculateLevenshtein(left: unknown, right: unknown) {
  const levenshtein = wasmSimilarityEngine?.calculateLevenshtein;
  if (levenshtein) {
    const distance = tryWasm(() => levenshtein(
      typeof left === 'string' ? left : '',
      typeof right === 'string' ? right : '',
    ));
    if (distance !== undefined) return distance;
  }
  const normalizeComparable = (value: unknown) =>
    typeof value === 'string' ? value.normalize('NFC').toLowerCase() : '';
  return calculateLevenshteinFromChars(
    Array.from(normalizeComparable(left)),
    Array.from(normalizeComparable(right)),
  );
}

function buildNgramSet(normalizedText: string, size = 3): Set<string> {
  if (!normalizedText) return new Set();
  const characters = Array.from(normalizedText.replace(/\s+/g, ' '));
  const width = Math.max(1, Math.min(5, Math.trunc(size) || 3));
  if (characters.length <= width) return new Set([characters.join('')]);
  const grams = new Set<string>();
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
export function extractCharacterNgrams(text: unknown, size = 3): string[] {
  const extractNgrams = wasmSimilarityEngine?.extractCharacterNgrams;
  if (extractNgrams) {
    const grams = tryWasm(() => JSON.parse(extractNgrams(text as string, size)));
    if (Array.isArray(grams) && grams.every((gram) => typeof gram === 'string')) {
      return grams;
    }
  }
  return [...buildNgramSet(normalizeText(text), size)];
}

function diceSimilaritySets(a: Set<string>, b: Set<string>) {
  if (!a.size || !b.size) return 0;
  let overlap = 0;
  const [smaller, larger] = a.size <= b.size ? [a, b] : [b, a];
  for (const gram of smaller) if (larger.has(gram)) overlap += 1;
  return (2 * overlap) / (a.size + b.size);
}

export function calculateCharacterSimilarity(left: unknown, right: unknown, size = 3) {
  const characterSimilarity = wasmSimilarityEngine?.calculateCharacterSimilarity;
  if (characterSimilarity) {
    const score = tryWasm(() => characterSimilarity(left as string, right as string, size));
    if (score !== undefined) return score;
  }
  return diceSimilaritySets(
    buildNgramSet(normalizeText(left), size),
    buildNgramSet(normalizeText(right), size),
  );
}

function hasAlignedPhraseContainment(shorter: string, longer: string) {
  if (shorter.length >= longer.length) return false;
  const paddedLonger = ` ${longer} `;
  return paddedLonger.includes(` ${shorter} `);
}

interface PreparedComparable {
  normalized: string;
  chars: string[];
  charLength: number;
  tokens: Set<string>;
  ngrams: Set<string>;
}

function prepareComparableFromNormalized(normalized: string): PreparedComparable {
  if (!normalized) {
    return {
      normalized: '',
      chars: [],
      charLength: 0,
      tokens: new Set(),
      ngrams: new Set(),
    };
  }
  const chars = Array.from(normalized);
  return {
    normalized,
    chars,
    charLength: chars.length,
    tokens: new Set(extractKeywords(normalized) as string[]),
    ngrams: buildNgramSet(normalized),
  };
}

export function prepareComparableText(text: unknown): PreparedComparable {
  return prepareComparableFromNormalized(normalizeText(text));
}

export function scorePreparedPair(
  a: PreparedComparable | null | undefined,
  b: PreparedComparable | null | undefined,
  minThreshold = 0,
) {
  if (!a?.normalized || !b?.normalized) return 0;
  if (a.normalized === b.normalized) return 1;

  let intersectionCount = 0;
  const [smallerTokens, largerTokens] = a.tokens.size <= b.tokens.size
    ? [a.tokens, b.tokens]
    : [b.tokens, a.tokens];
  for (const token of smallerTokens) {
    if (largerTokens.has(token)) intersectionCount += 1;
  }
  const unionSize = a.tokens.size + b.tokens.size - intersectionCount;
  const keywordSimilarity = intersectionCount / Math.max(1, unionSize);
  const characterSimilarity = diceSimilaritySets(a.ngrams, b.ngrams);

  const minTokenCount = Math.min(a.tokens.size, b.tokens.size);
  const phraseContainmentBonus =
    minTokenCount >= 2 &&
    (hasAlignedPhraseContainment(a.normalized, b.normalized) ||
      hasAlignedPhraseContainment(b.normalized, a.normalized))
      ? 0.15
      : 0;

  const baseScore =
    characterSimilarity * 0.5 + keywordSimilarity * 0.3 + phraseContainmentBonus;
  const maxCharLength = Math.max(1, a.charLength, b.charLength);
  const maxEditSimilarity = Math.min(a.charLength, b.charLength) / maxCharLength;
  const upperBound = Math.max(0, Math.min(1, baseScore + maxEditSimilarity * 0.2));
  if (minThreshold > 0 && upperBound < minThreshold) {
    return upperBound;
  }

  const editSimilarity =
    1 - calculateLevenshteinFromChars(a.chars, b.chars) / maxCharLength;

  // Character n-grams provide the language-level signal; token overlap,
  // edit distance, and aligned phrase containment support multi-word matching.
  return Math.max(0, Math.min(1, baseScore + editSimilarity * 0.2));
}

export function calculateSimilarity(left: unknown, right: unknown) {
  const calculate = wasmSimilarityEngine?.calculateSimilarity;
  if (calculate) {
    const score = tryWasm(() => calculate(
      typeof left === 'string' ? left : '',
      typeof right === 'string' ? right : '',
    ));
    if (score !== undefined) return score;
  }
  return scorePreparedPair(prepareComparableText(left), prepareComparableText(right));
}

export interface KnowledgeEntry {
  id?: unknown;
  question?: unknown;
  answer?: string;
  keywords?: unknown;
  status?: unknown;
  [key: string]: unknown;
}

function isApprovedKnowledgeEntry(item: KnowledgeEntry | null | undefined) {
  return Boolean(
    item &&
    (!item.status || item.status === 'approved') &&
    typeof item.answer === 'string' &&
    item.answer.trim()
  );
}

function isSpecificKeywordComparable(
  preparedKeyword: PreparedComparable | null | undefined,
  preparedQuestion: PreparedComparable | null | undefined,
) {
  if (!preparedKeyword?.normalized) return false;
  if (preparedKeyword.tokens.size >= 2) return true;
  if (preparedKeyword.tokens.size === 0) {
    return preparedKeyword.charLength >= 2;
  }
  const [singleToken] = preparedKeyword.tokens;
  if (!singleToken || singleToken.length < 2 || GENERIC_KEYWORD_TOKENS.has(singleToken)) {
    return false;
  }
  if (
    preparedQuestion &&
    preparedQuestion.tokens.size >= 2 &&
    preparedQuestion.tokens.has(singleToken)
  ) {
    return false;
  }
  return true;
}

function getPreparedEntryComparables(item: KnowledgeEntry): PreparedComparable[] {
  const questionText = typeof item.question === 'string' && item.question.trim()
    ? item.question.trim()
    : '';
  const keywordTexts: string[] = Array.isArray(item.keywords)
    ? item.keywords.filter((candidate): candidate is string => typeof candidate === 'string' && Boolean(candidate.trim()))
    : [];
  const cacheKey = `${questionText}\u0000${keywordTexts.join('\u0000')}`;
  const cached = preparedEntryCache.get(item);
  if (cached && cached.cacheKey === cacheKey) {
    return cached.comparables;
  }

  const preparedQuestion = questionText ? prepareComparableText(questionText) : null;
  const comparables: PreparedComparable[] = [];
  if (preparedQuestion?.normalized) {
    comparables.push(preparedQuestion);
  }

  for (const keyword of keywordTexts) {
    const preparedKeyword = prepareComparableText(keyword);
    if (!preparedKeyword.normalized) continue;
    if (preparedQuestion && preparedKeyword.normalized === preparedQuestion.normalized) continue;
    if (!isSpecificKeywordComparable(preparedKeyword, preparedQuestion)) continue;
    comparables.push(preparedKeyword);
  }

  preparedEntryCache.set(item, { cacheKey, comparables });
  return comparables;
}

interface AnswerOptions {
  highThreshold?: number;
  mediumThreshold?: number;
}

function findBestAnswerJs(question: unknown, entries: KnowledgeEntry[] = [], options: AnswerOptions = {}) {
  if (typeof question !== 'string' || !question.trim() || !Array.isArray(entries)) {
    return { status: 'unknown', answer: FALLBACK_MESSAGE, question };
  }
  // Exact normalized matches must be resolved before semantic filtering.
  // This also covers short questions whose words are all filtered as stopwords,
  // so correctness does not depend on keyword extraction.
  const queryPrepared = prepareComparableText(question);
  const normalizedQuestion = queryPrepared.normalized;
  const preparedEntries: Array<{ item: KnowledgeEntry; comparables: PreparedComparable[] }> = [];

  for (const item of entries) {
    if (!isApprovedKnowledgeEntry(item)) continue;
    const comparables = getPreparedEntryComparables(item);
    if (!comparables.length) continue;
    for (const candidate of comparables) {
      if (candidate.normalized === normalizedQuestion) {
        return {
          status: 'matched',
          answer: item.answer,
          entry: item,
          score: 1,
          question,
        };
      }
    }
    preparedEntries.push({ item, comparables });
  }

  const highThreshold = options.highThreshold ?? 0.62;
  const mediumThreshold = options.mediumThreshold ?? 0.38;
  let bestMatch: KnowledgeEntry | null = null;
  let bestScore = 0;

  for (const { item, comparables } of preparedEntries) {
    let entryBest = 0;
    const minNeeded = Math.max(mediumThreshold, bestScore);
    for (const candidate of comparables) {
      const score = scorePreparedPair(queryPrepared, candidate, minNeeded);
      if (score > entryBest) entryBest = score;
    }
    if (entryBest > bestScore) {
      bestScore = entryBest;
      bestMatch = item;
    }
  }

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

export function findBestAnswer(question: unknown, entries: KnowledgeEntry[] = [], options: AnswerOptions = {}) {
  const highThreshold = options?.highThreshold ?? 0.62;
  const mediumThreshold = options?.mediumThreshold ?? 0.38;
  const findBest = wasmSimilarityEngine?.findBestAnswer;
  if (
    findBest &&
    typeof question === 'string' &&
    Array.isArray(entries)
  ) {
    const wasmResult = tryWasm(() => {
      const result = JSON.parse(findBest(
        question,
        JSON.stringify(entries),
        highThreshold,
        mediumThreshold,
      ));
      if (
        result && typeof result.status === 'string' &&
        typeof result.answer === 'string'
      ) {
        const entryIndex = Number.isSafeInteger(result.entryIndex)
          ? result.entryIndex
          : null;
        const entry = entryIndex !== null && entryIndex >= 0 && entryIndex < entries.length
          ? entries[entryIndex]
          : undefined;
        return {
          status: result.status,
          answer: result.answer,
          ...(entry ? { entry } : {}),
          ...(Number.isFinite(result.score) ? { score: result.score } : {}),
          question: typeof result.question === 'string' ? result.question : question,
        };
      }
      return undefined;
    });
    if (wasmResult) return wasmResult;
  }
  return findBestAnswerJs(question, entries, options);
}
