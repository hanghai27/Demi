export const FALLBACK_MESSAGE =
  'Xin lỗi, mình chưa có thông tin về câu hỏi này. Bạn có muốn dạy mình không? Hãy gõ: /learn [câu hỏi] | [câu trả lời]';

export const MEDIUM_MATCH_MESSAGE =
  'Mình tìm thấy một chủ đề gần giống, nhưng chưa đủ chắc chắn để trả lời chính xác. Bạn vui lòng bổ sung loại phương tiện, hành vi, điều kiện hoặc năm áp dụng nhé.';

const PRESERVED_SHORT_TERMS = new Set(['a1', 'a', 'b1', 'b', 'c1']);

const STOPWORDS = new Set([
  'la', 'gi', 'bao', 'nhieu', 'the', 'nao', 'o', 'dau', 'khi', 'toi',
  'ban', 'cho', 'hoi', 'va', 'hay', 'cua', 'co', 'mot', 'nhung', 'cac',
  'thi', 'voi', 've', 'trong', 'nay', 'do', 'sao', 'hom',
]);

const VEHICLE_TERMS = [
  ['motorcycle', ['xe may', 'xe mo to', 'mo to', 'xe gan may', 'xe may dien']],
  ['car', ['o to', 'xe oto', 'xe o to']],
  ['truck', ['xe tai', 'o to tai']],
  ['bus', ['xe khach', 'xe buyt']],
  ['electric_bicycle', ['xe dap dien']],
  ['bicycle', ['xe dap']],
];

const ACTION_TERMS = [
  ['red_light', ['vuot den do', 'den do', 'khong chap hanh den tin hieu', 'khong chap hanh hieu lenh den tin hieu']],
  ['alcohol', ['nong do con', 'ruou bia', 'uong ruou', 'uong bia']],
  ['helmet', ['khong doi mu', 'doi mu', 'mu bao hiem', 'khong cai quai', 'cai quai']],
  ['phone', ['su dung dien thoai', 'dung dien thoai', 'nhan tin', 'cam dien thoai']],
  ['speed', ['chay qua toc do', 'vuot toc do', 'qua toc do']],
  ['wrong_way', ['di nguoc chieu', 'nguoc chieu duong mot chieu']],
  ['passengers', ['cho qua so nguoi', 'cho qua nguoi']],
  ['accident', ['tai nan giao thong', 'gay tai nan']],
  ['parking', ['dung do', 'dung xe', 'do xe']],
  ['seatbelt', ['day an toan', 'that day an toan']],
  ['license', ['giay phep lai xe', 'bang lai xe', 'khong co bang lai', 'khong mang bang lai']],
];

const CONDITION_TERMS = [
  ['under_16', ['duoi 16 tuoi']],
  ['under_18', ['duoi 18 tuoi']],
  ['under_10', ['duoi 10 tuoi']],
  ['under_6', ['duoi 6 tuoi']],
  ['under_50cc', ['duoi 50cc', 'duoi 50 cm3']],
  ['over_50cc', ['tren 50cc', 'tren 50 cm3', 'tu 50cc tro len']],
  ['accident', ['gay tai nan', 'co tai nan']],
  ['no_accident', ['khong gay tai nan', 'khong co tai nan']],
];

const YEAR_RE = /\b(20\d{2})\b/g;
const PENALTY_TERMS = [
  'muc phat', 'bi phat', 'xu phat', 'phat bao nhieu', 'bao nhieu tien',
  'tru diem', 'tuoc giay phep', 'tuoc bang lai',
];

function hasPhrase(text, phrase) {
  return ` ${text} `.includes(` ${phrase} `);
}

function collectTerms(text, groups) {
  return groups
    .filter(([, terms]) => terms.some((term) => hasPhrase(text, term)))
    .map(([id]) => id);
}

export function normalizeVietnamese(text) {
  if (typeof text !== 'string') return '';
  return text
    .toLocaleLowerCase('vi')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/đ/g, 'd')
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Extract individual Unicode word/number tokens instead of relying on a
 * manually curated dictionary of joined phrases. Short alphabetic tokens and
 * compact alphanumeric labels such as A1 remain searchable.
 */
export function extractKeywords(text) {
  const value = normalizeVietnamese(text);
  if (!value) return [];
  const tokens = value.match(/[\p{L}\p{N}]+(?:[._+#-][\p{L}\p{N}]+)*/gu) || [];
  return [...new Set(tokens.filter((token) =>
    !STOPWORDS.has(token) &&
    (Array.from(token).length > 1 || PRESERVED_SHORT_TERMS.has(token) || /^\d+$/u.test(token))
  ))];
}

export function getQuestionDimensions(text) {
  const value = normalizeVietnamese(text);
  const underage = hasPhrase(value, 'chua du tuoi');
  const conditions = collectTerms(value, CONDITION_TERMS);
  if (underage && !conditions.includes('under_16') && !conditions.includes('under_18')) {
    conditions.push('underage_unspecified');
  }

  const vehicles = collectTerms(value, VEHICLE_TERMS);
  // Keep the most specific vehicle class when a phrase also contains a broader class.
  if (vehicles.includes('truck') || vehicles.includes('bus')) {
    const carIndex = vehicles.indexOf('car');
    if (carIndex >= 0) vehicles.splice(carIndex, 1);
  }
  if (vehicles.includes('electric_bicycle')) {
    const index = vehicles.indexOf('bicycle');
    if (index >= 0) vehicles.splice(index, 1);
  }

  return {
    vehicles,
    actions: collectTerms(value, ACTION_TERMS),
    conditions,
    years: [...new Set([...value.matchAll(YEAR_RE)].map((match) => match[1]))],
    negated:
      hasPhrase(value.replace(/\b(?:co|duoc|can|phai|nen)\b.*\bkhong$/, ''), 'khong') ||
      hasPhrase(value, 'chua'),
  };
}

export function areQuestionsCompatible(left, right) {
  const a = getQuestionDimensions(left);
  const b = getQuestionDimensions(right);

  // The query is the left-hand side: every explicit query dimension must
  // be represented by the candidate. A broader answer may cover a narrower
  // query, but a narrow candidate must not answer a broader/multi-scope query.
  for (const key of ['vehicles', 'actions', 'conditions', 'years']) {
    if (a[key].length && b[key].length &&
      !a[key].every((value) => b[key].includes(value))) return false;
  }

  if (a.negated !== b.negated && (a.negated || b.negated)) return false;
  return true;
}

export function areQuestionScopesEquivalent(left, right) {
  const a = getQuestionDimensions(left);
  const b = getQuestionDimensions(right);

  for (const key of ['vehicles', 'actions', 'conditions', 'years']) {
    const leftValues = [...a[key]].sort();
    const rightValues = [...b[key]].sort();
    if (leftValues.length !== rightValues.length ||
        leftValues.some((value, index) => value !== rightValues[index])) {
      return false;
    }
  }

  return a.negated === b.negated;
}

export function calculateLevenshtein(left, right) {
  const a = normalizeVietnamese(left);
  const b = normalizeVietnamese(right);
  if (!a) return b.length;
  if (!b) return a.length;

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
  const value = normalizeVietnamese(text);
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
  const a = normalizeVietnamese(left);
  const b = normalizeVietnamese(right);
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

function isPenaltyQuestion(question) {
  const normalized = normalizeVietnamese(question);
  return PENALTY_TERMS.some((term) => hasPhrase(normalized, term));
}

function getEntryVehicleScope(item) {
  const keywordText = [
    item.question || '',
    ...(Array.isArray(item.keywords) ? item.keywords : []),
  ].join(' ');
  const answerText = typeof item.answer === 'string' ? item.answer : '';
  return [
    ...new Set([
      ...getQuestionDimensions(keywordText).vehicles,
      ...getQuestionDimensions(answerText).vehicles,
    ]),
  ];
}

export function findBestAnswer(question, entries = [], options = {}) {
  if (typeof question !== 'string' || !question.trim() || !Array.isArray(entries)) {
    return { status: 'unknown', answer: FALLBACK_MESSAGE, question };
  }

  // Exact normalized matches must be resolved before semantic filtering.
  // This also covers short questions whose words are all filtered as stopwords,
  // so correctness does not depend on keyword extraction.
  const normalizedQuestion = normalizeVietnamese(question);
  for (const item of entries) {
    if (!item || (item.status && item.status !== 'approved') ||
      typeof item.answer !== 'string' || !item.answer.trim()) continue;

    const exactCandidates = [
      item.question,
      ...(Array.isArray(item.keywords) ? item.keywords : []),
    ];
    if (exactCandidates.some((candidate) =>
      typeof candidate === 'string' &&
      normalizeVietnamese(candidate) === normalizedQuestion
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

  const queryDimensions = getQuestionDimensions(question);
  const penaltyIntent = isPenaltyQuestion(question);
  let bestMatch = null;
  let bestScore = 0;
  let bestNeedsClarification = false;
  let bestHasSemanticOverlap = false;
  let bestSpecificity = -1;

  for (const item of entries) {
    if (!item || (item.status && item.status !== 'approved') || typeof item.answer !== 'string' || !item.answer.trim()) continue;

    const keywords = Array.isArray(item.keywords) ? item.keywords.filter(Boolean) : [];
    const candidates = [item.question, ...keywords].filter(
      (candidate) => typeof candidate === 'string' && candidate.trim(),
    );
    if (!candidates.length) continue;

    // Compare the query with each phrase independently. Combining all keywords
    // can accidentally mix "đội mũ" with "không đội mũ" and create a false
    // negation conflict for the entire record.
    let bestCandidate = '';
    let score = 0;
    for (const candidate of candidates) {
      if (!areQuestionsCompatible(question, candidate)) continue;
      const candidateScore = calculateSimilarity(question, candidate);
      if (candidateScore > score) {
        score = candidateScore;
        bestCandidate = candidate;
      }
    }
    if (!bestCandidate) continue;

    const entryVehicles = getEntryVehicleScope(item);
    if (
      queryDimensions.vehicles.length &&
      entryVehicles.length &&
      !queryDimensions.vehicles.every((vehicle) => entryVehicles.includes(vehicle))
    ) continue;

    if (queryDimensions.vehicles.length && !entryVehicles.length && penaltyIntent) {
      continue;
    }

    const entryDimensions = getQuestionDimensions(bestCandidate);
    const needsClarification =
      (penaltyIntent && !queryDimensions.vehicles.length && entryVehicles.length === 1) ||
      (queryDimensions.years.length !== entryDimensions.years.length) ||
      (queryDimensions.conditions.length > 0 && entryDimensions.conditions.length === 0) ||
      (queryDimensions.actions.length > 0 && entryDimensions.actions.length === 0);

    const queryKeywords = extractKeywords(question);
    const entryKeywords = [...new Set(keywords.flatMap(extractKeywords))];
    const matchingKeywords = queryKeywords.filter((keyword) => entryKeywords.includes(keyword));
    const keywordCoverage = matchingKeywords.length / Math.max(1, queryKeywords.length);
    score = Math.max(score, score * 0.4 + keywordCoverage * 0.6);
    // A single shared word is not enough evidence for a multi-word query.
    // Accent normalization makes unrelated words such as "vàng" and "vàng"
    // indistinguishable, so require two shared tokens unless the query itself
    // contains only one searchable token.
    const hasSemanticOverlap =
      queryKeywords.length > 0 && matchingKeywords.length >= Math.min(2, queryKeywords.length) ||
      queryDimensions.actions.some((value) => entryDimensions.actions.includes(value)) ||
      queryDimensions.vehicles.some((value) => entryVehicles.includes(value));

    const specificity = queryDimensions.vehicles.length && entryVehicles.length
      ? queryDimensions.vehicles.length / entryVehicles.length
      : 0;
    const isBetterMatch =
      score > bestScore ||
      (Math.abs(score - bestScore) < 0.000001 && specificity > bestSpecificity);

    if (isBetterMatch) {
      bestScore = score;
      bestMatch = item;
      bestNeedsClarification = needsClarification;
      bestHasSemanticOverlap = hasSemanticOverlap;
      bestSpecificity = specificity;
    }
  }

  const highThreshold = options.highThreshold ?? 0.62;
  const mediumThreshold = options.mediumThreshold ?? 0.38;

  if (bestMatch && bestScore >= highThreshold && !bestNeedsClarification && bestHasSemanticOverlap) {
    return {
      status: 'matched',
      answer: bestMatch.answer,
      entry: bestMatch,
      score: bestScore,
      question,
    };
  }

  if (bestMatch && bestScore >= mediumThreshold && bestHasSemanticOverlap) {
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

export function findBotResponse(input, entries = []) {
  return findBestAnswer(input, entries).answer;
}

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

  const duplicate = existing.find((item) =>
    item?.question &&
    areQuestionScopesEquivalent(question, item.question) &&
    calculateSimilarity(question, item.question) >= 0.58
  );
  const now = new Date().toISOString();

  const entry = duplicate
    ? {
        ...duplicate,
        question,
        answer,
        keywords: extractKeywords(question),
        status: 'approved',
        updatedAt: now,
      }
    : {
        id: `learn_${globalThis.crypto?.randomUUID?.() || `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`}`,
        question,
        answer,
        keywords: extractKeywords(question),
        status: 'approved',
        source: 'user_learning',
        createdAt: now,
        updatedAt: now,
      };

  return { ok: true, updated: Boolean(duplicate), entry };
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

export function formatMessageTime(date = new Date()) {
  const value = date instanceof Date ? date : new Date(date);
  if (Number.isNaN(value.getTime())) return '00:00';
  return `${String(value.getHours()).padStart(2, '0')}:${String(value.getMinutes()).padStart(2, '0')}`;
}

export function getNextStreamIndex(total, current, step = 3) {
  if (typeof total !== 'number' || total <= 0) return 0;
  return Math.min(total, Math.max(0, current || 0) + Math.max(1, step || 1));
}
