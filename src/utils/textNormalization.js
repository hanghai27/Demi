export function normalizeText(text) {
  if (typeof text !== 'string') return '';
  return text
    .normalize('NFC')
    .toLowerCase()
    .replace(/[\p{P}\p{S}]+/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function normalizeSearchText(text) {
  return normalizeText(text)
    .normalize('NFD')
    .replace(/(\p{Script=Latin})\p{M}+/gu, '$1')
    .normalize('NFC');
}

export function extractKeywords(text) {
  const value = normalizeText(text);
  if (!value) return [];
  return [...new Set(value.match(/[\p{L}\p{M}\p{N}]+/gu) || [])];
}

export function uniqueTrimmedStrings(values, maxItems = Infinity) {
  if (!Array.isArray(values)) return [];
  const result = [];
  const seen = new Set();
  for (const value of values) {
    if (typeof value !== 'string') continue;
    const trimmed = value.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    result.push(trimmed);
    if (result.length >= maxItems) break;
  }
  return result;
}

export function canonicalizeValue(value) {
  if (Array.isArray(value)) return value.map(canonicalizeValue);
  if (!value || typeof value !== 'object') return value;
  return Object.fromEntries(
    Object.keys(value).sort().map((key) => [key, canonicalizeValue(value[key])])
  );
}

export function formatErrorMessage(error, fallback = 'Lỗi không xác định.') {
  return error instanceof Error ? error.message : fallback;
}
