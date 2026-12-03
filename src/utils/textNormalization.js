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
