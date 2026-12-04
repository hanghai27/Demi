/**
 * Pure helpers for the proposed generation-scoped IndexedDB inverted stores.
 *
 * This module is intentionally not wired into the v13 database. It can be
 * parity-tested independently before any schema migration or production cutover.
 */

const INDEX_FIELDS = Object.freeze({
  tokens: 'knowledgeTokenLookup',
  aliases: 'knowledgeAliasLookup',
  vectorKeys: 'knowledgeVectorLookup',
  pretrainedVectorKeys: 'knowledgePretrainedVectorLookup',
});

function requireNonEmptyString(value, field) {
  if (typeof value !== 'string' || value.length === 0) {
    throw new TypeError(`${field} must be a non-empty string.`);
  }
  return value;
}

function uniqueStrings(values) {
  if (!Array.isArray(values)) return [];
  return [...new Set(values.filter((value) =>
    typeof value === 'string' && value.length > 0
  ))];
}

/**
 * Builds deterministic rows for the generation-owned inverted stores.
 *
 * Compound array keys preserve arbitrary Unicode and delimiter characters
 * without lossy string concatenation or URI-encoding conventions. Each store
 * also needs a non-unique `record` index on `recordKey` so updates can remove
 * all old postings for one record without scanning the whole generation.
 */
export function buildGenerationIndexRows(record, { generationId } = {}) {
  if (!record || typeof record !== 'object' || Array.isArray(record)) {
    throw new TypeError('record must be an object.');
  }

  const generation = requireNonEmptyString(generationId, 'generationId');
  const source = requireNonEmptyString(record.source, 'record.source');
  const recordId = requireNonEmptyString(record.id, 'record.id');

  const values = {
    tokens: uniqueStrings(record.tokens),
    aliases: uniqueStrings(record.normalizedAliases),
    vectorKeys: uniqueStrings(record.vectorKeys),
    pretrainedVectorKeys: uniqueStrings(record.pretrainedVectorKeys),
  };

  return Object.fromEntries(Object.entries(INDEX_FIELDS).map(([field, store]) => [
    store,
    values[field].map((value) => ({
      generationId: generation,
      value,
      source,
      recordId,
      key: [generation, value, source, recordId],
      recordKey: [generation, source, recordId],
    })),
  ]));
}

/**
 * Returns the exact key for the secondary `record` index used to delete all
 * derived rows for one record. Each inverted store must create that index on
 * `recordKey`; callers delete by IDBKeyRange.only(prefix) in the same
 * read-write transaction as canonical record replacement/deletion.
 */
export function getGenerationRecordIndexPrefix({ generationId, source, recordId } = {}) {
  return [
    requireNonEmptyString(generationId, 'generationId'),
    requireNonEmptyString(source, 'source'),
    requireNonEmptyString(recordId, 'recordId'),
  ];
}

export const GENERATION_INDEX_STORES = INDEX_FIELDS;
