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
export function getGenerationRecordIndexKey({ generationId, source, recordId } = {}) {
  return [
    requireNonEmptyString(generationId, 'generationId'),
    requireNonEmptyString(source, 'source'),
    requireNonEmptyString(recordId, 'recordId'),
  ];
}

export const GENERATION_INDEX_STORES = INDEX_FIELDS;


// Physical schema for the generation adapter. This is intentionally additive:
// callers must opt into it from a future versionchange migration. v13 runtime
// readers, writers, and restore transactions remain authoritative until parity
// and Chromium recovery tests pass.
export const GENERATION_STORE_NAMES = Object.freeze({
  manifests: 'knowledgeGenerations',
  records: 'knowledgeByGeneration',
  tokens: 'knowledgeTokenLookup',
  aliases: 'knowledgeAliasLookup',
  vectors: 'knowledgeVectorLookup',
  pretrainedVectors: 'knowledgePretrainedVectorLookup',
  versions: 'knowledgeVersionsByGeneration',
  reviews: 'knowledgeReviewsByGeneration',
});

const GENERATION_STORE_DEFINITIONS = Object.freeze([
  {
    name: GENERATION_STORE_NAMES.manifests,
    keyPath: 'generationId',
    indexes: [
      ['state', 'state'],
      ['parentGenerationId', 'parentGenerationId'],
      ['createdAt', 'createdAt'],
    ],
  },
  {
    name: GENERATION_STORE_NAMES.records,
    keyPath: ['generationId', 'source', 'id'],
    indexes: [
      ['generationSource', ['generationId', 'source']],
      ['generationQuestionSource', ['generationId', 'normalizedQuestion', 'source']],
      ['generationCategorySource', ['generationId', 'categoryId', 'source']],
      ['generationPackSource', ['generationId', 'packId', 'source']],
      ['generationStatusSource', ['generationId', 'status', 'source']],
    ],
  },
  ...[
    [GENERATION_STORE_NAMES.tokens, 'token'],
    [GENERATION_STORE_NAMES.aliases, 'alias'],
    [GENERATION_STORE_NAMES.vectors, 'vectorKey'],
    [GENERATION_STORE_NAMES.pretrainedVectors, 'pretrainedVectorKey'],
  ].map(([name, valueField]) => ({
    name,
    keyPath: ['generationId', 'value', 'source', 'recordId'],
    indexes: [['record', 'recordKey']],
    valueField,
  })),
  {
    name: GENERATION_STORE_NAMES.versions,
    keyPath: ['generationId', 'source', 'recordId', 'versionId'],
    indexes: [
      ['generationRecord', ['generationId', 'source', 'recordId']],
      ['generationSource', ['generationId', 'source']],
    ],
  },
  {
    name: GENERATION_STORE_NAMES.reviews,
    keyPath: ['generationId', 'proposalId'],
    indexes: [
      ['generationStatus', ['generationId', 'status']],
      ['generationSourceRecord', ['generationId', 'source', 'recordId']],
    ],
  },
]);

/**
 * Creates the physical stores and indexes for a future additive schema
 * migration. Must only be called from an IndexedDB versionchange transaction.
 * Existing stores are reused so a migration can safely resume after a version
 * bump that created only part of the planned schema.
 */
export function createGenerationStores({ database, transaction } = {}) {
  if (!database?.objectStoreNames || typeof database.createObjectStore !== 'function') {
    throw new TypeError('database must be an IndexedDB database.');
  }
  if (!transaction || typeof transaction.objectStore !== 'function') {
    throw new TypeError('transaction must be the active versionchange transaction.');
  }

  for (const definition of GENERATION_STORE_DEFINITIONS) {
    const store = database.objectStoreNames.contains(definition.name)
      ? transaction.objectStore(definition.name)
      : database.createObjectStore(definition.name, { keyPath: definition.keyPath });

    if (JSON.stringify(store.keyPath) !== JSON.stringify(definition.keyPath)) {
      throw new Error(`Generation store "${definition.name}" has an incompatible keyPath.`);
    }

    for (const [indexName, keyPath] of definition.indexes) {
      if (!store.indexNames.contains(indexName)) {
        store.createIndex(indexName, keyPath, { unique: false });
      }
    }
  }

  return Object.values(GENERATION_STORE_NAMES);
}
