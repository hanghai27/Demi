import {
  getKnowledgeMetadata,
  getKnowledgePage,
  getKnowledgeRecordsByIds,
  putKnowledgeRecords,
  setKnowledgeMetadata,
} from './knowledgeDatabase.js';

export function createInitializationGate() {
  let initializationPromise;
  return (initialize) => {
    if (initializationPromise) return initializationPromise;
    initializationPromise = initialize().finally(() => {
      initializationPromise = undefined;
    });
    return initializationPromise;
  };
}

export async function migrateLegacyKnowledgeRecords({
  migrationKey,
  source,
  loadEntries,
  metadata = {},
}) {
  const migration = await getKnowledgeMetadata(migrationKey);
  if (migration?.completed) return;

  const entries = loadEntries();
  const existing = entries.length
    ? await getKnowledgeRecordsByIds(
      entries.map((entry) => entry.id),
      { source },
    )
    : [];
  const existingIds = new Set(existing.map((entry) => entry.id));
  const missingEntries = entries.filter((entry) => !existingIds.has(entry.id));

  if (missingEntries.length > 0) {
    await putKnowledgeRecords(missingEntries, { source });
  }

  await setKnowledgeMetadata(migrationKey, {
    completed: true,
    imported: missingEntries.length,
    completedAt: new Date().toISOString(),
    ...metadata,
  });
}

export async function getAllKnowledgeRecords(source, pageSize) {
  const records = [];
  let afterId = null;

  while (true) {
    const page = await getKnowledgePage({
      source,
      afterId,
      limit: pageSize,
    });
    records.push(...page.records);
    if (!page.hasMore) return records;
    afterId = page.nextCursor;
  }
}
