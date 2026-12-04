# ADR-0001: Generation-based atomic knowledge restore

- Status: Proposed; not enabled in production
- Date: 2026-12-04
- Applies to: IndexedDB knowledge storage and streaming backup restore

## Context

The current `commitStagedKnowledgeRestore` clears active knowledge and replays staged
records in one read-write transaction. This preserves atomic visibility and rollback,
but a restore of one million records has been reported at approximately 14m45s.
The transaction also performs per-record cursor deletes and writes, so it is not safe
to claim that a smaller batch size alone solves the bottleneck.

The production database is currently schema version 13. Existing readers and writers
use the `knowledge` object store and its source/search indexes.

## Decision

Do not replace the current commit path until a generation implementation passes
side-by-side browser benchmarks and recovery tests. The target design is:

1. Add a generation-record store with compound key
   `[generationId, source, id]` and indexes that preserve the existing query shapes:
   `[generationId, source]`, `[generationId, normalizedQuestion]`, tokens,
   aliases, vector keys, category, pack, and status.
2. Store a single active-generation pointer in metadata. Every read obtains the
   pointer and scopes its query to that generation. Every write targets the active
   generation; migration must prevent writes from being lost while copying v13 data.
3. Stream backup records into a new, inactive generation in bounded transactions.
   Keep the current generation readable throughout staging.
4. Validate record counts, unique keys, source counts, history references, and
   checksums before activation.
5. Activate by updating only the active-generation pointer in a short IndexedDB
   read-write transaction. The pointer update is the linearization point.
6. Retain the previous generation until post-switch health checks pass and all
   supported tabs have observed the new pointer. Rollback is another pointer update.
7. Delete old generations asynchronously in bounded cursor batches, never in the
   activation transaction.

## Migration and concurrency requirements

- Introduce a schema migration that keeps v13 data available until the new generation
  is fully copied and verified. Do not make the versionchange transaction perform a
  million-record copy.
- During migration, serialize or dual-write all mutations so the copied generation
  cannot silently become stale.
- Broadcast active-generation changes across tabs and invalidate cached pointers.
- Reads must use one generation snapshot for the entire operation; never mix pages
  from two generations.
- History stores (versions and reviews) must be generation-scoped or carry an explicit
  generation reference so restore and rollback remain consistent.
- Quota failures must leave the old active generation untouched. Report required and
  available storage when estimates are available; estimates are advisory only.

## Benchmark protocol

Run the current atomic implementation and the candidate implementation in the same
Chromium version, browser profile, storage quota, machine, and synthetic dataset.
Use one million records and repeat each run at least three times after one warm-up.
Record median and p95 for:

- staging duration and commit/switch duration;
- total restore wall time and records per second;
- peak JS heap and browser storage usage;
- transaction count and maximum transaction duration;
- time to first successful read after activation;
- rollback duration and data-integrity result.

The current browser benchmark can measure the existing implementation with
`DEMI_BENCHMARK_BACKUP=1`. Preserve its JSON artifact as the baseline before
implementing the candidate. Compare candidate and baseline from the same browser
environment; do not compare Node/fake-indexeddb numbers with Chromium results.

## Required acceptance tests

- Existing generation remains readable while a new generation is staged.
- Corrupt checksum, duplicate keys, invalid history, or incomplete manifest never
  changes the active pointer.
- Quota error, transaction abort, browser close during staging, and tab termination
  leave the previous generation active.
- Failure immediately before and after pointer activation is recoverable.
- Explicit rollback restores the exact prior record and history counts.
- Two tabs writing while restore is staged cannot lose acknowledged writes.
- Cleanup never deletes the active generation or the retained rollback generation.
- A million-record restore has identical logical output to the current implementation.

## Rollout

Ship the schema and dual-read/dual-write migration behind an internal feature flag.
Collect baseline and candidate reports first. Enable generation activation only after
all acceptance tests pass. Keep the existing atomic restore path as a fallback for
at least one release cycle. No performance claim is valid until the report is attached
to the exact commit under test.
## Verified implementation inventory (2026-12-04)

The branch inventory confirms that this is a storage-wide migration, not a
restore-only optimization:

- `knowledge` is schema-v13 with key path `[source, id]`. The current indexes
  include `source`, `normalizedQuestionSource`, `normalizedAliases`, `tokens`,
  `sourceTokenIds`, `vectorKeys`, `pretrainedVectorKeys`, `categoryId`,
  `packId`, and `status`. A generation store must recreate every index used
  by search, pagination, filtering, and pack operations.
- `knowledgeDatabase.js` owns the direct record access paths:
  `putKnowledgeRecords`, `putKnowledgeRecord`, `getKnowledgeRecordsByIds`,
  `replaceKnowledgeSource`, `replaceKnowledgePack`, `removeKnowledgePack`,
  `deleteKnowledgeRecord`, review acceptance, pretrained-vector rebuild/clear,
  hybrid/vector search, candidate search, page/list/count APIs, and database
  deletion. All must share one generation-aware transaction helper; changing
  only backup restore would leave reads and writes inconsistent.
- Search and UI paths use indexed `getAll`, `count`, and cursors. In particular,
  source-token pagination and source/pack cursors must bind the generation in
  their key ranges. A page cursor must carry or be scoped to the generation
  snapshot so a page sequence cannot cross an activation.
- `repositories.js` exposes paged reads and writes but also materializes complete
  custom/learned lists through `getAllCustomKnowledge` and
  `getAllLearnedKnowledge`. Those consumers must be checked before claiming
  end-to-end streaming behavior.
- Restore currently commits across `knowledge`, `knowledgeVersions`,
  `knowledgeReviews`, `restoreStaging`, and `metadata` in one transaction.
  It verifies the staged count, merges history/review records, clears selected
  sources, writes replacement records, and removes staging rows. Generation
  activation must preserve the current replaceSources semantics and history
  merge/retention behavior; moving only knowledge rows would be incorrect.
- Version records use key path `[source, recordId, versionId]`; review records
  use `proposalId`. They are currently global rather than generation-scoped.
  Their relationship to a generation must be explicitly designed before a
  pointer swap can safely represent a complete knowledge snapshot.
- Legacy migration currently writes directly to the active v13 `knowledge`
  store through repository APIs. A new migration must coordinate this import
  and every mutation path with the generation copy (serialized writes or
  verified dual-write), rather than copying a moving target.

### Implementation gate

No generation store, active pointer, or changed restore behavior is implemented
by this inventory commit. The next implementation unit should first introduce
a generation-aware database access layer with parity tests for the APIs above,
while leaving v13 reads and the existing atomic restore path intact. Only after
that parity layer passes should restore staging target an inactive generation.
