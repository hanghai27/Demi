# Demi: audit and client-only knowledge architecture

Status: architecture proposal / client-only target  
Language: Vietnamese-first  
Scope: communication, general knowledge, and road safety  
Corpus target: more than 1,000,000 genuinely distinct and useful knowledge records

## 1. Non-negotiable architecture constraint

Demi must not use a backend.

That means:
- No application server, API server, cloud database, serverless function, or remote vector database.
- No server-side inference or server-side retrieval.
- The application remains a static React + Vite site.
- Knowledge ingestion, indexing, retrieval, learning, backup, and answer generation run on the user's device.
- Static hosting may distribute versioned data-pack files. Static files are not an API/backend. The app must also support importing data packs from local files for cục bộ use.

The previous PostgreSQL migration proposal is not part of the target architecture and is removed from this branch.

## 2. Important feasibility boundary

A million distinct records can be catalogued and searched client-side, but it is not responsible to promise that every browser/device can keep the entire corpus and all full-precision embeddings in memory or IndexedDB.

The design must distinguish:
1. The full corpus distributed as versioned, compressed static data packs.
2. The locally installed subset saved in IndexedDB.
3. The active search shard and candidate set loaded into memory.
4. Optional local vector data, stored compactly and loaded by category/shard.

IndexedDB quota is browser- and device-dependent. The app must estimate available storage, catch quota errors, show installation progress, and allow users to select or remove packs. A complete cục bộ copy of all packs is possible only on devices with enough storage. Never silently claim that all million records are installed.

## 3. Repository snapshot audited

At the audit point:
- 19 bundled Q&A entries, 6 suggested questions, and 4 legal-source metadata records.
- `demi-knowledge.json` is imported into the frontend bundle; the legacy traffic dataset remains in the repository as source material.
- `src/utils/chatbotEngine.js` combines Vietnamese normalization, stopword/token extraction, traffic-domain dimensions, similarity, matching, learning, and UI formatting.
- `src/utils/chatStorage.js` combines persistence, validation, import/export, backups, history, snapshots, and semantic duplicate detection.
- Current persistence uses IndexedDB for searchable knowledge and indexes, with localStorage retained for selected UI/history compatibility data; imports and backups have bounded file and record limits.
- Current lookup scans candidate arrays and performs repeated normalization, keyword extraction, domain checks, and Levenshtein scoring.
- Export duplicate reporting can perform repeated semantic comparisons and approach quadratic work on large imports.
- The existing workflow runs tests, typecheck, and build.
- The product combines retrieval-based knowledge with an optional browser LLM. The project does not train its own foundation model.

## 4. Target client-only architecture

### 4.1 Static knowledge-pack distribution

Organize the corpus into versioned packs, not one enormous JSON bundle:
- `manifest.json`: pack IDs, schema version, record counts, byte sizes, checksums, locale, categories, and compatibility.
- Packs split by top-level category and bounded size (for example 5k–20k records per pack; tune by benchmark).
- Separate metadata, text records, lexical indexes, and optional vector shards.
- Compress packs (Brotli/gzip where hosting supports it).
- Load only the manifest initially. Download/install packs on demand or by explicit user selection.
- Verify checksum and schema before committing an imported pack to IndexedDB.
- Support local file import so users can install packs without network access.

Static hosting such as GitHub Pages may serve immutable pack files. It does not execute search or store user data.

### 4.2 IndexedDB persistence

Use IndexedDB as the primary local store, not localStorage:
- Object stores for packs, entries, aliases, categories, source metadata, index metadata, user-learned entries, and revisions.
- Stable keys and compound indexes for locale/category/status/normalized question.
- Chunked writes in bounded transactions; avoid serializing and rewriting the entire corpus.
- Schema versioning and explicit migrations.
- Atomic pack installation: stage, validate, then mark active.
- Handle quota exceeded, blocked upgrades, unavailable storage, and transaction aborts.
- Keep localStorage only for tiny preferences and UI settings.

### 4.3 Search workers

Move heavy work into Web Workers:
- UI thread handles interaction only.
- Worker handles normalization, tokenization, lexical candidate retrieval, ranking, deduplication, and local vector search.
- Use request IDs and cancellation so stale searches do not block newer queries.
- Keep bounded caches; do not hydrate the full corpus into RAM.
- Use deterministic tie-breaking and explicit ambiguous/conflicting outcomes.

### 4.4 Hybrid retrieval

Search in stages:
1. Normalize Vietnamese text while preserving the original query.
2. Detect intent and likely domain (conversation, general knowledge, traffic safety, etc.).
3. Exact normalized question/alias lookup.
4. Indexed lexical retrieval using token/posting lists and category filters.
5. Semantic vector retrieval over a small relevant shard/candidate pool.
6. Combine lexical and semantic scores, then rerank with domain/scope constraints.
7. Check provenance, freshness, trust, and answer conflicts.
8. Return a grounded answer, a clarification request, or a transparent unknown response.

Vector search must be local. Query embeddings must be generated on-device by a locally available model, or the app must clearly fall back to lexical search. Do not silently call a hosted embedding API.

### 4.5 Vector storage and memory budget

Do not keep one million full-precision vectors in memory. For illustration, one million 384-dimensional float32 vectors alone occupy about 1.43 GiB before index overhead.

Instead:
- Generate embeddings during an cục bộ data-pack build step or through an explicitly local user-device process.
- Store quantized vectors (for example int8) in category/shard files.
- Use a compact approximate-nearest-neighbor index per shard, or a bounded exact scan over a small candidate pool.
- Load vector shards lazily and cache only a bounded number.
- Benchmark recall, cold-start time, download size, memory, and p95 query latency on low-end devices.
- Make vector search optional where the device cannot support it; lexical search remains functional.

### 4.6 Knowledge trust and provenance

Every record should include:
- Stable ID, kind, locale, category, title, content/question/answer fields.
- Aliases and tags, with no paraphrase-only record inflation.
- Status: draft, pending review, published, rejected, archived.
- Trust: user-provided, curated, or source-verified.
- Source references, publisher/author, retrieval/publication date, and license where applicable.
- Revision and update metadata.
- Applicable scope and expiry/review date for time-sensitive information.

User-taught knowledge can be used locally but must remain labeled user-provided. It must not be represented as verified fact. Conflicting records must be surfaced, not resolved by array order.

## 5. Real knowledge, not record-count inflation

The target is more than one million genuinely distinct, useful records. Acceptable records include:
- Distinct concepts, explanations, definitions, examples, procedures, and factual entries.
- Real dialogue situations with different intents, goals, tone, relationship, and conversational context.
- Different real-world traffic scenarios, applicable rules, road signs, safety procedures, and edge cases.
- Multiple perspectives or jurisdiction/time-specific variants only when the distinction materially changes the answer.

Not acceptable:
- Copying one answer into many IDs.
- Generating paraphrase-only duplicates to increase counts.
- Fabricating citations, laws, facts, or dialogue claims.
- Treating every sentence fragment as a separate knowledge record without standalone value.

Use normalized exact keys, content fingerprints, and candidate-based similarity checks to detect duplicates. Similarity is a review signal, not an automatic deletion rule: two records may look similar but differ in scope, date, jurisdiction, or important conditions.

## 6. Modular code structure

Refactor incrementally into focused modules, preserving compatibility tests:

- `src/core/text/normalizeVietnamese.js`: normalization and tokenization.
- `src/core/intent/detectIntent.js`: intent detection, independent of domain facts.
- `src/core/retrieval/lexicalSearch.js`: lexical index and candidate retrieval.
- `src/core/retrieval/rankCandidates.js`: ranking and confidence.
- `src/core/retrieval/vectorSearch.js`: local vector adapter with graceful fallback.
- `src/core/knowledge/schema.js`: schema validation and migrations.
- `src/core/knowledge/deduplicate.js`: exact fingerprints and candidate-based duplicate review.
- `src/storage/indexedDb.js`: IndexedDB connection and transactions.
- `src/storage/knowledgeRepository.js`: repository operations.
- `src/workers/search.worker.js`: off-main-thread search.
- `src/features/chat/`: UI orchestration and response presentation.

Traffic-specific legal rules must remain in an isolated domain policy module; they must not affect ordinary conversation or general knowledge ranking.

## 7. Migration phases

### Phase 0 — audit and client-only architecture
- Preserve current app behavior and data.
- Remove the rejected backend/PostgreSQL proposal.
- Define data-pack, IndexedDB, worker, and local-vector contracts.

### Phase 1 — characterize and separate logic
- Add generic tests for exact match, duplicate conflicts, negation, accent/punctuation variants, empty keyword extraction, unknown queries, and cross-domain isolation.
- Extract normalization, intent, ranking, domain policy, and formatting without changing behavior unexpectedly.

### Phase 2 — IndexedDB foundation
- Implement schema/version migrations, repositories, bounded transactions, quota handling, and tests using fake IndexedDB.
- Migrate existing local learning/custom data without deleting original backups.
- Keep localStorage for small settings only.

### Phase 3 — data-pack pipeline
- Create a local/cục bộ pack builder that validates schema, checks provenance/license metadata, fingerprints content, reports duplicates, chunks records, compresses, and writes checksums/manifests.
- Import packs atomically from local files or static hosting.
- Never put the full corpus into the Vite application bundle.

### Phase 4 — indexed search and workers
- Build lexical indexes incrementally.
- Move search and ranking into a Web Worker.
- Add local vector embeddings/indexes only after selecting a Vietnamese-capable local embedding model and measuring device requirements.
- Maintain lexical-only fallback.

### Phase 5 — knowledge expansion and quality
- Build communication, general knowledge, and road-safety packs from real, distinct, permitted sources.
- Add editorial review, provenance checks, freshness policy, and evaluation datasets.
- Do not claim a million records until the corpus is actually populated and quality-checked.

### Phase 6 — scale tests
- Test at 10k, 100k, and 1m+ distinct records.
- Measure installation size/time, IndexedDB footprint, quota failures, memory, cold-start, p50/p95/p99 query latency, vector recall, and worker responsiveness.
- Test low-memory mobile devices as well as desktop.
- Verify full cục bộ operation after packs are installed.

## 8. Definition of done

- No backend, API, cloud database, serverless function, hosted inference, or remote vector service.
- App bundle does not include the complete corpus.
- Data packs are versioned, checksummed, compressed, and selectively installable.
- IndexedDB stores installed records and indexes; localStorage stores only small preferences.
- Search runs in Web Workers and never loads the entire corpus into memory.
- Local vector search works without network access when its model and shards are installed; otherwise lexical fallback is explicit.
- More than one million distinct, useful, non-duplicated records are actually present before claiming the corpus target achieved.
- Import/export, backup, migrations, quota failures, and recovery are tested.
- Unit, integration, UI, cục bộ, performance, and regression suites pass.

## 9. Explicit non-goals

- No backend of any kind.
- No fake or duplicated content to inflate record counts.
- No dependency on an online AI or embedding API.
- No claim that IndexedDB quota is unlimited or uniform across browsers.
- No destructive migration of existing user knowledge.
