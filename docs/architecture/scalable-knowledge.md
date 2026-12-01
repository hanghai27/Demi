# Demi: audit and scalable knowledge architecture

Status: architecture proposal / phase 0  
Target: Vietnamese-first communication and general knowledge  
Scale objective: support a corpus of more than 1,000,000 genuinely distinct, useful knowledge records without loading the entire corpus into the browser. The target is real knowledge, not duplicated or synthetic filler.

## 1. Executive decision

The current application is a static React + Vite site deployed to GitHub Pages. It is an offline Q&A lookup tool, not a trained language model and not a server-backed knowledge platform.

A million-record target cannot be delivered safely by increasing the current localStorage limits or importing a larger JSON file. The browser currently downloads a bundled JSON corpus and evaluates the full entry list in JavaScript. The application has no API server, database, authentication, or server-side search index.

Recommended target architecture:

- Frontend: keep React + Vite; use it as a client only.
- API: a separately deployed Node.js service with schema validation, authentication, rate limiting, search orchestration, and audit logging.
- Primary store: PostgreSQL.
- Search: PostgreSQL exact-match B-tree index, full-text GIN index, and pg_trgm GIN index. Add vector retrieval only after a representative benchmark proves it is needed.
- Browser storage: retain IndexedDB only for bounded offline cache and drafts. Do not use localStorage as the corpus database.
- Ingestion: batch import into staging, validate, deduplicate, review, then publish transactionally.
- Quality: every answer has provenance, status, locale, category, and revision history. User-provided content must never be presented as externally verified.

GitHub Pages cannot host the API or PostgreSQL. A backend hosting and database environment must be provisioned before the million-record capability can be considered implemented. The SQL migration in this directory is the initial database design, not a deployed database.

## 2. Repository snapshot audited

At the audit point:

- 19 bundled Q&A entries.
- 6 suggested questions.
- 4 legal-source metadata records.
- No generic category field on bundled Q&A entries.
- The app imports `trafficSafetyData.json` directly into the frontend bundle.
- The app's README describes local/offline behavior and explicitly says no backend is used.
- Learning and custom knowledge are stored in localStorage.
- `src/utils/chatbotEngine.js` combines Vietnamese normalization, stopword/token extraction, domain dimensions, similarity, matching, learning, and UI formatting helpers.
- `src/utils/chatStorage.js` combines persistence, validation, import/export, backups, history, snapshots, and semantic duplicate detection.
- The existing GitHub Actions workflow runs tests, typecheck, and build before deployment. The latest main-branch run inspected during this audit completed all three steps successfully.

## 3. Findings and risks

### Critical: storage and delivery architecture

The browser storage limits are currently explicit:

- `KNOWLEDGE_LIMITS.maxFileEntries = 1000`
- `KNOWLEDGE_LIMITS.maxCustomEntries = 500`
- `MAX_LEARNED_ENTRIES = 1000`
- `MAX_IMPORT_SIZE_BYTES = 32 MB`

These limits and synchronous localStorage access are not a million-record architecture. localStorage also serializes whole arrays and blocks the main thread.

### Critical: retrieval complexity

`findBestAnswer()` scans the entries array for exact candidates and scans it again for fuzzy scoring. The fuzzy path repeatedly normalizes phrases, extracts keywords, derives dimensions, and calculates Levenshtein distance. Its cost grows with the full corpus and candidate phrase count. This must be replaced by indexed server-side candidate retrieval before large-scale ingestion.

### Critical: duplicate detection complexity

`createKnowledgeExportReport()` calls semantic duplicate detection against an expanding set of existing and newly added entries. This can approach quadratic work as the import grows. Large imports must use normalized exact keys and database-assisted candidate retrieval (GIN/trigram) rather than all-pairs comparisons.

### High: domain coupling

The current matching engine includes vehicle, traffic action, legal condition, penalty, and year heuristics. These rules are useful for the legacy traffic domain but must not be applied globally to communication or general knowledge. Domain-specific constraints belong in isolated intent/domain policies.

### High: exact-match ambiguity

The exact-match path returns the first matching record. If duplicate normalized questions have different answers, the result depends on input order instead of surfacing a conflict. The future retrieval service must aggregate exact matches and return an ambiguity/review outcome when authoritative answers conflict.

### High: schema coupling

The current import validator requires `suggestedQuestions`, `legalSources`, and `qaData`, and requires non-empty keywords on bundled/custom entries. This is specific to the traffic dataset and is not a suitable generic knowledge schema. A question must remain valid even when keyword extraction returns an empty list.

### High: provenance and trust

The current learning command marks user-taught records as approved for retrieval. The UI does distinguish user learning in some places, but the data model does not provide a complete, enforceable trust/provenance policy. The new model separates publication status from trust/provenance.

### Medium: module responsibilities

The engine and storage modules have too many unrelated responsibilities. Refactor into small modules with explicit input/output contracts; avoid a large rewrite that changes all behavior at once.

## 4. Target knowledge record

Each record should be independently valid and versioned. Suggested fields:

- `id`: stable UUID.
- `kind`: faq, fact, guide, or dialogue.
- `locale`: BCP-47 locale such as `vi` or `en`.
- `category_id`: hierarchical category.
- `title`: short human-readable title.
- `question`: optional canonical question for FAQ/dialogue records.
- `answer`: optional direct answer.
- `content`: optional longer fact/guide content.
- `aliases`: alternate phrasings, not fabricated facts.
- `tags`: controlled or reviewed tags.
- `status`: draft, pending_review, published, rejected, archived.
- `trust_level`: user_provided, curated, source_verified.
- `sources`: zero or more source references with publisher, URL, retrieval date, and license.
- `revision`: monotonically increasing revision number.
- `created_at`, `updated_at`, `created_by`, `updated_by`.

A user-provided record can be useful in the user's private workspace, but it must retain `trust_level=user_provided`. Publication and verification are separate decisions.

## 5. Retrieval pipeline

1. Validate and normalize the incoming message. Preserve the original text for display and audit.
2. Detect message type and intent (greeting, thanks, small talk, question, command, multi-part request, unsafe request, unknown).
3. Apply domain-specific policy only after a domain has been identified.
4. Retrieve candidates in stages:
   - exact normalized question/alias match;
   - PostgreSQL full-text candidates;
   - trigram candidates for spelling and phrasing variation;
   - optional vector candidates, only if benchmarked and available.
5. Apply category, locale, publication, trust, and safety filters.
6. Rank candidates with explainable features. Do not let one high lexical score override a hard scope conflict.
7. Resolve duplicate/conflicting answers. If multiple published records conflict, ask for clarification or return a controlled uncertainty response.
8. Return answer plus provenance and confidence metadata. Do not invent a source or claim verification when none exists.
9. Record anonymous/consented quality signals and unknown queries without storing unnecessary personal data.

The retrieval service should return structured statuses such as `matched`, `ambiguous`, `unknown`, and `needs_clarification`; UI text must not be embedded in the ranking module.

## 6. Database and indexing

The accompanying PostgreSQL migration creates:

- hierarchical categories;
- source registry;
- knowledge entries;
- many-to-many entry/source citations;
- immutable revision snapshots;
- exact normalized-question index;
- full-text GIN index;
- trigram GIN index;
- category/status/locale filters.

Do not partition preemptively. One million records is within a normal PostgreSQL workload when the schema, indexes, query plans, and connection pool are designed and measured correctly. Benchmark with realistic Vietnamese queries and realistic record sizes.

Use keyset pagination for management screens. Do not return the entire corpus to the browser. Batch imports should use bounded chunks and transactional staging.

## 7. Migration plan

### Phase 0 — audit and contract (this document)

- Record current behavior and hard limits.
- Define the generic schema and target retrieval contract.
- Preserve the existing traffic corpus as legacy data; do not silently delete or reinterpret it.

### Phase 1 — test characterization and domain separation

- Add tests for exact match, duplicate conflict, negation, punctuation, accents, empty keyword extraction, malformed records, and unknown fallback.
- Separate normalization/tokenization, intent detection, ranking, domain policy, and response formatting.
- Keep current behavior behind compatibility tests while replacing internal implementation.

### Phase 2 — backend foundation

- Deploy API and PostgreSQL outside GitHub Pages.
- Apply the migration.
- Add authentication/authorization, request validation, rate limits, audit logs, health checks, and secrets management.
- Add API contract tests and migration tests.

### Phase 3 — ingestion and migration

- Import the existing 19 Q&A records as a legacy category with their existing provenance.
- Add generic communication and general-knowledge datasets only from reviewed sources or clearly labeled authored content.
- Use staging, duplicate reports, review queues, and rollback.
- The corpus may exceed one million records when those records contain genuinely distinct, useful knowledge. Do not inflate the count with duplicated questions, paraphrase-only variants, synthetic filler, or fabricated facts. Each record must add a distinct fact, explanation, dialogue pattern, procedure, or useful contextual case.

### Phase 4 — indexed retrieval

- Route chat queries to the API.
- Use exact, full-text, and trigram indexes.
- Add embeddings only after recall/latency evaluation.
- Add observability for latency, empty-result rate, conflict rate, and answer feedback.

### Phase 5 — scale and quality gates

- Load-test at 10k, 100k, and 1m records.
- Test concurrent readers and batch writers.
- Measure p50/p95/p99 latency, memory, index size, import throughput, and query plans.
- Run regression tests against a curated Vietnamese evaluation set.
- Require zero cross-domain leakage in the evaluation set and explicit uncertainty for unsupported queries.

## 8. Definition of done

The target of more than one million genuinely distinct knowledge records is not complete until all of the following are true:

- Data is stored in PostgreSQL and not shipped in the frontend bundle.
- The browser never downloads the full corpus.
- Search uses database indexes and keyset pagination.
- Ingestion is chunked, validated, deduplicated, reviewable, and rollback-safe.
- Every published record has a category, locale, status, trust level, and revision.
- Answers preserve source/provenance metadata.
- Exact duplicate conflicts are surfaced, not resolved by array order.
- CI runs unit, integration, migration, type, and build checks.
- Load tests demonstrate the agreed latency and concurrency targets on the actual deployment tier.

## 9. Explicit non-goals for this phase

- Do not generate synthetic filler or duplicate records merely to reach one million; build the corpus from distinct, useful, reviewable knowledge.
- Do not silently approve user-provided facts as source-verified.
- Do not add vector search before a measured need and a model/embedding decision.
- Do not remove the existing traffic knowledge or backup data.
- Do not claim million-record support based only on a larger JSON/localStorage limit.
