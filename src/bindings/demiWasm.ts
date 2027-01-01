/**
 * Stable TypeScript contract for the generated wasm-pack web target.
 * Generated glue is intentionally not checked in; run:
 *   wasm-pack build --manifest-path Cargo.toml --target web --out-dir public/wasm
 *
 * The TypeScript adapter remains the fallback until parity and browser gates pass.
 */
import {
  installWasmBackupReconcileEngine,
  installWasmStorageOpsEngine,
  installWasmTextNormalizer,
} from '../utils/coreUtils.ts';
import { installWasmSimilarityEngine } from '../engines/engines.ts';
import { installWasmEmbeddingEngine } from '../engines/engines.ts';
import { installWasmLearningEngine } from '../engines/engines.ts';

export interface DemiWasmModule {
  wasm_api_version(): string;
  normalize_text(input: string): string;
  normalize_search_text(input: string): string;
  lexical_jaccard(left: string, right: string): number;
  rank_lexical_candidates(recordsJson: string, queryTokensJson: string, normalizedQuery: string, source: string | null, maxCandidates: number): string;

  // Engine ports (optional until the matching Rust exports are verified).
  extract_keywords?(input: string): string[];
  normalize_record_keywords?(
    keywordSourcesJson: string,
    fallbackText: string,
    maxItems: number,
    maxLength: number,
    truncateLong: boolean,
  ): string;
  are_questions_equivalent?(left: string | null, right: string | null): boolean;
  compute_text_diff?(beforeText: string, afterText: string): string;
  calculate_levenshtein?(left: string, right: string): number;
  calculate_similarity?(left: string, right: string): number;
  calculate_character_similarity?(left: string, right: string, size: number): number;
  extract_character_ngrams?(input: string, size: number): string;
  find_best_answer?(
    question: string,
    entriesJson: string,
    highThreshold: number,
    mediumThreshold: number,
  ): string;
  embed_text_offline?(input: string, dimensions: number): Float32Array;
  cosine_similarity?(left: Float32Array | number[], right: Float32Array | number[]): number;
  select_top_vector_keys?(vector: Float32Array | number[], count: number): string;
  get_offline_vector_keys?(input: string, count: number): string;
  quantize_pretrained_embedding?(vector: Float32Array | number[]): Int8Array;
  pretrained_embedding_keys?(vector: Float32Array | number[], count: number): string;
  cosine_quantized_embedding?(left: Int8Array | number[], right: Float32Array | number[]): number;
  parse_learn_command?(payload: string): string;
  find_near_duplicate_knowledge?(
    question: string,
    candidatesJson: string,
    excludeId: string | null,
    threshold: number,
  ): string;
  learn_from_command?(
    payload: string,
    existingJson: string,
    newIdReview: string,
    newIdFresh: string,
    now: string,
  ): string;

  // Vietnamese NLP, Query Expansion, 3-Tier evaluation & Rust DEMF v2 index.
  fold_vietnamese_text?(value: string): string;
  tokenize_demf_text?(value: string): string[];
  extract_document_identifiers?(value: string): string[];
  compute_query_coverage?(
    query: string,
    question: string,
    answer: string,
    keywordsJson: string,
  ): number;
  is_social_greeting_or_filler?(text: string): boolean;
  expand_conversational_query?(
    currentQuery: string,
    messagesJson: string,
    excludeIdsJson: string,
  ): string;
  evaluate_answer_tier?(inputJson: string): string;
  sha256_hex?(input: string): string;
  compute_record_fingerprint?(question: string, answer: string): string;
  next_backup_chain_hash?(prevChain: string, chunkIndex: number, chunkChecksum: string): string;
  semantic_duplicate?(leftJson: string, rightJson: string, threshold: number): boolean;
  create_knowledge_export_report?(
    baseDataJson: string,
    learnedEntriesJson: string,
    threshold: number,
  ): string;
  parse_backup_ndjson_line?(rawLine: string): string;
  validate_stream_backup_header?(headerJson: string): string;
  verify_backup_chunk_line?(
    itemJson: string,
    recordsPayloadJson: string,
    expectedChunkIndex: number,
    prevChain: string,
    headerVersion: number,
    allowedSourcesJson: string,
  ): string;
  validate_backup_ndjson?(ndjson: string, allowedSourcesJson: string): string;
  query_knowledge_page?(recordsJson: string, queryJson: string): string;
  prepare_write_batches?(recordsJson: string, source: string, batchSize: number): string;
  compute_generation_chain_checksum?(pagePayloadsJson: string): string;
  validate_generation_transition?(
    fromStatus: string,
    toStatus: string,
    checksum: string | null,
  ): boolean;
  validate_restore_stage_transition?(fromStatus: string, toStatus: string): boolean;
  summarize_knowledge_corpus?(recordsJson: string): string;
  DemiHnswIndex?: DemiHnswIndexConstructor;
  DemiFlatIndex?: DemiWasmFlatIndexConstructor;
}

export interface DemiHnswIndexHandle {
  free(): void;
  readonly size: number;
  readonly memory_usage_bytes: number;
  add(key: number, vector: Float32Array): void;
  remove(key: number): boolean;
  search_keys(query: Float32Array, wanted: number): Uint32Array;
}

export interface DemiHnswIndexConstructor {
  new (dimensions: number): DemiHnswIndexHandle;
}

export interface DemiWasmFlatIndexHandle {
  free(): void;
  readonly dimensions: number;
  readonly generation_id: string | undefined;
  readonly count: number;
  readonly slot_count: number;
  readonly slot_capacity: number;
  readonly utf8_used_bytes: number;
  readonly total_tokens: number;
  readonly avg_doc_len: number;
  meta_table_ptr(): number;
  meta_table_len(): number;
  utf8_blob_ptr(): number;
  utf8_blob_len(): number;
  vector_matrix_ptr(): number;
  vector_matrix_len(): number;
  clear(generationId?: string | null): void;
  compact(): void;
  has_record(source: string, id: string): boolean;
  get_token_count_for_slot(slot: number): number;
  delete_record(source: string, id: string): boolean;
  upsert_record_json(recordJson: string): number;
  bulk_load_begin(generationId: string, reserveSlots: number): void;
  bulk_load_json_chunk(recordsJson: string): number;
  decode_slot_json(slot: number): string | undefined;
  get_memory_stats_json(): string;
  search_top_k_text_json(
    query: string,
    source: string | null | undefined,
    limit: number,
    minScore: number,
    approvedOnly: boolean,
  ): string;
  search_top_k_vector_json(
    queryVec: Float32Array,
    source: string | null | undefined,
    limit: number,
    minScore: number,
    approvedOnly: boolean,
  ): string;
  rerank_candidates_json(
    generationId: string,
    query: string,
    candidatesJson: string,
    source: string | null | undefined,
    limit: number,
    minScore: number,
  ): string;
  df_get(term: string): number;
  folded_df_get(term: string): number;
  identifier_slots(ident: string): Uint32Array;
  folded_token_slots(term: string): Uint32Array;
}

export interface DemiWasmFlatIndexConstructor {
  new (
    dimensions: number,
    initialSlotCapacity: number,
    initialBlobCapacity: number,
  ): DemiWasmFlatIndexHandle;
}

export interface DemiWasmInitOptions {
  module_or_path?: URL | RequestInfo | WebAssembly.Module | ArrayBuffer | ArrayBufferView;
}

export type DemiWasmInitializer = (options?: DemiWasmInitOptions) => Promise<unknown>;

export interface DemiWasmPackage {
  default: DemiWasmInitializer;
  wasm_api_version: DemiWasmModule["wasm_api_version"];
  normalize_text: DemiWasmModule["normalize_text"];
  normalize_search_text: DemiWasmModule["normalize_search_text"];
  lexical_jaccard: DemiWasmModule["lexical_jaccard"];
  rank_lexical_candidates: DemiWasmModule["rank_lexical_candidates"];
}

export function assertDemiWasmModule(
  value: Partial<DemiWasmModule>,
): asserts value is DemiWasmModule {
  if (
    typeof value.wasm_api_version !== "function" ||
    typeof value.normalize_text !== "function" ||
    typeof value.normalize_search_text !== "function" ||
    typeof value.lexical_jaccard !== "function" ||
    typeof value.rank_lexical_candidates !== "function"
  ) {
    throw new TypeError("Incompatible Demi WASM module: required exports are missing.");
  }
}

let loadPromise: Promise<DemiWasmModule | null> | null = null;
let wasmMemory: WebAssembly.Memory | null = null;

export function getDemiWasmMemory(): WebAssembly.Memory | null {
  return wasmMemory;
}

/**
 * Loads the wasm-pack output copied from public/wasm by the build pipeline.
 * The caller receives null when the package is absent or cannot initialize;
 * the application then keeps using its tested JavaScript fallback.
 */
export function loadDemiWasm(): Promise<DemiWasmModule | null> {
  if (!loadPromise) {
    loadPromise = (async () => {
      if (typeof WebAssembly !== 'object' || typeof WebAssembly.instantiate !== 'function') {
        if (typeof document !== 'undefined') {
          document.documentElement.dataset.demiWasm = 'fallback';
        }
        console.warn('Demi: Trình duyệt không hỗ trợ WebAssembly; dùng bộ xử lý TypeScript dự phòng.');
        return null;
      }
      try {
        const isNodeRuntime = Boolean(
          (globalThis as { process?: { versions?: { node?: string } } }).process?.versions?.node,
        );
        const wasmBaseUrl = `${import.meta.env.BASE_URL}wasm/`;
        let generated: DemiWasmPackage;
        let initOptions: DemiWasmInitOptions;

        if (isNodeRuntime) {
          try {
            const localModuleUrl = '../../public/wasm/demi_wasm.js';
            generated = await import(/* @vite-ignore */ localModuleUrl) as DemiWasmPackage;
            const fsModuleName = 'node:fs/promises';
            const fsPromises = await import(/* @vite-ignore */ fsModuleName) as {
              readFile(path: URL): Promise<Uint8Array>;
            };
            const localWasmPath = '../../public/wasm/demi_wasm_bg.wasm';
            const wasmBytes = await fsPromises.readFile(new URL(localWasmPath, import.meta.url));
            initOptions = { module_or_path: wasmBytes };
          } catch {
            generated = await import(
              /* @vite-ignore */ `${wasmBaseUrl}demi_wasm.js`
            ) as DemiWasmPackage;
            initOptions = { module_or_path: `${wasmBaseUrl}demi_wasm_bg.wasm` };
          }
        } else {
          generated = await import(
            /* @vite-ignore */ `${wasmBaseUrl}demi_wasm.js`
          ) as DemiWasmPackage;
          initOptions = { module_or_path: `${wasmBaseUrl}demi_wasm_bg.wasm` };
        }

        const initOutput = await generated.default(initOptions);
        if (
          initOutput &&
          typeof initOutput === 'object' &&
          'memory' in initOutput &&
          initOutput.memory instanceof WebAssembly.Memory
        ) {
          wasmMemory = initOutput.memory;
        }
        assertDemiWasmModule(generated);
        if (typeof document !== 'undefined') {
          document.documentElement.dataset.demiWasm = 'ready';
        }
        return generated;
      } catch (error) {
        wasmMemory = null;
        if (typeof document !== 'undefined') {
          document.documentElement.dataset.demiWasm = 'fallback';
        }
        console.warn('Demi: Rust/WASM chưa khả dụng; dùng bộ xử lý JavaScript an toàn.', error);
        return null;
      }
    })();
  }

  return loadPromise;
}


// ---- Engine wiring (merged from installWasmEngines.ts) ----

export function installWasmEngines(wasm: DemiWasmModule | null): void {
  installWasmTextNormalizer(
    wasm
      ? {
          normalizeText: (value: string) => wasm.normalize_text(value),
          normalizeSearchText: (value: string) => wasm.normalize_search_text(value),
          rankLexicalCandidates: wasm.rank_lexical_candidates
            ? (
                recordsJson: string,
                queryTokensJson: string,
                normalizedQuery: string,
                source: string | null,
                maxCandidates: number,
              ) =>
                wasm.rank_lexical_candidates(
                  recordsJson,
                  queryTokensJson,
                  normalizedQuery,
                  source,
                  maxCandidates,
                )
            : undefined,
          extractKeywords: wasm.extract_keywords
            ? (value: string) => wasm.extract_keywords!(value)
            : undefined,
          normalizeRecordKeywords: wasm.normalize_record_keywords
            ? (
                keywordSourcesJson: string,
                fallbackText: string,
                maxItems: number,
                maxLength: number,
                truncateLong: boolean,
              ) =>
                wasm.normalize_record_keywords!(
                  keywordSourcesJson,
                  fallbackText,
                  maxItems,
                  maxLength,
                  truncateLong,
                )
            : undefined,
          areQuestionsEquivalent: wasm.are_questions_equivalent
            ? (left: string | null, right: string | null) =>
                wasm.are_questions_equivalent!(left, right)
            : undefined,
          computeTextDiff: wasm.compute_text_diff
            ? (beforeText: string, afterText: string) =>
                wasm.compute_text_diff!(beforeText, afterText)
            : undefined,
          foldVietnameseText: wasm.fold_vietnamese_text
            ? (value: string) => wasm.fold_vietnamese_text!(value)
            : undefined,
          tokenizeDemfText: wasm.tokenize_demf_text
            ? (value: string) => wasm.tokenize_demf_text!(value)
            : undefined,
          extractDocumentIdentifiers: wasm.extract_document_identifiers
            ? (value: string) => wasm.extract_document_identifiers!(value)
            : undefined,
          computeQueryCoverage: wasm.compute_query_coverage
            ? (query: string, question: string, answer: string, keywordsJson: string) =>
                wasm.compute_query_coverage!(query, question, answer, keywordsJson)
            : undefined,
        }
      : null,
  );

  installWasmSimilarityEngine(
    wasm?.calculate_similarity && wasm.find_best_answer
      ? {
          calculateLevenshtein: wasm.calculate_levenshtein
            ? (left: string, right: string) => wasm.calculate_levenshtein!(left, right)
            : undefined,
          calculateSimilarity: (left: string, right: string) =>
            wasm.calculate_similarity!(left, right),
          calculateCharacterSimilarity: wasm.calculate_character_similarity
            ? (left: string, right: string, size: number) =>
                wasm.calculate_character_similarity!(left, right, size)
            : undefined,
          extractCharacterNgrams: wasm.extract_character_ngrams
            ? (text: string, size: number) => wasm.extract_character_ngrams!(text, size)
            : undefined,
          findBestAnswer: (
            question: string,
            entriesJson: string,
            highThreshold: number,
            mediumThreshold: number,
          ) =>
            wasm.find_best_answer!(
              question,
              entriesJson,
              highThreshold,
              mediumThreshold,
            ),
        }
      : null,
  );

  installWasmEmbeddingEngine(
    wasm?.embed_text_offline
      ? {
          embedTextOffline: (input: string, dimensions: number) =>
            wasm.embed_text_offline!(input, dimensions),
          cosineSimilarity: wasm.cosine_similarity
            ? (left: Float32Array, right: Float32Array) =>
                wasm.cosine_similarity!(left, right)
            : undefined,
          selectTopVectorKeys: wasm.select_top_vector_keys
            ? (vector: Float32Array, count: number) =>
                wasm.select_top_vector_keys!(vector, count)
            : undefined,
          getOfflineVectorKeys: wasm.get_offline_vector_keys
            ? (input: string, count: number) => wasm.get_offline_vector_keys!(input, count)
            : undefined,
          quantizePretrainedEmbedding: wasm.quantize_pretrained_embedding
            ? (vector: Float32Array) => wasm.quantize_pretrained_embedding!(vector)
            : undefined,
          pretrainedEmbeddingKeys: wasm.pretrained_embedding_keys
            ? (vector: Float32Array, count: number) =>
                wasm.pretrained_embedding_keys!(vector, count)
            : undefined,
          cosineQuantizedEmbedding: wasm.cosine_quantized_embedding
            ? (left: Int8Array, right: Float32Array) =>
                wasm.cosine_quantized_embedding!(left, right)
            : undefined,
        }
      : null,
  );

  installWasmLearningEngine(
    wasm?.parse_learn_command && wasm.learn_from_command
      ? {
          parseLearnCommand: (payload: string) => wasm.parse_learn_command!(payload),
          findNearDuplicateKnowledge: wasm.find_near_duplicate_knowledge
            ? (
                question: string,
                candidatesJson: string,
                excludeId: string | null,
                threshold: number,
              ) =>
                wasm.find_near_duplicate_knowledge!(
                  question,
                  candidatesJson,
                  excludeId,
                  threshold,
                )
            : undefined,
          learnFromCommand: (
            payload: string,
            existingJson: string,
            newIdReview: string,
            newIdFresh: string,
            now: string,
          ) =>
            wasm.learn_from_command!(
              payload,
              existingJson,
              newIdReview,
              newIdFresh,
              now,
            ),
        }
      : null,
  );

  installWasmBackupReconcileEngine(
    wasm && (wasm.validate_backup_ndjson || wasm.create_knowledge_export_report || wasm.sha256_hex)
      ? {
          sha256Hex: wasm.sha256_hex
            ? (input: string) => wasm.sha256_hex!(input)
            : undefined,
          computeRecordFingerprint: wasm.compute_record_fingerprint
            ? (question: string, answer: string) =>
                wasm.compute_record_fingerprint!(question, answer)
            : undefined,
          nextBackupChainHash: wasm.next_backup_chain_hash
            ? (prevChain: string, chunkIndex: number, chunkChecksum: string) =>
                wasm.next_backup_chain_hash!(prevChain, chunkIndex, chunkChecksum)
            : undefined,
          semanticDuplicate: wasm.semantic_duplicate
            ? (leftJson: string, rightJson: string, threshold: number) =>
                wasm.semantic_duplicate!(leftJson, rightJson, threshold)
            : undefined,
          createKnowledgeExportReport: wasm.create_knowledge_export_report
            ? (baseDataJson: string, learnedEntriesJson: string, threshold: number) =>
                wasm.create_knowledge_export_report!(baseDataJson, learnedEntriesJson, threshold)
            : undefined,
          parseBackupNdjsonLine: wasm.parse_backup_ndjson_line
            ? (rawLine: string) => wasm.parse_backup_ndjson_line!(rawLine)
            : undefined,
          validateStreamBackupHeader: wasm.validate_stream_backup_header
            ? (headerJson: string) => wasm.validate_stream_backup_header!(headerJson)
            : undefined,
          verifyBackupChunkLine: wasm.verify_backup_chunk_line
            ? (
                itemJson: string,
                recordsPayloadJson: string,
                expectedChunkIndex: number,
                prevChain: string,
                headerVersion: number,
                allowedSourcesJson: string,
              ) =>
                wasm.verify_backup_chunk_line!(
                  itemJson,
                  recordsPayloadJson,
                  expectedChunkIndex,
                  prevChain,
                  headerVersion,
                  allowedSourcesJson,
                )
            : undefined,
          validateBackupNdjson: wasm.validate_backup_ndjson
            ? (ndjson: string, allowedSourcesJson: string) =>
                wasm.validate_backup_ndjson!(ndjson, allowedSourcesJson)
            : undefined,
        }
      : null,
  );

  installWasmStorageOpsEngine(
    wasm &&
      (wasm.query_knowledge_page ||
        wasm.prepare_write_batches ||
        wasm.compute_generation_chain_checksum ||
        wasm.validate_generation_transition ||
        wasm.validate_restore_stage_transition ||
        wasm.summarize_knowledge_corpus)
      ? {
          queryKnowledgePage: wasm.query_knowledge_page
            ? (recordsJson: string, queryJson: string) =>
                wasm.query_knowledge_page!(recordsJson, queryJson)
            : undefined,
          prepareWriteBatches: wasm.prepare_write_batches
            ? (recordsJson: string, source: string, batchSize: number) =>
                wasm.prepare_write_batches!(recordsJson, source, batchSize)
            : undefined,
          computeGenerationChainChecksum: wasm.compute_generation_chain_checksum
            ? (pagePayloadsJson: string) =>
                wasm.compute_generation_chain_checksum!(pagePayloadsJson)
            : undefined,
          validateGenerationTransition: wasm.validate_generation_transition
            ? (fromStatus: string, toStatus: string, checksum: string | null) =>
                wasm.validate_generation_transition!(fromStatus, toStatus, checksum)
            : undefined,
          validateRestoreStageTransition: wasm.validate_restore_stage_transition
            ? (fromStatus: string, toStatus: string) =>
                wasm.validate_restore_stage_transition!(fromStatus, toStatus)
            : undefined,
          summarizeKnowledgeCorpus: wasm.summarize_knowledge_corpus
            ? (recordsJson: string) => wasm.summarize_knowledge_corpus!(recordsJson)
            : undefined,
        }
      : null,
  );
}
