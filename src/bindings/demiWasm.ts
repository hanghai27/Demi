/**
 * Stable TypeScript contract for the generated wasm-pack web target.
 * Generated glue is intentionally not checked in; run:
 *   wasm-pack build --manifest-path Cargo.toml --target web --out-dir public/wasm
 *
 * The JavaScript adapter remains the fallback until parity and browser gates pass.
 */
import { installWasmTextNormalizer } from './../utils/textNormalization.ts';
import { installWasmSimilarityEngine } from './../engines/retrieval/chatbotEngine.ts';
import { installWasmEmbeddingEngine } from './../engines/retrieval/embeddingEngine.ts';
import { installWasmLearningEngine } from './../engines/learning/learningEngine.ts';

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

/**
 * Loads the wasm-pack output copied from public/wasm by the build pipeline.
 * The caller receives null when the package is absent or cannot initialize;
 * the application then keeps using its tested JavaScript fallback.
 */
export function loadDemiWasm(): Promise<DemiWasmModule | null> {
  if (!loadPromise) {
    loadPromise = (async () => {
      try {
        const wasmBaseUrl = `${import.meta.env.BASE_URL}wasm/`;
        const generated = await import(
          /* @vite-ignore */ `${wasmBaseUrl}demi_wasm.js`
        ) as DemiWasmPackage;

        await generated.default({ module_or_path: `${wasmBaseUrl}demi_wasm_bg.wasm` });
        assertDemiWasmModule(generated);
        if (typeof document !== 'undefined') {
          document.documentElement.dataset.demiWasm = 'ready';
        }
        return generated;
      } catch (error) {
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


// USearch HNSW Emscripten side-module contract and adapter.
type EmscriptenFunction<ReturnType = unknown> = (...args: number[]) => ReturnType;

interface UsearchEmscriptenModule {
  cwrap(name: string, returnType: 'number', argumentTypes: string[]): EmscriptenFunction<number>;
  cwrap(name: string, returnType: 'string', argumentTypes: string[]): EmscriptenFunction<string>;
  cwrap(name: string, returnType: null, argumentTypes: string[]): EmscriptenFunction<void>;
  cwrap(name: string, returnType: string | null, argumentTypes: string[]): EmscriptenFunction<unknown>;
  _malloc(bytes: number): number;
  _free(pointer: number): void;
  HEAPU8: Uint8Array;
  HEAPU32: Uint32Array;
  HEAPF32: Float32Array;
  loadDynamicLibrary(
    path: string,
    options: { loadAsync: boolean; global: boolean; nodelete: boolean },
  ): Promise<unknown>;
}

interface UsearchWasmPackage {
  default(options?: { locateFile?: (path: string) => string }): Promise<UsearchEmscriptenModule>;
}

export interface UsearchMatch {
  key: number;
  distance: number;
  score: number;
}

let modulePromise: Promise<UsearchEmscriptenModule> | null = null;

function loadUsearchWasm(): Promise<UsearchEmscriptenModule> {
  modulePromise ??= (async () => {
    const basePath = typeof import.meta.env?.BASE_URL === 'string' ? import.meta.env.BASE_URL : '/';
    const baseUrl = `${basePath}wasm/`;
    const generated = await import(
      /* @vite-ignore */ `${baseUrl}usearch.js`
    ) as UsearchWasmPackage;
    const module = await generated.default({
      locateFile: (path) => /^(?:https?:|blob:|data:)/.test(path) ? path : `${baseUrl}${path}`,
    });
    await module.loadDynamicLibrary('libusearch_c.so', {
      loadAsync: true,
      global: true,
      nodelete: true,
    });
    const version = module.cwrap('demi_usearch_version', 'string', [])();
    if (typeof version !== 'string' || !version) {
      throw new Error('USearch side module loaded without exposing its version.');
    }
    return module;
  })().catch((error) => {
    modulePromise = null;
    throw error;
  });
  return modulePromise;
}

export class UsearchVectorIndex {
  private disposed = false;
  private readonly module: UsearchEmscriptenModule;
  private readonly handle: number;
  readonly dimensions: number;

  private constructor(
    module: UsearchEmscriptenModule,
    handle: number,
    dimensions: number,
  ) {
    this.module = module;
    this.handle = handle;
    this.dimensions = dimensions;
  }

  static async create(dimensions = 384): Promise<UsearchVectorIndex> {
    if (!Number.isInteger(dimensions) || dimensions < 1 || dimensions > 4096) {
      throw new RangeError('USearch dimensions must be between 1 and 4096.');
    }
    const module = await loadUsearchWasm();
    const create = module.cwrap('demi_usearch_create', 'number', ['number']);
    const handle = create(dimensions);
    if (!handle) throw new Error(UsearchVectorIndex.lastError(module));
    return new UsearchVectorIndex(module, handle, dimensions);
  }

  static async restore(bytes: Uint8Array, dimensions = 384): Promise<UsearchVectorIndex> {
    if (!Number.isInteger(dimensions) || dimensions < 1 || dimensions > 4096) {
      throw new RangeError('USearch dimensions must be between 1 and 4096.');
    }
    if (!(bytes instanceof Uint8Array) || bytes.byteLength === 0) {
      throw new TypeError('USearch checkpoint must be a non-empty Uint8Array.');
    }
    const module = await loadUsearchWasm();
    const pointer = module._malloc(bytes.byteLength);
    if (!pointer) throw new Error('Not enough WASM memory to restore the USearch index.');
    try {
      module.HEAPU8.set(bytes, pointer);
      const restore = module.cwrap('demi_usearch_restore', 'number', ['number', 'number', 'number']);
      const handle = restore(dimensions, pointer, bytes.byteLength);
      if (!handle) throw new Error(UsearchVectorIndex.lastError(module));
      return new UsearchVectorIndex(module, handle, dimensions);
    } finally {
      module._free(pointer);
    }
  }

  private static lastError(module: UsearchEmscriptenModule): string {
    const readError = module.cwrap('demi_usearch_last_error', 'string', []);
    return String(readError() || 'USearch WebAssembly operation failed.');
  }

  private assertActive(): void {
    if (this.disposed) throw new Error('USearch index has already been disposed.');
  }

  private assertVector(vector: Float32Array, label: string): void {
    this.assertActive();
    if (!(vector instanceof Float32Array) || vector.length !== this.dimensions) {
      throw new TypeError(`${label} must be a Float32Array with ${this.dimensions} dimensions.`);
    }
    for (const value of vector) {
      if (!Number.isFinite(value)) throw new TypeError(`${label} contains a non-finite value.`);
    }
  }

  reserve(capacity: number): void {
    this.assertActive();
    if (!Number.isSafeInteger(capacity) || capacity < 1 || capacity > 0xffffffff) {
      throw new RangeError('USearch capacity must be a positive 32-bit integer.');
    }
    const reserve = this.module.cwrap('demi_usearch_reserve', 'number', ['number', 'number']);
    if (reserve(this.handle, capacity) !== 0) {
      throw new Error(UsearchVectorIndex.lastError(this.module));
    }
  }

  add(key: number, vector: Float32Array): void {
    if (!Number.isSafeInteger(key) || key < 1 || key > 0xffffffff) {
      throw new RangeError('USearch browser keys must be positive 32-bit integers.');
    }
    this.assertVector(vector, 'USearch vector');
    const pointer = this.module._malloc(vector.byteLength);
    if (!pointer) throw new Error('Not enough WASM memory to add a USearch vector.');
    try {
      this.module.HEAPF32.set(vector, pointer >>> 2);
      const add = this.module.cwrap('demi_usearch_add', 'number', ['number', 'number', 'number']);
      if (add(this.handle, key, pointer) !== 0) {
        throw new Error(UsearchVectorIndex.lastError(this.module));
      }
    } finally {
      this.module._free(pointer);
    }
  }

  search(query: Float32Array, wanted = 20): UsearchMatch[] {
    this.assertVector(query, 'USearch query');
    if (!Number.isInteger(wanted) || wanted < 1 || wanted > 1000) {
      throw new RangeError('USearch wanted must be between 1 and 1000.');
    }
    const queryPointer = this.module._malloc(query.byteLength);
    const keysPointer = this.module._malloc(wanted * Uint32Array.BYTES_PER_ELEMENT);
    const distancesPointer = this.module._malloc(wanted * Float32Array.BYTES_PER_ELEMENT);
    if (!queryPointer || !keysPointer || !distancesPointer) {
      if (queryPointer) this.module._free(queryPointer);
      if (keysPointer) this.module._free(keysPointer);
      if (distancesPointer) this.module._free(distancesPointer);
      throw new Error('Not enough WASM memory to search the USearch index.');
    }
    try {
      this.module.HEAPF32.set(query, queryPointer >>> 2);
      const search = this.module.cwrap('demi_usearch_search', 'number', [
        'number', 'number', 'number', 'number', 'number',
      ]);
      const found = search(this.handle, queryPointer, wanted, keysPointer, distancesPointer);
      if (found < 0) throw new Error(UsearchVectorIndex.lastError(this.module));
      const keys = this.module.HEAPU32.slice(keysPointer >>> 2, (keysPointer >>> 2) + found);
      const distances = this.module.HEAPF32.slice(
        distancesPointer >>> 2,
        (distancesPointer >>> 2) + found,
      );
      return Array.from(keys, (key, index) => ({
        key,
        distance: distances[index],
        score: Math.max(-1, Math.min(1, 1 - distances[index])),
      }));
    } finally {
      this.module._free(queryPointer);
      this.module._free(keysPointer);
      this.module._free(distancesPointer);
    }
  }

  remove(key: number): number {
    this.assertActive();
    if (!Number.isSafeInteger(key) || key < 1 || key > 0xffffffff) {
      throw new RangeError('USearch browser keys must be positive 32-bit integers.');
    }
    const remove = this.module.cwrap('demi_usearch_remove', 'number', ['number', 'number']);
    const removed = remove(this.handle, key);
    if (removed < 0) throw new Error(UsearchVectorIndex.lastError(this.module));
    return removed;
  }

  get size(): number {
    this.assertActive();
    const getSize = this.module.cwrap('demi_usearch_size', 'number', ['number']);
    return getSize(this.handle);
  }

  get memoryUsageBytes(): number {
    this.assertActive();
    const memoryUsage = this.module.cwrap('demi_usearch_memory_usage', 'number', ['number']);
    return memoryUsage(this.handle);
  }

  serialize(): Uint8Array {
    this.assertActive();
    const lengthFn = this.module.cwrap('demi_usearch_serialized_length', 'number', ['number']);
    const length = lengthFn(this.handle);
    if (!length) throw new Error(UsearchVectorIndex.lastError(this.module));
    const pointer = this.module._malloc(length);
    if (!pointer) throw new Error('Not enough WASM memory to serialize the USearch index.');
    try {
      const save = this.module.cwrap('demi_usearch_save_buffer', 'number', [
        'number', 'number', 'number',
      ]);
      if (save(this.handle, pointer, length) !== 0) {
        throw new Error(UsearchVectorIndex.lastError(this.module));
      }
      return this.module.HEAPU8.slice(pointer, pointer + length);
    } finally {
      this.module._free(pointer);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    const free = this.module.cwrap('demi_usearch_free', null, ['number']);
    free(this.handle);
  }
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
}
