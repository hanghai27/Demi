import { normalizeConversationHistory } from '../../engines/engines.ts';
import {
  registerKnowledgeRemoteTransport,
  serializeRpcArgs,
} from '../knowledgeStore.ts';
import {
  createAbortError,
  formatErrorMessage,
  type ProgressCallback,
  type UnknownRecord,
} from '../../utils/coreUtils.ts';

const DEFAULT_TIMEOUT_MS = 30_000;
const LONG_OPERATION_TIMEOUT_MS = 10 * 60_000;
const SEARCH_ABORT_MESSAGE = 'Tác vụ tìm kiếm đã bị hủy.';

interface WorkerMessage {
  requestId: number;
  type?: string;
  [key: string]: unknown;
}

interface WorkerPendingEntry {
  resolve: (value?: unknown) => void;
  reject: (reason?: unknown) => void;
  promise?: Promise<unknown>;
}

interface WorkerBridgeOptions<TEntry extends WorkerPendingEntry> {
  createWorker?: () => Worker;
  sharedWorker?: SharedKnowledgeWorkerPool;
  channel?: string;
  disposedMessage?: string;
  defaultErrorMessage?: string;
  messageErrorMessage?: string;
  onMessage: (message: WorkerMessage, entry: TEntry) => void;
  cleanupEntry?: (requestId: number, entry: TEntry) => void;
}

/**
 * Shared pool for the knowledge-runtime worker.
 *
 * knowledgeSearch.worker.ts serves BOTH the search protocol and the db RPC
 * protocol. One worker per tab participates in cross-tab OPFS leader election;
 * followers proxy requests to the worker holding the OPFS access handle.
 * Clients within a tab share ONE Worker instance and are namespaced by `channel`
 * so independent request counters remain isolated.
 */
interface SharedKnowledgeWorkerPool {
  acquire(): Worker;
  recycle(error?: Error): void;
  subscribe(handler: (error: Error) => void): () => void;
}

let nextWorkerChannelId = 0;

function createKnowledgeWorkerChannel(prefix: string): string {
  nextWorkerChannelId += 1;
  return `${prefix}-${nextWorkerChannelId}`;
}

const knowledgeWorkerPool: SharedKnowledgeWorkerPool = (() => {
  let worker: Worker | null = null;
  const lostHandlers = new Set<(error: Error) => void>();

  function broadcast(error: Error) {
    const doomed = worker;
    worker = null;
    if (doomed) {
      try {
        doomed.postMessage({ type: 'terminate' });
      } catch {
        doomed.terminate();
      }
      // Let the worker close SQLite and finish the 100 ms OPFS handle-release delay.
      setTimeout(() => doomed.terminate(), 150);
    }
    for (const handler of [...lostHandlers]) handler(error);
  }

  return {
    acquire() {
      if (worker) return worker;
      if (typeof Worker === 'undefined') {
        throw new Error('Trình duyệt không hỗ trợ Web Worker.');
      }
      const created = new Worker(
        new URL('./knowledgeSearch.worker.ts', import.meta.url),
        { type: 'module', name: 'demi-knowledge-runtime' }
      );
      worker = created;
      created.addEventListener('error', (event) => {
        broadcast(new Error(event.message || 'Worker kho kiến thức gặp lỗi.'));
      });
      created.addEventListener('messageerror', () => {
        broadcast(new Error('Không thể giải mã phản hồi từ Worker kho kiến thức.'));
      });
      return created;
    },
    recycle(error?: Error) {
      broadcast(error ?? new Error('Worker kho kiến thức đã được khởi động lại.'));
    },
    subscribe(handler: (error: Error) => void) {
      lostHandlers.add(handler);
      return () => {
        lostHandlers.delete(handler);
      };
    },
  };
})();

export function recycleKnowledgeWorker(error = new Error('Worker kho kiến thức đã được khởi động lại để giải phóng RPC bị treo.')) {
  knowledgeWorkerPool.recycle(error);
}

if (typeof window !== 'undefined') {
  let shutdownRequested = false;
  const shutdownKnowledgeWorker = () => {
    if (shutdownRequested) return;
    shutdownRequested = true;
    knowledgeWorkerPool.recycle(new Error('Trang đang đóng; giải phóng kết nối SQLite.'));
  };
  window.addEventListener('beforeunload', shutdownKnowledgeWorker, { once: true });
  window.addEventListener('pagehide', shutdownKnowledgeWorker, { once: true });
}

function validateTimeout(timeoutMs: number) {
  if (!Number.isInteger(timeoutMs) || timeoutMs < 1) {
    throw new RangeError('Thời gian chờ worker phải là số nguyên dương.');
  }
}

function isRecoverableWorkerStateError(error: unknown) {
  const code = (error as { code?: unknown } | null)?.code;
  if (typeof code === 'string' && ['CHAT_TEMPLATE_ERROR', 'INVALID_CHAT_MESSAGES', 'NOT_READY'].includes(code)) {
    return true;
  }
  const message = formatErrorMessage(error, '');
  return /Conversation roles must alternate|apply_chat_template|Chưa nạp mô hình AI/i.test(message);
}

function createWorkerBridge<TEntry extends WorkerPendingEntry>({
  createWorker,
  sharedWorker,
  channel,
  disposedMessage = 'Web Worker đã được đóng.',
  defaultErrorMessage = 'Web Worker gặp lỗi.',
  messageErrorMessage = 'Không thể giải mã phản hồi từ Web Worker.',
  onMessage,
  cleanupEntry,
}: WorkerBridgeOptions<TEntry>) {
  let worker: Worker | null = null;
  let nextRequestId = 0;
  let disposed = false;
  const pending = new Map<number, TEntry>();

  function clearPendingEntry(requestId: number, entry: TEntry) {
    pending.delete(requestId);
    cleanupEntry?.(requestId, entry);
  }

  function rejectPending(error: unknown, getErrorForRequest?: (requestId: number, error: unknown) => unknown) {
    for (const [requestId, entry] of pending) {
      clearPendingEntry(requestId, entry);
      entry.reject(getErrorForRequest ? getErrorForRequest(requestId, error) : error);
    }
  }

  function terminateWorker(error: unknown, getErrorForRequest?: (requestId: number, error: unknown) => unknown) {
    if (sharedWorker) {
      // Reject our own pending entries with caller-specific mapping first;
      // recycling the pool then notifies every other client sharing it.
      if (error) rejectPending(error, getErrorForRequest);
      worker = null;
      sharedWorker.recycle(error instanceof Error ? error : undefined);
      return;
    }
    worker?.terminate();
    worker = null;
    if (error) rejectPending(error, getErrorForRequest);
  }

  function getWorker() {
    if (disposed) throw new Error(disposedMessage);
    if (worker) return worker;
    if (sharedWorker) {
      worker = sharedWorker.acquire();
    } else {
      if (createWorker === undefined) {
        throw new Error('Worker factory is not configured.');
      }
      if (typeof Worker === 'undefined') {
        throw new Error('Trình duyệt không hỗ trợ Web Worker.');
      }
      worker = createWorker();
    }
    worker.addEventListener('message', (event) => {
      const message = event.data || {};
      // Messages without a channel come from legacy/mock workers; accept them.
      // Only a *different* defined channel belongs to another client.
      if (channel !== undefined && message.channel !== undefined && message.channel !== channel) return;
      const entry = pending.get(message.requestId);
      if (!entry) return;
      try {
        onMessage(message, entry);
      } catch (error) {
        terminateWorker(error instanceof Error ? error : new Error(defaultErrorMessage));
      }
    });
    if (!sharedWorker) {
      const handleFailure = (message: string) => {
        terminateWorker(new Error(message));
      };
      worker.addEventListener('error', (event) => handleFailure(event.message || defaultErrorMessage));
      worker.addEventListener('messageerror', () => handleFailure(messageErrorMessage));
    }
    return worker;
  }

  function dispatch(
    payload: UnknownRecord,
    createEntry: (context: {
      requestId: number;
      resolve: (value?: unknown) => void;
      reject: (reason?: unknown) => void;
    }) => TEntry,
    transfer?: Transferable[],
  ): Promise<unknown> {
    let activeWorker: Worker;
    try {
      activeWorker = getWorker();
    } catch (error) {
      return Promise.reject(error);
    }

    const requestId = ++nextRequestId;
    let entry!: TEntry;
    const promise: Promise<unknown> = new Promise((resolve, reject) => {
      entry = createEntry({ requestId, resolve, reject });
      pending.set(requestId, entry);
      try {
        const outbound = channel === undefined
          ? { requestId, ...payload }
          : { requestId, channel, ...payload };
        if (transfer !== undefined) {
          activeWorker.postMessage(outbound, transfer);
        } else {
          activeWorker.postMessage(outbound);
        }
      } catch (error) {
        clearPendingEntry(requestId, entry);
        reject(error);
      }
    });
    entry.promise = promise;
    return promise;
  }

  if (sharedWorker) {
    // Pool-initiated loss (crash or another client's recycle): drop our worker
    // reference and reject everything still pending. Self-unsubscribe once the
    // bridge is disposed so repeated mount/unmount cycles do not accumulate
    // handlers in the pool.
    let unsubscribe: (() => void) | null = null;
    unsubscribe = sharedWorker.subscribe((error) => {
      if (disposed) {
        unsubscribe?.();
        return;
      }
      worker = null;
      rejectPending(error);
    });
  }

  return {
    pending,
    isDisposed: () => disposed,
    markDisposed: () => {
      disposed = true;
    },
    getCurrentWorker: () => worker,
    clearCurrentWorkerReference: () => {
      worker = null;
    },
    clearPendingEntry,
    rejectPending,
    terminateWorker,
    dispatch,
  };
}

interface SearchPendingEntry extends WorkerPendingEntry {
  onProgress?: ProgressCallback;
  includeCandidates: boolean;
  signal?: AbortSignal | null;
  timeout: ReturnType<typeof setTimeout> | null;
  onAbort: () => void;
}

interface SearchRequestOptions {
  timeoutMs?: number;
  signal?: AbortSignal | null;
  onProgress?: ProgressCallback;
  includeCandidates?: boolean;
  transfer?: Transferable[];
}

export function createKnowledgeSearchClient() {
  const cleanupEntry = (_requestId: number, entry: SearchPendingEntry) => {
    clearTimeout(entry.timeout ?? undefined);
    entry.signal?.removeEventListener('abort', entry.onAbort);
  };

  const getRejectError = (rejectedRequestId: number | null) => (requestId: number, error: unknown) =>
    rejectedRequestId === null || requestId === rejectedRequestId
      ? error
      : new Error('Web Worker đã dừng do một yêu cầu bị hủy.');

  const bridge = createWorkerBridge<SearchPendingEntry>({
    sharedWorker: knowledgeWorkerPool,
    channel: createKnowledgeWorkerChannel('search'),
    defaultErrorMessage: 'Web Worker tìm kiếm gặp lỗi.',
    messageErrorMessage: 'Không thể giải mã phản hồi từ Web Worker.',
    cleanupEntry,
    onMessage: (message, entry) => {
      const { requestId, result, error, progress, candidates } = message;
      if (progress !== undefined) {
        try {
          entry.onProgress?.(progress);
        } catch (progressError) {
          bridge.terminateWorker(
            progressError instanceof Error
              ? progressError
              : new Error('Không thể xử lý tiến độ tác vụ worker.'),
            getRejectError(requestId),
          );
        }
        return;
      }

      bridge.clearPendingEntry(requestId, entry);
      if (error) entry.reject(new Error(String(error)));
      else entry.resolve(entry.includeCandidates
        ? { result, candidates: Array.isArray(candidates) ? candidates : [] }
        : result);
    },
  });

  function request(type: string, payload: UnknownRecord = {}, {
    timeoutMs = DEFAULT_TIMEOUT_MS,
    signal,
    onProgress,
    includeCandidates = false,
    transfer = [],
  }: SearchRequestOptions = {}) {
    validateTimeout(timeoutMs);
    if (signal?.aborted) return Promise.reject(createAbortError(SEARCH_ABORT_MESSAGE));

    return bridge.dispatch(
      { ...payload, type },
      ({ requestId, resolve, reject }) => {
        const entry: SearchPendingEntry = {
          resolve,
          reject,
          onProgress,
          includeCandidates,
          signal,
          timeout: null,
          onAbort: () => bridge.terminateWorker(
            createAbortError(SEARCH_ABORT_MESSAGE),
            getRejectError(requestId),
          ),
        };
        entry.timeout = setTimeout(() => {
          bridge.terminateWorker(
            new Error(`Tác vụ ${type} vượt quá thời gian chờ ${timeoutMs} ms.`),
            getRejectError(requestId),
          );
        }, timeoutMs);
        signal?.addEventListener('abort', entry.onAbort, { once: true });
        return entry;
      },
      transfer,
    );
  }

  return {
    search(query: string, options: SearchRequestOptions = {}) {
      if (typeof query !== 'string' || !query.trim()) {
        return Promise.reject(new TypeError('Câu hỏi tìm kiếm không hợp lệ.'));
      }
      return request('search', { query }, options);
    },

    searchDetailed(query: string, options: SearchRequestOptions = {}) {
      if (typeof query !== 'string' || !query.trim()) {
        return Promise.reject(new TypeError('Câu hỏi tìm kiếm không hợp lệ.'));
      }
      return request('search', { query, includeCandidates: true }, {
        ...options,
        includeCandidates: true,
      });
    },

    installEmbeddingModel(onProgress?: ProgressCallback, options: SearchRequestOptions = {}) {
      return request('install-embedding-model', {}, {
        ...options,
        timeoutMs: options.timeoutMs ?? LONG_OPERATION_TIMEOUT_MS,
        onProgress,
      });
    },

    removeEmbeddingModel(onProgress?: ProgressCallback, options: SearchRequestOptions = {}) {
      return request('remove-embedding-model', {}, {
        ...options,
        timeoutMs: options.timeoutMs ?? LONG_OPERATION_TIMEOUT_MS,
        onProgress,
      });
    },

    async installPack(
      manifest: unknown,
      file: { arrayBuffer: () => Promise<ArrayBuffer> } | null | undefined,
      options: SearchRequestOptions = {},
    ) {
      if (!file || typeof file.arrayBuffer !== 'function') {
        throw new TypeError('Tệp gói kiến thức không hợp lệ.');
      }
      if (options.signal?.aborted) throw createAbortError(SEARCH_ABORT_MESSAGE);
      const buffer = await file.arrayBuffer();
      if (options.signal?.aborted) throw createAbortError(SEARCH_ABORT_MESSAGE);
      if (!(buffer instanceof ArrayBuffer) || buffer.byteLength <= 0) {
        throw new Error('Tệp gói kiến thức rỗng hoặc không hợp lệ.');
      }
      return request('install-pack', { manifest, buffer }, {
        ...options,
        timeoutMs: options.timeoutMs ?? LONG_OPERATION_TIMEOUT_MS,
        transfer: [buffer],
      });
    },

    prepareExportReport(
      { baseData, entries }: { baseData: unknown; entries: unknown },
      onProgress?: ProgressCallback,
      options: SearchRequestOptions = {},
    ) {
      return request('prepare-export-report', { baseData, entries }, {
        ...options,
        timeoutMs: options.timeoutMs ?? LONG_OPERATION_TIMEOUT_MS,
        onProgress,
      });
    },

    resolveExportReport(
      { baseData, entries, choices, precomputedReport = null }: {
        baseData: unknown;
        entries: unknown;
        choices: unknown;
        precomputedReport?: unknown;
      },
      onProgress?: ProgressCallback,
      options: SearchRequestOptions = {},
    ) {
      return request('resolve-export-report', { baseData, entries, choices, precomputedReport }, {
        ...options,
        timeoutMs: options.timeoutMs ?? LONG_OPERATION_TIMEOUT_MS,
        onProgress,
      });
    },

    syncFlatIndex({ force = false, ...options }: SearchRequestOptions & { force?: boolean } = {}) {
      return request('sync-flat-index', { force }, {
        ...options,
        timeoutMs: options.timeoutMs ?? LONG_OPERATION_TIMEOUT_MS,
      });
    },

    getFlatIndexStats(options: SearchRequestOptions = {}) {
      return request('flat-index-stats', {}, options);
    },

    compactFlatIndex(options: SearchRequestOptions = {}) {
      return request('compact-flat-index', {}, {
        ...options,
        timeoutMs: options.timeoutMs ?? LONG_OPERATION_TIMEOUT_MS,
      });
    },

    dispose() {
      bridge.markDisposed();
      const disposedError = Object.assign(new Error(SEARCH_CLIENT_DISPOSED_MESSAGE), {
        code: SEARCH_CLIENT_DISPOSED_ERROR_CODE,
      });
      bridge.terminateWorker(disposedError, getRejectError(null));
    },
  };
}

export const SEARCH_CLIENT_DISPOSED_MESSAGE = 'Bộ tìm kiếm đã được đóng.';
const SEARCH_CLIENT_DISPOSED_ERROR_CODE = 'DEMI_SEARCH_CLIENT_DISPOSED';

export function isSearchClientDisposedError(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  return (
    (error as { code?: unknown }).code === SEARCH_CLIENT_DISPOSED_ERROR_CODE ||
    error.message === SEARCH_CLIENT_DISPOSED_MESSAGE
  );
}

interface LLMClientOptions {
  onToken?: (token: string, requestId?: number) => void;
  onProgress?: (progress: unknown, requestId?: number) => void;
  onRuntimeChanged?: (message: UnknownRecord, requestId?: number) => void;
}

interface LLMRequestCallbacks {
  onToken?: (token: string) => void;
  onReset?: (message: WorkerMessage) => void;
  onProgress?: ProgressCallback;
  onRuntimeChanged?: (message: UnknownRecord) => void;
  forceWasm?: boolean;
}

interface LLMPendingEntry extends WorkerPendingEntry {
  onToken?: (token: string) => void;
  onReset?: (message: WorkerMessage) => void;
  onProgress?: ProgressCallback;
  onRuntimeChanged?: (message: UnknownRecord) => void;
  text: string;
  isGeneration: boolean;
  cancelSent: boolean;
  cancelTimer: ReturnType<typeof setTimeout> | null;
}

interface LLMRestartState {
  cancelled: boolean;
  promise: Promise<unknown> | null;
}

export function createLLMClient({ onToken, onProgress, onRuntimeChanged }: LLMClientOptions = {}) {
  let activeGenerationId: number | null = null;
  let loadedModel: unknown = null;
  let lastRuntimeDevice: string | null = null;
  let webgpuFailed = false;
  let restartState: LLMRestartState | null = null;

  function matchesLoadedModel(candidate: unknown) {
    if (!loadedModel) return false;
    const candidateId = typeof candidate === 'string' ? candidate : (candidate as UnknownRecord | null)?.id;
    const loadedId = typeof loadedModel === 'string' ? loadedModel : (loadedModel as UnknownRecord | null)?.id;
    return Boolean(candidateId && loadedId && candidateId === loadedId);
  }

  function clearGeneration(requestId: number) {
    if (activeGenerationId === requestId) activeGenerationId = null;
  }

  const cleanupEntry = (requestId: number, entry: LLMPendingEntry) => {
    clearGeneration(requestId);
    if (entry.cancelTimer) clearTimeout(entry.cancelTimer);
  };

  const bridge = createWorkerBridge<LLMPendingEntry>({
    createWorker: () => new Worker(
      new URL('./llm.worker.ts', import.meta.url),
      { type: 'module', name: 'demi-llm-runtime' }
    ),
    disposedMessage: 'LLM Worker đã được đóng.',
    defaultErrorMessage: 'LLM Worker gặp lỗi.',
    messageErrorMessage: 'Không thể đọc phản hồi từ LLM Worker.',
    cleanupEntry,
    onMessage: (message, entry) => {
      if (message.type === 'token') {
        entry.text += (message.token as string) || '';
        entry.onToken?.(message.token as string);
        onToken?.(message.token as string, message.requestId);
        return;
      }
      if (message.type === 'reset') {
        entry.text = '';
        entry.onReset?.(message);
        return;
      }
      if (message.type === 'progress') {
        entry.onProgress?.(message.progress);
        onProgress?.(message.progress, message.requestId);
        return;
      }
      if (message.type === 'runtime-changed') {
        if (message.device) lastRuntimeDevice = message.device as string;
        entry.onRuntimeChanged?.(message);
        onRuntimeChanged?.(message, message.requestId);
        return;
      }
      if (message.type === 'error') {
        bridge.clearPendingEntry(message.requestId, entry);
        const error = new Error((message.error as string) || 'LLM không thể hoàn tất yêu cầu.') as Error & { code?: string };
        if (message.code) error.code = message.code as string;
        entry.reject(error);
        return;
      }
      if (['loaded', 'complete', 'cancelled', 'unloaded', 'cache-removed', 'status'].includes(message.type || '')) {
        if (message.type === 'loaded' && message.device) {
          lastRuntimeDevice = message.device as string;
        }
        bridge.clearPendingEntry(message.requestId, entry);
        entry.resolve(message);
      }
    },
  });

  function resetWorker(errorMessage?: string) {
    bridge.terminateWorker(errorMessage ? new Error(errorMessage) : undefined);
  }

  function request(type: string, payload: UnknownRecord = {}, callbacks: LLMRequestCallbacks = {}) {
    return bridge.dispatch({ type, ...payload }, ({ requestId, resolve, reject }) => {
      const entry: LLMPendingEntry = {
        resolve,
        reject,
        onToken: callbacks.onToken,
        onReset: callbacks.onReset,
        onProgress: callbacks.onProgress,
        onRuntimeChanged: callbacks.onRuntimeChanged,
        text: '',
        isGeneration: type === 'generate',
        cancelSent: false,
        cancelTimer: null,
      };
      if (entry.isGeneration && activeGenerationId === null) activeGenerationId = requestId;
      return entry;
    });
  }

  function cancel(requestId: number) {
    const entry = bridge.pending.get(requestId);
    if (!entry?.isGeneration || entry.cancelSent) {
      return entry?.isGeneration ? entry.promise : Promise.resolve();
    }
    entry.cancelSent = true;
    entry.cancelTimer = setTimeout(() => {
      if (!bridge.pending.has(requestId)) return;
      bridge.clearPendingEntry(requestId, entry);
      resetWorker('LLM Worker đã được khởi động lại sau khi dừng tác vụ bị treo.');
      entry.resolve({
        requestId,
        type: 'cancelled',
        text: entry.text,
        stopped: true,
        workerReset: true,
      });
    }, 3500);
    try {
      bridge.getCurrentWorker()?.postMessage({ requestId, type: 'cancel' });
    } catch (error) {
      bridge.clearPendingEntry(requestId, entry);
      entry.reject(error);
    }
    return entry.promise;
  }

  function recycleAndRetryGeneration({
    payload,
    callbacks,
    forceWasm,
    reason,
  }: {
    payload: UnknownRecord;
    callbacks: LLMRequestCallbacks;
    forceWasm: boolean;
    reason: string;
  }) {
    const state: LLMRestartState = { cancelled: false, promise: null };
    restartState = state;
    const runRestart = async () => {
      resetWorker();
      let loaded: unknown;
      try {
        loaded = await request(
          'load',
          {
            model: loadedModel,
            ...(forceWasm ? { forceWasm: true } : {}),
            supportsWasmWorkerRestart: !forceWasm,
          },
          { onProgress: callbacks.onProgress }
        );
      } catch (loadError) {
        if (state.cancelled) {
          return { type: 'cancelled', text: '', stopped: true, workerReset: true };
        }
        throw loadError;
      }
      if (state.cancelled || bridge.isDisposed()) {
        return { type: 'cancelled', text: '', stopped: true, workerReset: true };
      }
      const loadedRecord = loaded as UnknownRecord;
      const runtimeChange = {
        type: 'runtime-changed',
        device: loadedRecord.device,
        dtype: loadedRecord.dtype,
        reason,
      };
      callbacks.onRuntimeChanged?.(runtimeChange);
      onRuntimeChanged?.(runtimeChange);
      return request(
        'generate',
        forceWasm ? { ...payload, forceWasm: true } : payload,
        callbacks
      );
    };
    const promise = runRestart().finally(() => {
      if (restartState === state) restartState = null;
    });
    state.promise = promise;
    return promise;
  }

  return {
    async load(model: unknown, callbacks: LLMRequestCallbacks = {}) {
      loadedModel = model;
      const forceWasm = Boolean(callbacks.forceWasm) || webgpuFailed;
      try {
        return await request(
          'load',
          {
            model,
            supportsWasmWorkerRestart: !forceWasm,
            ...(forceWasm ? { forceWasm: true } : {}),
          },
          callbacks
        );
      } catch (error) {
        if ((error as { code?: string } | null)?.code === 'WASM_WORKER_RESTART_REQUIRED' && !forceWasm && !bridge.isDisposed()) {
          webgpuFailed = true;
          resetWorker();
          return request(
            'load',
            { model, forceWasm: true, supportsWasmWorkerRestart: false },
            callbacks
          );
        }
        throw error;
      }
    },
    async generate(
      payload: { prompt?: unknown; history?: unknown; forceWasm?: boolean; [key: string]: unknown } | null | undefined,
      callbacks: LLMRequestCallbacks = {},
    ) {
      if (!payload || typeof payload.prompt !== 'string' || !payload.prompt.trim()) {
        return Promise.reject(new TypeError('Nội dung yêu cầu AI không hợp lệ.'));
      }
      // Tự kiểm tra và chuẩn hóa lịch sử ngay từ phía client trước khi gửi qua Worker.
      const sanitizedPayload = {
        ...payload,
        prompt: payload.prompt.trim(),
        history: normalizeConversationHistory(payload.history),
      };
      const allowWasmRestart = Boolean(loadedModel) && !sanitizedPayload.forceWasm && !webgpuFailed;
      try {
        return await request(
          'generate',
          allowWasmRestart ? { ...sanitizedPayload, supportsWasmWorkerRestart: true } : sanitizedPayload,
          callbacks
        );
      } catch (error) {
        if (bridge.isDisposed() || !loadedModel) {
          throw error;
        }
        if ((error as { code?: string } | null)?.code === 'WASM_WORKER_RESTART_REQUIRED' && !sanitizedPayload.forceWasm) {
          webgpuFailed = true;
          return recycleAndRetryGeneration({
            payload: sanitizedPayload,
            callbacks,
            forceWasm: true,
            reason: 'webgpu-inference-failed',
          });
        }
        if (isRecoverableWorkerStateError(error)) {
          return recycleAndRetryGeneration({
            payload: sanitizedPayload,
            callbacks,
            forceWasm: Boolean(sanitizedPayload.forceWasm || lastRuntimeDevice === 'wasm'),
            reason: 'worker-state-refreshed',
          });
        }
        throw error;
      }
    },
    cancel,
    stop() {
      if (restartState) {
        restartState.cancelled = true;
        resetWorker('Tác vụ chuyển sang WASM đã bị hủy.');
        return restartState.promise!.catch(() => {});
      }
      return activeGenerationId === null
        ? Promise.resolve()
        : cancel(activeGenerationId);
    },
    async unload() {
      loadedModel = null;
      lastRuntimeDevice = null;
      if (restartState) {
        restartState.cancelled = true;
        resetWorker('LLM Worker đã được giải phóng.');
        await restartState.promise!.catch(() => {});
      }
      if (activeGenerationId !== null) await cancel(activeGenerationId);
      let unloadTimer: ReturnType<typeof setTimeout> | null = null;
      const result = await Promise.race([
        request('unload'),
        new Promise((resolve) => {
          unloadTimer = setTimeout(() => {
            resetWorker('LLM Worker đã được giải phóng sau khi hết thời gian chờ.');
            resolve({ type: 'unloaded' });
          }, 3000);
        }),
      ]).finally(() => {
        if (unloadTimer !== null) clearTimeout(unloadTimer);
      });
      resetWorker();
      return result;
    },
    async removeCache(model: unknown) {
      const result = await request('remove-cache', { model });
      if (matchesLoadedModel(model)) {
        loadedModel = null;
        lastRuntimeDevice = null;
      }
      return result;
    },
    dispose() {
      bridge.markDisposed();
      if (restartState) {
        restartState.cancelled = true;
      }
      const generationId = activeGenerationId;
      const generation = generationId === null ? null : bridge.pending.get(generationId);
      if (generation && generationId !== null) {
        try {
          bridge.getCurrentWorker()?.postMessage({ requestId: generationId, type: 'cancel' });
        } catch {
          // The worker is terminated below; settle the request locally either way.
        }
        bridge.clearPendingEntry(generationId, generation);
        generation.resolve({
          requestId: generationId,
          type: 'cancelled',
          text: generation.text,
        });
      }
      resetWorker('LLM Worker đã được đóng.');
    },
  };
}

// ---------------------------------------------------------------------------
// Dedicated SQLite worker client.
//
// The knowledge store lives inside knowledgeSearch.worker.ts (OPFS SAH pool
// VFS requires createSyncAccessHandle, which only exists in workers). This
// client spawns a dedicated instance of that worker and proxies every storage
// call as {type:'db-invoke'|'db-store-invoke'|'db-stream-*'} messages. It is
// registered as the remote transport consumed by generationIndexing.ts on the
// browser main thread; Node/jsdom never reach this code path.
// ---------------------------------------------------------------------------

type RpcCallback = (...callbackArgs: unknown[]) => void;

interface DbInvokePending {
  resolve: (value: unknown) => void;
  reject: (reason: unknown) => void;
  callbacks: RpcCallback[];
}

interface DbStreamReadPending {
  resolve: (message: UnknownRecord) => void;
  reject: (reason: unknown) => void;
}

interface DbStreamState {
  callbacks: RpcCallback[];
  controller: ReadableStreamDefaultController<unknown> | null;
  openError: Error | null;
  done: boolean;
}

function rebuildRpcError(payload: unknown): Error {
  const record = (payload && typeof payload === 'object' ? payload : {}) as UnknownRecord;
  const error = new Error(typeof record.message === 'string' ? record.message : 'Worker báo lỗi không xác định.') as Error & { code?: string };
  if (typeof record.name === 'string' && record.name) error.name = record.name;
  if (typeof record.code === 'string' && record.code) error.code = record.code;
  return error;
}

export function createKnowledgeDbClient() {
  const channel = createKnowledgeWorkerChannel('db');
  let worker: Worker | null = null;
  let listenedWorker: Worker | null = null;
  let nextRequestId = 0;
  let nextStreamId = 0;
  const pendingInvokes = new Map<number, DbInvokePending>();
  const streams = new Map<number, DbStreamState>();
  const pendingStreamReads = new Map<number, DbStreamReadPending>();

  function settleInvokeError(error: unknown) {
    for (const [requestId, entry] of pendingInvokes) {
      pendingInvokes.delete(requestId);
      entry.reject(error);
    }
    for (const [streamId, state] of streams) {
      streams.delete(streamId);
      state.controller?.error(error);
    }
    for (const [streamId, entry] of pendingStreamReads) {
      pendingStreamReads.delete(streamId);
      entry.reject(error);
    }
  }

  function ensureWorker() {
    if (worker) return worker;
    const created = knowledgeWorkerPool.acquire();
    worker = created;
    if (listenedWorker === created) return created;
    listenedWorker = created;
    created.addEventListener('message', (event) => {
      const message = (event.data || {}) as UnknownRecord;
      if (message.channel !== undefined && message.channel !== channel) return;
      const requestId = typeof message.requestId === 'number' ? message.requestId : null;
      const streamId = typeof message.streamId === 'number' ? message.streamId : null;

      // Progress/callback forwarding from the worker.
      if (typeof message.cb === 'number') {
        const targetId = requestId ?? streamId;
        if (targetId === null) return;
        const callbacks = requestId !== null
          ? pendingInvokes.get(requestId)?.callbacks
          : streams.get(streamId as number)?.callbacks;
        const callback = callbacks?.[message.cb as number];
        if (callback) {
          try {
            callback(message.data);
          } catch {
            // Progress callback failures must not break the RPC channel.
          }
        }
        return;
      }

      if (streamId !== null) {
        const state = streams.get(streamId);
        const readEntry = pendingStreamReads.get(streamId);
        if (message.error !== undefined) {
          const error = rebuildRpcError(message.error);
          if (readEntry) {
            pendingStreamReads.delete(streamId);
            readEntry.reject(error);
          }
          if (state) {
            streams.delete(streamId);
            state.controller?.error(error);
          }
          return;
        }
        if (message.ready === true) {
          if (readEntry) {
            pendingStreamReads.delete(streamId);
            readEntry.resolve(message);
          }
          return;
        }
        if (message.done === true) {
          if (readEntry) {
            pendingStreamReads.delete(streamId);
            readEntry.resolve(message);
          }
          if (state && !state.done) {
            state.done = true;
            state.controller?.close();
          }
          return;
        }
        if ('chunk' in message) {
          if (readEntry) {
            pendingStreamReads.delete(streamId);
            readEntry.resolve(message);
          }
          return;
        }
        return;
      }

      if (requestId === null) return;
      const entry = pendingInvokes.get(requestId);
      if (!entry) return;
      pendingInvokes.delete(requestId);
      if (message.error !== undefined) {
        entry.reject(rebuildRpcError(message.error));
      } else {
        entry.resolve(message.result);
      }
    });
    return created;
  }

  // Pool-initiated loss (crash or another client's recycle): drop our worker
  // reference and reject every pending invoke/stream.
  knowledgeWorkerPool.subscribe((error) => {
    worker = null;
    settleInvokeError(error);
  });

  function invokeRequest(
    payload: UnknownRecord,
    callbacks: RpcCallback[],
  ): Promise<unknown> {
    const activeWorker = ensureWorker();
    const requestId = ++nextRequestId;
    return new Promise((resolve, reject) => {
      pendingInvokes.set(requestId, { resolve, reject, callbacks });
      try {
        activeWorker.postMessage({ requestId, channel, ...payload });
      } catch (error) {
        pendingInvokes.delete(requestId);
        reject(error);
      }
    });
  }

  function invoke(module: string, fn: string, args: unknown[]): Promise<unknown> {
    const { payload, callbacks } = serializeRpcArgs(args);
    return invokeRequest(
      { type: 'db-invoke', module, fn, args: payload },
      callbacks as RpcCallback[],
    );
  }

  function invokeStore(fn: string, args: unknown[]): Promise<unknown> {
    const { payload, callbacks } = serializeRpcArgs(args);
    return invokeRequest(
      { type: 'db-invoke', store: true, fn, args: payload },
      callbacks as RpcCallback[],
    );
  }

  function requestStreamMessage(streamId: number, payload: UnknownRecord): Promise<UnknownRecord> {
    const activeWorker = ensureWorker();
    return new Promise((resolve, reject) => {
      pendingStreamReads.set(streamId, { resolve, reject });
      try {
        activeWorker.postMessage({ streamId, channel, ...payload });
      } catch (error) {
        pendingStreamReads.delete(streamId);
        reject(error);
      }
    });
  }

  function requestStreamNext(streamId: number): Promise<UnknownRecord> {
    return requestStreamMessage(streamId, { type: 'db-stream-next' });
  }

  function openStream(module: string, fn: string, args: unknown[]): ReadableStream {
    const { payload, callbacks } = serializeRpcArgs(args);
    const streamId = ++nextStreamId;
    const state: DbStreamState = { callbacks: callbacks as RpcCallback[], controller: null, openError: null, done: false };
    streams.set(streamId, state);
    const activeWorker = ensureWorker();

    const cleanup = () => {
      streams.delete(streamId);
      pendingStreamReads.delete(streamId);
    };

    return new ReadableStream({
      async start(controller) {
        state.controller = controller;
        try {
          await requestStreamMessage(streamId, {
            type: 'db-stream-open',
            module,
            fn,
            args: payload,
          });
        } catch (error) {
          cleanup();
          controller.error(error);
        }
      },
      async pull(controller) {
        if (state.done) {
          controller.close();
          return;
        }
        try {
          const message = await requestStreamNext(streamId);
          if (message.done === true) {
            state.done = true;
            controller.close();
            return;
          }
          controller.enqueue(message.chunk);
        } catch (error) {
          cleanup();
          controller.error(error);
        }
      },
      cancel() {
        cleanup();
        try {
          activeWorker.postMessage({ type: 'db-stream-cancel', streamId, channel });
        } catch {
          // Worker already gone; nothing to cancel.
        }
      },
    });
  }

  return { invoke, invokeStore, openStream };
}

const knowledgeDbClient = createKnowledgeDbClient();

registerKnowledgeRemoteTransport({
  call: (request) => request.store
    ? knowledgeDbClient.invokeStore(request.fn, request.args)
    : knowledgeDbClient.invoke(request.module || 'knowledgeDatabase', request.fn, request.args),
  openStream: (request) => knowledgeDbClient.openStream(
    request.module || 'knowledgeBackup',
    request.fn,
    request.args,
  ),
});
