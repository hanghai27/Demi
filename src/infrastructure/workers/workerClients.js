const DEFAULT_TIMEOUT_MS = 30_000;
const LONG_OPERATION_TIMEOUT_MS = 10 * 60_000;

function createAbortError() {
  const error = new Error('Tác vụ tìm kiếm đã bị hủy.');
  error.name = 'AbortError';
  return error;
}

function validateTimeout(timeoutMs) {
  if (!Number.isInteger(timeoutMs) || timeoutMs < 1) {
    throw new RangeError('Thời gian chờ worker phải là số nguyên dương.');
  }
}

export function createKnowledgeSearchClient() {
  let worker = null;
  let nextRequestId = 0;
  const pending = new Map();

  function clearRequest(request) {
    clearTimeout(request.timeout);
    request.signal?.removeEventListener('abort', request.onAbort);
  }

  function rejectPending(error, rejectedRequestId = null) {
    for (const [requestId, request] of pending) {
      pending.delete(requestId);
      clearRequest(request);
      request.reject(rejectedRequestId === null || requestId === rejectedRequestId
        ? error
        : new Error('Web Worker đã dừng do một yêu cầu bị hủy.'));
    }
  }

  function terminateWorker(error, rejectedRequestId = null) {
    worker?.terminate();
    worker = null;
    rejectPending(error, rejectedRequestId);
  }

  function getWorker() {
    if (worker) return worker;
    if (typeof Worker === 'undefined') {
      throw new Error('Trình duyệt không hỗ trợ Web Worker.');
    }

    worker = new Worker(
      new URL('./knowledgeSearch.worker.js', import.meta.url),
      { type: 'module', name: 'demi-knowledge-search' }
    );

    worker.addEventListener('message', (event) => {
      const { requestId, result, error, progress, candidates } = event.data || {};
      const request = pending.get(requestId);
      if (!request) return;
      if (progress !== undefined) {
        try {
          request.onProgress?.(progress);
        } catch (progressError) {
          terminateWorker(
            progressError instanceof Error
              ? progressError
              : new Error('Không thể xử lý tiến độ tác vụ worker.'),
            requestId,
          );
        }
        return;
      }

      pending.delete(requestId);
      clearRequest(request);
      if (error) request.reject(new Error(String(error)));
      else request.resolve(request.includeCandidates
        ? { result, candidates: Array.isArray(candidates) ? candidates : [] }
        : result);
    });

    const handleWorkerFailure = (event) => {
      const error = new Error(event.message || 'Web Worker tìm kiếm gặp lỗi.');
      terminateWorker(error);
    };

    worker.addEventListener('error', handleWorkerFailure);
    worker.addEventListener('messageerror', () => {
      handleWorkerFailure({ message: 'Không thể giải mã phản hồi từ Web Worker.' });
    });

    return worker;
  }

  function request(type, payload = {}, {
    timeoutMs = DEFAULT_TIMEOUT_MS,
    signal,
    onProgress,
    includeCandidates = false,
    transfer = [],
  } = {}) {
    validateTimeout(timeoutMs);
    if (signal?.aborted) return Promise.reject(createAbortError());

    let activeWorker;
    try {
      activeWorker = getWorker();
    } catch (error) {
      return Promise.reject(error);
    }

    const requestId = ++nextRequestId;
    return new Promise((resolve, reject) => {
      const entry = {
        resolve,
        reject,
        onProgress,
        includeCandidates,
        signal,
        timeout: null,
        onAbort: null,
      };
      entry.onAbort = () => terminateWorker(createAbortError(), requestId);
      entry.timeout = setTimeout(() => {
        terminateWorker(
          new Error(`Tác vụ ${type} vượt quá thời gian chờ ${timeoutMs} ms.`),
          requestId,
        );
      }, timeoutMs);
      pending.set(requestId, entry);
      signal?.addEventListener('abort', entry.onAbort, { once: true });

      try {
        activeWorker.postMessage({ ...payload, type, requestId }, transfer);
      } catch (error) {
        pending.delete(requestId);
        clearRequest(entry);
        reject(error);
      }
    });
  }

  return {
    search(query, options = {}) {
      if (typeof query !== 'string' || !query.trim()) {
        return Promise.reject(new TypeError('Câu hỏi tìm kiếm không hợp lệ.'));
      }
      return request('search', { query }, options);
    },

    searchDetailed(query, options = {}) {
      if (typeof query !== 'string' || !query.trim()) {
        return Promise.reject(new TypeError('Câu hỏi tìm kiếm không hợp lệ.'));
      }
      return request('search', { query, includeCandidates: true }, {
        ...options,
        includeCandidates: true,
      });
    },

    installEmbeddingModel(onProgress, options = {}) {
      return request('install-embedding-model', {}, {
        ...options,
        timeoutMs: options.timeoutMs ?? LONG_OPERATION_TIMEOUT_MS,
        onProgress,
      });
    },

    removeEmbeddingModel(onProgress, options = {}) {
      return request('remove-embedding-model', {}, {
        ...options,
        timeoutMs: options.timeoutMs ?? LONG_OPERATION_TIMEOUT_MS,
        onProgress,
      });
    },

    async installPack(manifest, file, options = {}) {
      if (!file || typeof file.arrayBuffer !== 'function') {
        throw new TypeError('Tệp gói kiến thức không hợp lệ.');
      }
      if (options.signal?.aborted) throw createAbortError();
      const buffer = await file.arrayBuffer();
      if (options.signal?.aborted) throw createAbortError();
      return request('install-pack', { manifest, buffer }, {
        ...options,
        timeoutMs: options.timeoutMs ?? LONG_OPERATION_TIMEOUT_MS,
        transfer: [buffer],
      });
    },

    dispose() {
      terminateWorker(new Error('Bộ tìm kiếm đã được đóng.'));
    },
  };
}

export function createLLMClient({ onToken, onProgress, onRuntimeChanged } = {}) {
  let worker = null;
  let nextRequestId = 0;
  let activeGenerationId = null;
  const pending = new Map();

  function clearGeneration(requestId) {
    if (activeGenerationId === requestId) activeGenerationId = null;
  }

  function rejectPending(error) {
    for (const [requestId, item] of pending) {
      pending.delete(requestId);
      clearGeneration(requestId);
      item.reject(error);
    }
  }

  function getWorker() {
    if (worker) return worker;
    if (typeof Worker === 'undefined') throw new Error('Trình duyệt không hỗ trợ Web Worker.');
    worker = new Worker(new URL('./llm.worker.js', import.meta.url), {
      type: 'module',
      name: 'demi-llm-runtime',
    });
    worker.addEventListener('message', (event) => {
      const message = event.data || {};
      const item = pending.get(message.requestId);
      if (!item) return;

      if (message.type === 'token') {
        item.text += message.token || '';
        item.onToken?.(message.token);
        onToken?.(message.token, message.requestId);
        return;
      }
      if (message.type === 'reset') {
        item.text = '';
        item.onReset?.(message);
        return;
      }
      if (message.type === 'progress') {
        item.onProgress?.(message.progress);
        onProgress?.(message.progress, message.requestId);
        return;
      }
      if (message.type === 'runtime-changed') {
        item.onRuntimeChanged?.(message);
        onRuntimeChanged?.(message, message.requestId);
        return;
      }
      if (message.type === 'error') {
        pending.delete(message.requestId);
        clearGeneration(message.requestId);
        if (item.cancelTimer) clearTimeout(item.cancelTimer);
        const error = new Error(message.error || 'LLM không thể hoàn tất yêu cầu.');
        if (message.code) error.code = message.code;
        item.reject(error);
        return;
      }
      if (['loaded', 'complete', 'cancelled', 'unloaded', 'cache-removed', 'status'].includes(message.type)) {
        pending.delete(message.requestId);
        clearGeneration(message.requestId);
        if (item.cancelTimer) clearTimeout(item.cancelTimer);
        item.resolve(message);
      }
    });
    const fail = (message) => {
      rejectPending(new Error(message));
      worker?.terminate();
      worker = null;
    };
    worker.addEventListener('error', (event) => fail(event.message || 'LLM Worker gặp lỗi.'));
    worker.addEventListener('messageerror', () => fail('Không thể đọc phản hồi từ LLM Worker.'));
    return worker;
  }

  function request(type, payload = {}, callbacks = {}) {
    let activeWorker;
    try {
      activeWorker = getWorker();
    } catch (error) {
      return Promise.reject(error);
    }

    const requestId = ++nextRequestId;
    let item;
    const promise = new Promise((resolve, reject) => {
      item = {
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
      pending.set(requestId, item);
      if (item.isGeneration && activeGenerationId === null) activeGenerationId = requestId;

      try {
        activeWorker.postMessage({ requestId, type, ...payload });
      } catch (error) {
        pending.delete(requestId);
        clearGeneration(requestId);
        reject(error);
      }
    });
    item.promise = promise;
    return promise;
  }

  function cancel(requestId) {
    const item = pending.get(requestId);
    if (!item?.isGeneration || item.cancelSent) {
      return item?.isGeneration ? item.promise : Promise.resolve();
    }
    item.cancelSent = true;
    item.cancelTimer = setTimeout(() => {
      if (!pending.has(requestId)) return;
      pending.delete(requestId);
      clearGeneration(requestId);
      worker?.terminate();
      worker = null;
      rejectPending(new Error('LLM Worker đã được khởi động lại sau khi dừng tác vụ bị treo.'));
      item.resolve({
        requestId,
        type: 'cancelled',
        text: item.text,
        stopped: true,
        workerReset: true,
      });
    }, 3500);
    try {
      worker.postMessage({ requestId, type: 'cancel' });
    } catch (error) {
      if (item.cancelTimer) clearTimeout(item.cancelTimer);
      pending.delete(requestId);
      clearGeneration(requestId);
      item.reject(error);
    }
    return item.promise;
  }

  return {
    load(model, callbacks) {
      return request('load', { model }, callbacks);
    },
    generate(payload, callbacks) {
      if (!payload || typeof payload.prompt !== 'string' || !payload.prompt.trim()) {
        return Promise.reject(new TypeError('Nội dung yêu cầu AI không hợp lệ.'));
      }
      return request('generate', payload, callbacks);
    },
    cancel,
    stop() {
      return activeGenerationId === null
        ? Promise.resolve()
        : cancel(activeGenerationId);
    },
    async unload() {
      if (activeGenerationId !== null) await cancel(activeGenerationId);
      let unloadTimer = null;
      const result = await Promise.race([
        request('unload'),
        new Promise((resolve) => {
          unloadTimer = setTimeout(() => {
            worker?.terminate();
            worker = null;
            rejectPending(new Error('LLM Worker đã được giải phóng sau khi hết thời gian chờ.'));
            resolve({ type: 'unloaded' });
          }, 3000);
        }),
      ]).finally(() => {
        if (unloadTimer !== null) clearTimeout(unloadTimer);
      });
      worker?.terminate();
      worker = null;
      return result;
    },
    removeCache(model) {
      return request('remove-cache', { model });
    },
    dispose() {
      for (const item of pending.values()) {
        if (item.cancelTimer) clearTimeout(item.cancelTimer);
      }
      const generationId = activeGenerationId;
      const generation = generationId === null ? null : pending.get(generationId);
      if (generation) {
        try {
          worker?.postMessage({ requestId: generationId, type: 'cancel' });
        } catch {
          // The worker is terminated below; settle the request locally either way.
        }
        pending.delete(generationId);
        clearGeneration(generationId);
        generation.resolve({
          requestId: generationId,
          type: 'cancelled',
          text: generation.text,
        });
      }
      worker?.terminate();
      worker = null;
      rejectPending(new Error('LLM Worker đã được đóng.'));
    },
  };
}
