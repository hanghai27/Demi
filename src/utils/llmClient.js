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
    worker = new Worker(new URL('../workers/llm.worker.js', import.meta.url), {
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
        const error = new Error(message.error || 'LLM không thể hoàn tất yêu cầu.');
        if (message.code) error.code = message.code;
        item.reject(error);
        return;
      }
      if (['loaded', 'complete', 'cancelled', 'unloaded', 'cache-removed', 'status'].includes(message.type)) {
        pending.delete(message.requestId);
        clearGeneration(message.requestId);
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
        onProgress: callbacks.onProgress,
        onRuntimeChanged: callbacks.onRuntimeChanged,
        text: '',
        isGeneration: type === 'generate',
        cancelSent: false,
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
    try {
      worker.postMessage({ requestId, type: 'cancel' });
    } catch (error) {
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
      const result = await request('unload');
      worker?.terminate();
      worker = null;
      return result;
    },
    removeCache(model) {
      return request('remove-cache', { model });
    },
    dispose() {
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
