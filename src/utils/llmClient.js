export function createLLMClient({ onToken, onProgress, onStatus } = {}) {
  let worker = null;
  let nextRequestId = 0;
  const pending = new Map();

  function rejectPending(error) {
    for (const item of pending.values()) item.reject(error);
    pending.clear();
  }

  function getWorker() {
    if (worker) return worker;
    if (typeof Worker === 'undefined') throw new Error('Trình duyệt không hỗ trợ Web Worker.');
    worker = new Worker(new URL('../workers/llm.worker.js', import.meta.url), { type: 'module', name: 'demi-llm-runtime' });
    worker.addEventListener('message', (event) => {
      const message = event.data || {};
      const item = pending.get(message.requestId);
      if (!item) return;
      if (message.type === 'token') { item.onToken && item.onToken(message.token); onToken && onToken(message.token, message.requestId); return; }
      if (message.type === 'progress') { item.onProgress && item.onProgress(message.progress); onProgress && onProgress(message.progress, message.requestId); return; }
      if (message.type === 'error') { pending.delete(message.requestId); item.reject(new Error(message.error || 'LLM không thể hoàn tất yêu cầu.')); return; }
      if (['loaded', 'complete', 'stopped', 'unloaded', 'cache-removed', 'status'].includes(message.type)) {
        pending.delete(message.requestId);
        item.resolve(message);
        onStatus && onStatus(message);
      }
    });
    const fail = (message) => { rejectPending(new Error(message)); worker && worker.terminate(); worker = null; };
    worker.addEventListener('error', (event) => fail(event.message || 'LLM Worker gặp lỗi.'));
    worker.addEventListener('messageerror', () => fail('Không thể đọc phản hồi từ LLM Worker.'));
    return worker;
  }

  function request(type, payload = {}, callbacks = {}) {
    let active;
    try { active = getWorker(); } catch (error) { return Promise.reject(error); }
    const requestId = ++nextRequestId;
    return new Promise((resolve, reject) => {
      pending.set(requestId, { resolve, reject, ...callbacks });
      try { active.postMessage({ requestId, type, ...payload }); }
      catch (error) { pending.delete(requestId); reject(error); }
    });
  }

  return {
    load(modelId, callbacks) { return request('load', { modelId }, callbacks); },
    generate(payload, callbacks) {
      if (!payload || typeof payload.prompt !== 'string' || !payload.prompt.trim()) return Promise.reject(new TypeError('Nội dung yêu cầu AI không hợp lệ.'));
      return request('generate', payload, callbacks);
    },
    stop() { return request('stop'); },
    async unload() {
      const result = await request('unload');
      worker?.terminate();
      worker = null;
      return result;
    },
    removeCache(modelId) { return request('remove-cache', { modelId }); },
    status() { return request('status'); },
    dispose() { worker && worker.terminate(); worker = null; rejectPending(new Error('LLM Worker đã được đóng.')); },
  };
}