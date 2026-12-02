export function createKnowledgeSearchClient() {
  let worker = null;
  let nextRequestId = 0;
  const pending = new Map();

  function rejectPending(error) {
    for (const { reject } of pending.values()) reject(error);
    pending.clear();
  }

  function getWorker() {
    if (worker) return worker;
    if (typeof Worker === 'undefined') {
      throw new Error('Trình duyệt không hỗ trợ Web Worker.');
    }

    worker = new Worker(
      new URL('../workers/knowledgeSearch.worker.js', import.meta.url),
      { type: 'module', name: 'demi-knowledge-search' }
    );

    worker.addEventListener('message', (event) => {
      const { requestId, result, error, progress, candidates } = event.data || {};
      const request = pending.get(requestId);
      if (!request) return;
      if (progress !== undefined) {
        request.onProgress?.(progress);
        return;
      }
      pending.delete(requestId);
      if (error) request.reject(new Error(error));
      else request.resolve(request.includeCandidates ? { result, candidates: candidates || [] } : result);
    });

    const handleWorkerFailure = (event) => {
      const error = new Error(
        event.message || 'Web Worker tìm kiếm gặp lỗi.'
      );
      rejectPending(error);
      worker?.terminate();
      worker = null;
    };

    worker.addEventListener('error', handleWorkerFailure);
    worker.addEventListener('messageerror', () => {
      handleWorkerFailure({ message: 'Không thể giải mã phản hồi từ Web Worker.' });
    });

    return worker;
  }

  return {
    search(query) {
      if (typeof query !== 'string' || !query.trim()) {
        return Promise.reject(new TypeError('Câu hỏi tìm kiếm không hợp lệ.'));
      }

      try {
        const activeWorker = getWorker();
        const requestId = ++nextRequestId;
        return new Promise((resolve, reject) => {
          pending.set(requestId, { resolve, reject });
          try {
            activeWorker.postMessage({ type: 'search', requestId, query });
          } catch (error) {
            pending.delete(requestId);
            reject(error);
          }
        });
      } catch (error) {
        return Promise.reject(error);
      }
    },

    searchDetailed(query) {
      if (typeof query !== 'string' || !query.trim()) {
        return Promise.reject(new TypeError('Câu hỏi tìm kiếm không hợp lệ.'));
      }
      try {
        const activeWorker = getWorker();
        const requestId = ++nextRequestId;
        return new Promise((resolve, reject) => {
          pending.set(requestId, { resolve, reject, includeCandidates: true });
          try {
            activeWorker.postMessage({ type: 'search', requestId, query, includeCandidates: true });
          } catch (error) {
            pending.delete(requestId);
            reject(error);
          }
        });
      } catch (error) {
        return Promise.reject(error);
      }
    },

    async installEmbeddingModel(onProgress) {
      const activeWorker = getWorker();
      const requestId = ++nextRequestId;
      return new Promise((resolve, reject) => {
        pending.set(requestId, { resolve, reject, onProgress });
        try {
          activeWorker.postMessage({ type: 'install-embedding-model', requestId });
        } catch (error) {
          pending.delete(requestId);
          reject(error);
        }
      });
    },

    async removeEmbeddingModel(onProgress) {
      const activeWorker = getWorker();
      const requestId = ++nextRequestId;
      return new Promise((resolve, reject) => {
        pending.set(requestId, { resolve, reject, onProgress });
        try {
          activeWorker.postMessage({ type: 'remove-embedding-model', requestId });
        } catch (error) {
          pending.delete(requestId);
          reject(error);
        }
      });
    },

    async installPack(manifest, file) {
      if (!file || typeof file.arrayBuffer !== 'function') {
        throw new TypeError('Tệp gói kiến thức không hợp lệ.');
      }
      const activeWorker = getWorker();
      const requestId = ++nextRequestId;
      const buffer = await file.arrayBuffer();

      return new Promise((resolve, reject) => {
        pending.set(requestId, { resolve, reject });
        try {
          activeWorker.postMessage(
            { type: 'install-pack', requestId, manifest, buffer },
            [buffer]
          );
        } catch (error) {
          pending.delete(requestId);
          reject(error);
        }
      });
    },

    dispose() {
      worker?.terminate();
      worker = null;
      rejectPending(new Error('Bộ tìm kiếm đã được đóng.'));
    },
  };
}
