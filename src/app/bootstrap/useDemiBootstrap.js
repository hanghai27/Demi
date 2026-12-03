import { useCallback, useEffect, useRef, useState } from 'react';
import { createKnowledgeSearchClient } from '../../infrastructure/workers/workerClients.js';
import {
  getKnowledgeMetadata,
  openKnowledgeDatabase,
  replaceKnowledgeSource,
} from '../../infrastructure/database/knowledgeDatabase.js';
import {
  getCustomKnowledgeCount,
  initializeCustomKnowledgeRepository,
  getLearnedKnowledgeCount,
  getLearnedKnowledgePage,
  getPendingLearnedKnowledgeReviews,
  initializeLearnedKnowledgeRepository,
} from '../../infrastructure/database/repositories.js';
import { cleanupIncompleteKnowledgeRestores } from '../../infrastructure/backup/knowledgeBackup.js';

const DEFAULT_STEP_TIMEOUT_MS = 120_000;

/**
 * Chạy một bước với timeout và hỗ trợ AbortSignal.
 */
function createAbortError() {
  const error = new Error('Tác vụ khởi tạo Demi đã bị hủy.');
  error.name = 'AbortError';
  return error;
}

function throwIfAborted(signal) {
  if (signal?.aborted) throw createAbortError();
}

/**
 * Chạy một bước có timeout. AbortSignal ngăn các bước tiếp theo chạy,
 * nhưng không thể tự hủy một thao tác IndexedDB đã bắt đầu.
 */
async function runStep(name, label, operation, onProgress, timeoutMs, signal) {
  throwIfAborted(signal);
  onProgress({ name, label, status: 'running' });

  let timer;
  const operationPromise = Promise.resolve().then(() => {
    throwIfAborted(signal);
    return operation(signal);
  });

  try {
    const result = await Promise.race([
      operationPromise,
      new Promise((_, reject) => {
        timer = setTimeout(() => {
          const error = new Error(`Quá thời gian khi thực hiện bước: ${label}.`);
          error.name = 'TimeoutError';
          reject(error);
        }, timeoutMs);
      }),
    ]);

    throwIfAborted(signal);
    onProgress({ name, label, status: 'complete' });
    return result;
  } catch (error) {
    onProgress({
      name,
      label,
      status: error?.name === 'AbortError' ? 'cancelled' : 'error',
    });
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

export async function initializeDemi({
  knowledgeData,
  baseDataSignature,
  searchClient,
  onProgress = () => {},
  timeoutMs = DEFAULT_STEP_TIMEOUT_MS,
  signal, // Thêm signal để hỗ trợ cancel
}) {
  if (!Number.isInteger(timeoutMs) || timeoutMs < 1) {
    throw new RangeError('Thời hạn khởi tạo phải là số nguyên dương.');
  }
  if (!knowledgeData || !Array.isArray(knowledgeData.qaData)) {
    throw new TypeError('Dữ liệu kiến thức đóng gói không hợp lệ.');
  }
  if (!searchClient || typeof searchClient.searchDetailed !== 'function') {
    throw new TypeError('Knowledge Search client chưa được khởi tạo.');
  }

  await runStep(
    'environment',
    'Kiểm tra môi trường trình duyệt',
    () => {
      if (typeof window === 'undefined' || typeof indexedDB === 'undefined') {
        throw new Error('Demi cần chạy trong trình duyệt có hỗ trợ IndexedDB.');
      }
    },
    onProgress,
    timeoutMs,
    signal
  );

  const database = await runStep(
    'database',
    'Mở cơ sở dữ liệu kiến thức',
    () => openKnowledgeDatabase(),
    onProgress,
    timeoutMs,
    signal
  );

  await runStep(
    'repositories',
    'Đồng bộ kho gốc và khởi tạo kho cá nhân',
    async (stepSignal) => {
      const [migratedCustomCount, migratedLearnedCount] = await Promise.all([
        initializeCustomKnowledgeRepository({ baseSignature: baseDataSignature }),
        initializeLearnedKnowledgeRepository(),
      ]);
      throwIfAborted(stepSignal);

      await replaceKnowledgeSource('bundled', knowledgeData.qaData);
      throwIfAborted(stepSignal);

      const [customCount, learnedCount] = await Promise.all([
        getCustomKnowledgeCount(),
        getLearnedKnowledgeCount(),
      ]);
      if (customCount !== migratedCustomCount || learnedCount !== migratedLearnedCount) {
        throw new Error('Kiểm tra số lượng bản ghi sau khi khởi tạo repository không khớp.');
      }
    },
    onProgress,
    timeoutMs,
    signal
  );

  try {
    await runStep(
      'recovery',
      'Dọn các phiên khôi phục bị gián đoạn',
      () => cleanupIncompleteKnowledgeRestores(),
      onProgress,
      timeoutMs,
      signal
    );
  } catch (error) {
    if (signal?.aborted) throw error; // Nếu bị abort, văng lỗi ra ngoài ngay
    console.warn('Demi: không dọn được phiên restore cũ; dữ liệu đang hoạt động vẫn được giữ nguyên.', error);
    onProgress({
      name: 'recovery',
      label: 'Dọn các phiên khôi phục bị gián đoạn',
      status: 'warning',
    });
  }

  onProgress({
    name: 'search-worker',
    label: 'Khởi tạo client tìm kiếm; worker sẽ chạy khi cần',
    status: 'complete',
  });

  const [learnedPage, learnedTotal, reviewProposals] = await runStep(
    'local-state',
    'Đọc kiến thức và đề xuất rà soát',
    () => Promise.all([
      getLearnedKnowledgePage({ limit: 50 }),
      getLearnedKnowledgeCount(),
      getPendingLearnedKnowledgeReviews(),
    ]),
    onProgress,
    timeoutMs,
    signal
  );

  let embeddingMetadata;
  try {
    embeddingMetadata = await runStep(
      'embedding-metadata',
      'Đọc metadata embedding tùy chọn',
      () => getKnowledgeMetadata('pretrained-embedding-v1'),
      onProgress,
      timeoutMs,
      signal
    );
  } catch (error) {
    if (signal?.aborted) throw error;
    console.warn('Demi: không đọc được metadata embedding; tìm kiếm từ khóa vẫn khả dụng.', error);
    onProgress({
      name: 'embedding-metadata',
      label: 'Metadata embedding không khả dụng; tiếp tục với tìm kiếm ngoại tuyến',
      status: 'warning',
    });
  }

  return {
    databaseVersion: database.version,
    learnedRecords: learnedPage.records,
    learnedTotal,
    reviewProposals,
    embeddingMetadata,
  };
}

/**
 * @param {{
 *   knowledgeData: Record<string, unknown>,
 *   baseDataSignature: string,
 *   searchClientRef: { current: ReturnType<typeof createKnowledgeSearchClient> | null },
 *   indexReadyRef: { current: boolean },
 *   onInitialized: (result: any) => void,
 *   onFailure: (error: unknown) => void,
 * }} options
 */
export function useDemiBootstrap({
  knowledgeData,
  baseDataSignature,
  searchClientRef,
  indexReadyRef,
  onInitialized,
  onFailure,
}) {
  const [isDataLoading, setIsDataLoading] = useState(true);
  const [bootstrapProgress, setBootstrapProgress] = useState(null);
  const [dataLoadError, setDataLoadError] = useState('');
  const [bootstrapAttempt, setBootstrapAttempt] = useState(0);

  // Dùng useRef để lưu callback mới nhất, tránh việc useEffect chạy lại do callback thay đổi
  const onInitializedRef = useRef(onInitialized);
  const onFailureRef = useRef(onFailure);

  useEffect(() => {
    onInitializedRef.current = onInitialized;
    onFailureRef.current = onFailure;
  }, [onInitialized, onFailure]);

  useEffect(() => {
    const abortController = new AbortController();
    const { signal } = abortController;
    let cancelled = false;

    const searchClient = createKnowledgeSearchClient();
    searchClientRef.current = searchClient;

    setIsDataLoading(true);
    setDataLoadError('');

    initializeDemi({
      knowledgeData,
      baseDataSignature,
      searchClient,
      signal, // Truyền signal vào
      onProgress: (progress) => {
        if (!cancelled && !signal.aborted) setBootstrapProgress(progress);
      },
    })
      .then((result) => {
        if (cancelled || signal.aborted) return;
        onInitializedRef.current(result);
        setDataLoadError('');
        indexReadyRef.current = true;
      })
      .catch((error) => {
        if (cancelled || signal.aborted) return;

        console.warn('Demi: IndexedDB chưa sẵn sàng. Chỉ sử dụng dữ liệu gốc đã đóng gói; không nạp kho cá nhân vào RAM.', error);
        
        onFailureRef.current(error);
        
        // Cải thiện thông báo lỗi
        let errorMessage = 'Không thể khởi tạo kho dữ liệu cục bộ.';
        if (error instanceof Error) {
          if (error.name === 'SecurityError' || error.message.includes('blocked')) {
            errorMessage = 'Trình duyệt đang chặn IndexedDB (có thể do chế độ ẩn danh). Vui lòng tắt ẩn danh để lưu dữ liệu.';
          } else {
            errorMessage = error.message;
          }
        }
        setDataLoadError(errorMessage);
      })
      .finally(() => {
        if (!cancelled && !signal.aborted) setIsDataLoading(false);
      });

    return () => {
      cancelled = true;
      abortController.abort(); // Hủy tác vụ khi unmount hoặc re-run
      indexReadyRef.current = false;
      
      // Đảm bảo dispose an toàn
      if (searchClient && typeof searchClient.dispose === 'function') {
        searchClient.dispose();
      }
      if (searchClientRef.current === searchClient) {
        searchClientRef.current = null;
      }
    };
    // Loại bỏ onInitialized, onFailure khỏi dependency array vì đã dùng ref
  }, [baseDataSignature, bootstrapAttempt, indexReadyRef, knowledgeData, searchClientRef]);

  const retryBootstrap = useCallback(() => {
    setDataLoadError('');
    setBootstrapProgress(null);
    setIsDataLoading(true);
    setBootstrapAttempt((attempt) => attempt + 1);
  }, []);

  return {
    isDataLoading,
    setIsDataLoading,
    bootstrapProgress,
    dataLoadError,
    retryBootstrap,
  };
}
