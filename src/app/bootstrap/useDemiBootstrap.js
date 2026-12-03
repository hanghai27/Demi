import { useCallback, useEffect, useState } from 'react';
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

async function runStep(name, label, operation, onProgress, timeoutMs) {
  onProgress({ name, label, status: 'running' });
  let timer;
  try {
    const result = await Promise.race([
      Promise.resolve().then(operation),
      new Promise((_, reject) => {
        timer = setTimeout(
          () => reject(new Error(`Quá thời gian khi thực hiện bước: ${label}.`)),
          timeoutMs,
        );
      }),
    ]);
    onProgress({ name, label, status: 'complete' });
    return result;
  } catch (error) {
    onProgress({ name, label, status: 'error' });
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
  );

  const database = await runStep(
    'database',
    'Mở cơ sở dữ liệu kiến thức',
    openKnowledgeDatabase,
    onProgress,
    timeoutMs,
  );

  await runStep(
    'repositories',
    'Đồng bộ kho gốc và khởi tạo kho cá nhân',
    async () => {
      const [migratedCustomCount, migratedLearnedCount] = await Promise.all([
        initializeCustomKnowledgeRepository({ baseSignature: baseDataSignature }),
        initializeLearnedKnowledgeRepository(),
      ]);
      await replaceKnowledgeSource('bundled', knowledgeData.qaData);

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
  );

  try {
    await runStep(
      'recovery',
      'Dọn các phiên khôi phục bị gián đoạn',
      cleanupIncompleteKnowledgeRestores,
      onProgress,
      timeoutMs,
    );
  } catch (error) {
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
  );
  let embeddingMetadata;
  try {
    embeddingMetadata = await runStep(
      'embedding-metadata',
      'Đọc metadata embedding tùy chọn',
      () => getKnowledgeMetadata('pretrained-embedding-v1'),
      onProgress,
      timeoutMs,
    );
  } catch (error) {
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
 *   onInitialized: (result: {
 *     learnedRecords: Record<string, unknown>[],
 *     learnedTotal: number,
 *     reviewProposals: Record<string, unknown>[],
 *     embeddingMetadata?: { ready?: boolean, indexed?: number },
 *   }) => void,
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

  useEffect(() => {
    let cancelled = false;
    const searchClient = createKnowledgeSearchClient();
    searchClientRef.current = searchClient;

    initializeDemi({
      knowledgeData,
      baseDataSignature,
      searchClient,
      onProgress: (progress) => {
        if (!cancelled) setBootstrapProgress(progress);
      },
    }).then((result) => {
      if (cancelled) return;
      onInitialized(result);
      setDataLoadError('');
      indexReadyRef.current = true;
    }).catch((error) => {
      console.warn('Demi: IndexedDB chưa sẵn sàng. Chỉ sử dụng dữ liệu gốc đã đóng gói; không nạp kho cá nhân vào RAM.', error);
      if (!cancelled) {
        onFailure(error);
        setDataLoadError(error instanceof Error ? error.message : 'Không thể khởi tạo kho dữ liệu cục bộ.');
      }
    }).finally(() => {
      if (!cancelled) setIsDataLoading(false);
    });

    return () => {
      cancelled = true;
      indexReadyRef.current = false;
      searchClient.dispose();
      searchClientRef.current = null;
    };
  }, [
    baseDataSignature,
    bootstrapAttempt,
    indexReadyRef,
    knowledgeData,
    onFailure,
    onInitialized,
    searchClientRef,
  ]);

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
