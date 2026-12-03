import { useCallback, useEffect, useRef, useState } from 'react';
import ChatSidebar from './components/ChatSidebar';
import ChatWindow from './components/ChatWindow';
import LearningManager from './components/LearningManager';
import demiKnowledgeData from './data/demi-knowledge.json' with {
  type: 'json',
};
import {
  formatMessageTime,
  getNextStreamIndex,
  findBestAnswer,
  learnFromCommand,
  extractKeywords,
  validateLearnedKnowledge,
  calculateSimilarity,
} from './utils/chatbotEngine';
import {
  getKnowledgeReviewPage,
  getKnowledgeMetadata,
  getKnowledgeVersionPage,
  mergeKnowledgeHistory,
  replaceKnowledgeSource,
  searchKnowledgeCandidates,
  searchKnowledgeHybridCandidates,
} from './storage/knowledgeDatabase.js';
import {
  getAllLearnedKnowledge,
  getLearnedKnowledgeCount,
  getLearnedKnowledgePage,
  getPendingLearnedKnowledgeReviews,
  getLearnedKnowledgeVersions,
  createLearnedKnowledgeReviewProposal,
  initializeLearnedKnowledgeRepository,
  removeLearnedKnowledgeRecord,
  replaceAllLearnedKnowledge,
  resolveLearnedKnowledgeReview,
  saveLearnedKnowledgeRecord,
} from './storage/learnedKnowledgeRepository.js';
import {
  getAllCustomKnowledge,
  initializeCustomKnowledgeRepository,
  replaceAllCustomKnowledge,
} from './storage/customKnowledgeRepository.js';
import { createKnowledgeSearchClient } from './utils/knowledgeSearchClient.js';
import { createLLMClient } from './utils/llmClient.js';
import { DEFAULT_LLM_MODEL, DEFAULT_LLM_MODEL_ID, LLM_IDLE_UNLOAD_MS } from './llm/modelCatalog.js';
import {
  cleanupIncompleteKnowledgeRestores,
  createKnowledgeBackupStream,
  stageKnowledgeRestore,
  commitStagedKnowledgeRestore,
  discardStagedKnowledgeRestore,
} from './storage/knowledgeBackup.js';
import { MAX_KNOWLEDGE_PACK_BYTES } from './storage/knowledgePack.js';
import {
  clearChatHistory,
  saveCustomKnowledge,
  getKnowledgeOverrides,
  loadChatHistory,
  parseKnowledgeImport,
  saveChatHistory,
  loadLearnedKnowledge,
  saveLearnedKnowledge,
  saveLearningSettings,
  recordUnknownQuestion,
  recordLearningHistory,
  deleteLearningHistoryEntry,
  clearLearningHistory,
  createKnowledgeExportReport,
  resolveKnowledgeExportConflicts,
  loadUnknownQuestions,
  loadLearningHistory,
  loadLearningSettings,
  clearLearnedKnowledge,
  createLearningSnapshot,
  restoreLearningSnapshot,
  createFullBackup,
  parseFullBackup,
  restoreFullBackup,
  CUSTOM_KNOWLEDGE_KEY,
  LEARNED_KEY,
} from './utils/chatStorage';

const MAX_IMPORT_SIZE_BYTES = 32 * 1024 * 1024;

async function loadLearnedKnowledgeOverview() {
  const [page, total] = await Promise.all([
    getLearnedKnowledgePage({ limit: 50 }),
    getLearnedKnowledgeCount(),
  ]);
  return { records: page.records, total };
}

async function loadKnowledgeHistoryBackup() {
  const [versions, reviews] = await Promise.all([
    (async () => {
      const records = [];
      let afterKey = null;
      while (true) {
        const page = await getKnowledgeVersionPage({ afterKey, limit: 500 });
        records.push(...page.records);
        if (!page.hasMore) return records;
        afterKey = page.nextCursor;
      }
    })(),
    (async () => {
      const records = [];
      let afterId = null;
      while (true) {
        const page = await getKnowledgeReviewPage({ afterId, limit: 500 });
        records.push(...page.records);
        if (!page.hasMore) return records;
        afterId = page.nextCursor;
      }
    })(),
  ]);
  return { versions, reviews };
}

function downloadJsonFile(data, fileName) {
  const file = new Blob([JSON.stringify(data, null, 2)], {
    type: 'application/json',
  });
  const fileUrl = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = fileUrl;
  link.download = fileName;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(fileUrl), 1000);
}

export default function App() {
  const [messages, setMessages] = useState(() => loadChatHistory());
  const [knowledgeSnapshot, setKnowledgeSnapshot] = useState(() => {
    return { data: demiKnowledgeData, signature: JSON.stringify(demiKnowledgeData) };
  });
  const { data: knowledgeData, signature: baseDataSignature } =
    knowledgeSnapshot;
  const [learnedKnowledge, setLearnedKnowledge] = useState([]);
  const [learnedTotal, setLearnedTotal] = useState(0);
  const [reviewProposals, setReviewProposals] = useState([]);
  const [inputDraft, setInputDraft] = useState('');
  const [showLearningManager, setShowLearningManager] = useState(false);
  const [unknownQuestions, setUnknownQuestions] = useState(() => loadUnknownQuestions());
  const [learningHistory, setLearningHistory] = useState(() => loadLearningHistory());
  const [learningCount, setLearningCount] = useState(() => {
    const storedLearningCount = Number(loadLearningSettings().learningCount);
    return Number.isSafeInteger(storedLearningCount) && storedLearningCount >= 0
      ? storedLearningCount
      : 0;
  });
  const [embeddingState, setEmbeddingState] = useState({ status: 'not-installed', progress: null, error: '' });
  const [llmState, setLLMState] = useState({ status: 'not-loaded', progress: null, error: '', modelId: DEFAULT_LLM_MODEL_ID, device: null, dtype: null, cached: null });
  const [exportReview, setExportReview] = useState(null);
  const [isDataLoading, setIsDataLoading] = useState(true);
  const [isTyping, setIsTyping] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const knowledgeImportInputRef = useRef(null);
  const backupImportInputRef = useRef(null);
  const streamBackupInputRef = useRef(null);
  const knowledgePackInputRef = useRef(null);
  const thinkingTimerRef = useRef(null);
  const streamingTimerRef = useRef(null);
  const activeBotIdRef = useRef(null);
  const searchClientRef = useRef(null);
  const llmClientRef = useRef(null);
  const llmIdleTimerRef = useRef(null);
  const llmGenerationRef = useRef(0);
  const indexReadyRef = useRef(false);

  const refreshLearnedKnowledge = async () => {
    const { records, total } = await loadLearnedKnowledgeOverview();
    setLearnedKnowledge(records);
    setLearnedTotal(total);
    return { records, total };
  };

  const refreshReviewProposals = async () => {
    const proposals = await getPendingLearnedKnowledgeReviews();
    setReviewProposals(proposals);
    return proposals;
  };

  const syncKnowledgeSource = useCallback(async (source, records) => {
    try {
      await replaceKnowledgeSource(source, records);
      return true;
    } catch (error) {
      indexReadyRef.current = false;
      console.warn(`Demi: không đồng bộ được nguồn kiến thức "${source}". Đã chuyển sang tìm kiếm dự phòng.`, error);
      return false;
    }
  }, []);

  const clearAllTimers = useCallback(() => {
    if (thinkingTimerRef.current) {
      clearTimeout(thinkingTimerRef.current);
      thinkingTimerRef.current = null;
    }
    if (streamingTimerRef.current) {
      clearInterval(streamingTimerRef.current);
      streamingTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => clearAllTimers();
  }, [clearAllTimers]);

  useEffect(() => {
    const client = createLLMClient({
      onRuntimeChanged: ({ device, dtype }) => {
        setLLMState((current) => ({ ...current, device, dtype }));
      },
    });
    llmClientRef.current = client;
    return () => {
      if (llmIdleTimerRef.current) clearTimeout(llmIdleTimerRef.current);
      client.dispose();
      llmClientRef.current = null;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    const searchClient = createKnowledgeSearchClient();
    searchClientRef.current = searchClient;

    Promise.all([
      replaceKnowledgeSource('bundled', knowledgeData.qaData),
      initializeCustomKnowledgeRepository({
        baseSignature: baseDataSignature,
      }),
      initializeLearnedKnowledgeRepository(),
      cleanupIncompleteKnowledgeRestores().catch((error) => {
        console.warn('Demi: không dọn được phiên restore cũ; dữ liệu đang hoạt động vẫn được giữ nguyên.', error);
        return 0;
      }),
    ]).then(async () => {
      const [{ records: learnedRecords, total: learnedCount }, proposals] = await Promise.all([
        loadLearnedKnowledgeOverview(),
        getPendingLearnedKnowledgeReviews(),
      ]);
      const embeddingMetadata = await getKnowledgeMetadata('pretrained-embedding-v1').catch(() => null);
      if (cancelled) return;
      setLearnedKnowledge(learnedRecords);
      setLearnedTotal(learnedCount);
      setReviewProposals(proposals);
      if (embeddingMetadata?.ready) {
        setEmbeddingState({
          status: 'ready',
          progress: { stage: 'complete', processed: embeddingMetadata.indexed || 0, total: embeddingMetadata.indexed || 0 },
          error: '',
        });
      }
      indexReadyRef.current = true;
    }).catch((error) => {
      console.warn('Demi: IndexedDB chưa sẵn sàng. Chỉ sử dụng dữ liệu gốc đã đóng gói; không nạp kho cá nhân vào RAM.', error);
      if (!cancelled) {
        setLearnedKnowledge([]);
        setLearnedTotal(0);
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
  }, [baseDataSignature, knowledgeData.qaData]);

  // Tránh ghi localStorage ở mỗi nhịp đánh máy; lưu sau khi phản hồi hoàn tất.
  useEffect(() => {
    if (isStreaming) {
      return;
    }

    if (messages.length === 0) {
      clearChatHistory();
      return;
    }
    saveChatHistory(messages);
  }, [messages, isStreaming]);

  const scheduleLLMIdleUnload = useCallback(() => {
    if (llmIdleTimerRef.current) clearTimeout(llmIdleTimerRef.current);
    llmIdleTimerRef.current = setTimeout(async () => {
      try {
        await llmClientRef.current?.unload();
        setLLMState((current) => ['loaded', 'error'].includes(current.status)
          ? { ...current, status: 'not-loaded', progress: null }
          : current);
      } catch (error) {
        console.warn('Demi: không thể tự giải phóng bộ nhớ mô hình.', error);
      }
    }, LLM_IDLE_UNLOAD_MS);
  }, []);

  const stopStreamingCleanly = useCallback(() => {
    clearAllTimers();
    llmGenerationRef.current += 1;
    if (llmIdleTimerRef.current) {
      clearTimeout(llmIdleTimerRef.current);
      llmIdleTimerRef.current = null;
    }
    if (llmClientRef.current && ['loaded', 'generating', 'error'].includes(llmState.status)) {
      if (llmState.status === 'generating') {
        llmClientRef.current.stop().catch(() => {});
        setLLMState((current) => ({ ...current, status: 'loaded' }));
      }
      scheduleLLMIdleUnload();
    }
    const activeId = activeBotIdRef.current;
    if (activeId) {
      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === activeId ? { ...msg, isStreaming: false } : msg
        )
      );
      activeBotIdRef.current = null;
    }
    setIsTyping(false);
    setIsStreaming(false);
  }, [clearAllTimers, llmState.status, scheduleLLMIdleUnload]);

  const startTypewriterReply = useCallback(
    (fullText, metadata = {}) => {
      const botId = `bot-${Date.now()}`;
      const timestamp = formatMessageTime(new Date());
      activeBotIdRef.current = botId;

      const prefersReducedMotion =
        typeof window !== 'undefined' &&
        window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

      if (prefersReducedMotion) {
        setMessages((prev) => [
          ...prev,
          { id: botId, sender: 'bot', text: fullText, time: timestamp, isStreaming: false, ...metadata },
        ]);
        activeBotIdRef.current = null;
        setIsTyping(false);
        setIsStreaming(false);
        return;
      }

      setIsTyping(false);
      setIsStreaming(true);

      let cursor = getNextStreamIndex(fullText.length, 0, 3);
      setMessages((prev) => [
        ...prev,
        {
          id: botId,
          sender: 'bot',
          text: fullText.slice(0, cursor),
          time: timestamp,
          isStreaming: cursor < fullText.length,
          ...metadata,
        },
      ]);

      if (cursor >= fullText.length) {
        activeBotIdRef.current = null;
        setIsStreaming(false);
        return;
      }

      streamingTimerRef.current = setInterval(() => {
        cursor = getNextStreamIndex(fullText.length, cursor, 3);
        const done = cursor >= fullText.length;

        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === botId
              ? {
                  ...msg,
                  text: fullText.slice(0, cursor),
                  isStreaming: !done,
                }
              : msg
          )
        );

        if (done) {
          clearAllTimers();
          activeBotIdRef.current = null;
          setIsStreaming(false);
        }
      }, 20);
    },
    [clearAllTimers]
  );

  const appendBotReply = (text) => {
    setMessages((prev) => [
      ...prev,
      {
        id: `bot-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        sender: 'bot',
        text,
        time: formatMessageTime(new Date()),
        isStreaming: false,
      },
    ]);
  };

  const handleLearnCommand = async (payload) => {
    // Duplicate detection spans the full source, but this read happens only on
    // an explicit learning action, never during application startup.
    const allLearned = await getAllLearnedKnowledge();
    const result = learnFromCommand(payload, allLearned);

    if (!result.ok) {
      appendBotReply(result.error);
      return;
    }

    if (result.reviewRequired) {
      try {
        await createLearnedKnowledgeReviewProposal({
          recordId: result.duplicate.id,
          proposedRecord: result.entry,
          similarity: result.similarity,
        });
        await refreshReviewProposals();
        appendBotReply('Đã tạo đề xuất rà soát vì nội dung gần trùng. Kiến thức hiện tại vẫn được giữ nguyên; hãy mở Quản lý học tập để chấp thuận hoặc từ chối.');
      } catch (error) {
        appendBotReply('Không tạo được đề xuất rà soát: ' +
          (error instanceof Error ? error.message : 'Lỗi không xác định.'));
      }
      return;
    }

    const before = createLearningSnapshot();
    try {
      await saveLearnedKnowledgeRecord(result.entry);
    } catch (error) {
      appendBotReply(
        'Không lưu được kiến thức vào IndexedDB: ' +
        (error instanceof Error ? error.message : 'Lỗi không xác định.')
      );
      return;
    }

    const nextLearned = [result.entry, ...allLearned];
    const legacyMirrorSaved = saveLearnedKnowledge(nextLearned);
    await refreshLearnedKnowledge();
    const currentLearningCount = Number(loadLearningSettings().learningCount);
    const nextLearningCount = Number.isSafeInteger(currentLearningCount) && currentLearningCount >= 0
      ? currentLearningCount + 1
      : 1;
    const countSaved = saveLearningSettings({
      ...loadLearningSettings(),
      learningCount: nextLearningCount,
    });
    setLearningCount(nextLearningCount);
    const historySaved = recordLearningHistory({
      action: 'learn',
      id: result.entry.id,
      question: result.entry.question,
      before,
    });
    setLearningHistory(loadLearningHistory());
    const successMessage = 'Đã học câu hỏi mới thành công! Kiến thức được sử dụng ngay.';
    const persistenceWarnings = [];
    if (!legacyMirrorSaved) persistenceWarnings.push('bản sao tương thích localStorage chưa cập nhật');
    if (!historySaved) persistenceWarnings.push('không lưu được lịch sử thao tác');
    if (!countSaved) persistenceWarnings.push('không lưu được bộ đếm lượt học');
    appendBotReply(
      persistenceWarnings.length
        ? `${successMessage} Lưu ý: ${persistenceWarnings.join(' và ')}.`
        : successMessage
    );
  };

  const handleResolveReviewProposal = async (proposalId, decision) => {
    const before = createLearningSnapshot();
    try {
      const result = await resolveLearnedKnowledgeReview(proposalId, decision);
      await refreshReviewProposals();
      if (result?.status === 'stale') {
        appendBotReply('Đề xuất đã cũ vì kiến thức gốc thay đổi. Không có dữ liệu nào bị ghi đè; hãy tạo đề xuất mới.');
        return false;
      }
      if (result?.status === 'rejected') {
        appendBotReply('Đã từ chối đề xuất. Kiến thức hiện tại không thay đổi.');
        return true;
      }
      if (result?.status !== 'accepted') {
        appendBotReply('Không thể hoàn tất rà soát đề xuất.');
        return false;
      }

      const nextLearned = await getAllLearnedKnowledge();
      const mirrorSaved = saveLearnedKnowledge(nextLearned);
      await refreshLearnedKnowledge();
      const historySaved = recordLearningHistory({
        action: 'update',
        id: result.record.id,
        question: result.record.question,
        before,
      });
      setLearningHistory(loadLearningHistory());
      const nextLearningCount = learningCount + 1;
      saveLearningSettings({ ...loadLearningSettings(), learningCount: nextLearningCount });
      setLearningCount(nextLearningCount);
      appendBotReply(
        mirrorSaved && historySaved
          ? 'Đã chấp thuận đề xuất. Phiên bản cũ vẫn được giữ trong lịch sử.'
          : 'Đã chấp thuận và lưu phiên bản mới. Một bản sao tương thích hoặc lịch sử thao tác chưa được cập nhật.'
      );
      return true;
    } catch (error) {
      appendBotReply('Không thể xử lý đề xuất: ' +
        (error instanceof Error ? error.message : 'Lỗi không xác định.'));
      return false;
    }
  };

  const handleLoadLearnedVersions = async (recordId) =>
    getLearnedKnowledgeVersions(recordId);

  const handleRestoreLearnedVersion = async (version) => {
    const before = createLearningSnapshot();
    try {
      await saveLearnedKnowledgeRecord({
        ...version.content,
        id: version.recordId,
        status: 'approved',
        updatedAt: new Date().toISOString(),
      });
      const nextLearned = await getAllLearnedKnowledge();
      const mirrorSaved = saveLearnedKnowledge(nextLearned);
      await refreshLearnedKnowledge();
      const historySaved = recordLearningHistory({
        action: 'restore',
        id: version.recordId,
        question: version.content.question,
        before,
      });
      setLearningHistory(loadLearningHistory());
      if (!mirrorSaved || !historySaved) {
        appendBotReply('Đã khôi phục thành phiên bản mới; một bản sao tương thích hoặc lịch sử thao tác chưa được cập nhật.');
      }
      return true;
    } catch (error) {
      appendBotReply('Không thể khôi phục phiên bản: ' +
        (error instanceof Error ? error.message : 'Lỗi không xác định.'));
      return false;
    }
  };

  const handleBackupExport = async () => {
    try {
      const [customEntries, learnedEntries, knowledgeHistory] = await Promise.all([
        getAllCustomKnowledge(),
        getAllLearnedKnowledge(),
        loadKnowledgeHistoryBackup(),
      ]);
      const backup = createFullBackup(knowledgeData, undefined, {
        [CUSTOM_KNOWLEDGE_KEY]: customEntries,
        [LEARNED_KEY]: learnedEntries,
      }, knowledgeHistory);
      downloadJsonFile(backup, 'demi-backup.json');
      appendBotReply('Đã tạo backup Demi đầy đủ: dữ liệu gốc, kiến thức đã học, kho tùy chỉnh, hội thoại, câu hỏi chưa biết, lịch sử và cài đặt.');
    } catch (error) {
      appendBotReply(`Không tạo được backup: ${error instanceof Error ? error.message : 'Lỗi không xác định.'}`);
    }
  };

  const handleStreamingBackupExport = async () => {
    try {
      const filePicker = /** @type {any} */ (window);
      if (typeof filePicker.showSaveFilePicker !== 'function') {
        throw new Error('Trình duyệt chưa hỗ trợ ghi tệp streaming trực tiếp. Hãy dùng Chrome hoặc Edge bản mới.');
      }
      const handle = await filePicker.showSaveFilePicker({
        suggestedName: 'demi-knowledge-backup.ndjson',
        types: [{ description: 'Demi streaming backup', accept: { 'application/x-ndjson': ['.ndjson'] } }],
      });
      const writable = await handle.createWritable();
      await createKnowledgeBackupStream().pipeTo(writable);
      appendBotReply('Đã xuất backup streaming cho toàn bộ kho kiến thức IndexedDB và xác minh checksum từng chunk.');
    } catch (error) {
      if (error?.name === 'AbortError') return;
      appendBotReply(`Không tạo được backup streaming: ${error instanceof Error ? error.message : 'Lỗi không xác định.'}`);
    }
  };

  const handleStreamingBackupImportButtonClick = () => streamBackupInputRef.current?.click();

  const handleStreamingBackupImport = async (event) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file) return;
    let staged;
    try {
      staged = await stageKnowledgeRestore(file);
      const confirmed = window.confirm(
        `Đã kiểm tra backup streaming.\n- Bản ghi và lịch sử: ${staged.records}\n- Chunk: ${staged.chunks}\n- SHA-256 root: ${staged.rootChecksum}\n\nKhôi phục thay bản ghi kiến thức hiện tại; lịch sử phiên bản và rà soát trong backup được bổ sung, còn lịch sử sẵn có được giữ lại. Tiếp tục?`
      );
      if (!confirmed) {
        await discardStagedKnowledgeRestore(staged.restoreId);
        return;
      }
      await commitStagedKnowledgeRestore(staged.restoreId);
      await refreshLearnedKnowledge();
      appendBotReply('Đã khôi phục kho kiến thức từ backup streaming trong một transaction nguyên tử. Lịch sử phiên bản và đề xuất rà soát được giữ lại hoặc bổ sung, không bị xóa.');
    } catch (error) {
      if (staged?.restoreId) await discardStagedKnowledgeRestore(staged.restoreId).catch(() => {});
      appendBotReply(`Không khôi phục được backup streaming; dữ liệu đang hoạt động được giữ nguyên: ${error instanceof Error ? error.message : 'Lỗi không xác định.'}`);
    } finally {
      input.value = '';
    }
  };

  const handleBackupImportButtonClick = () => backupImportInputRef.current?.click();

  const handleBackupImport = async (event) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file) return;
    try {
      if (file.size > MAX_IMPORT_SIZE_BYTES) throw new Error('Tệp vượt quá giới hạn 32 MB.');
      const backup = parseFullBackup(await file.text());
      const confirmed = window.confirm(
        `Khôi phục backup Demi phiên bản ${backup.schemaVersion}?\\n- Kiến thức gốc: ${backup.bundledKnowledge.qaData.length}\\n- Kiến thức đã học: ${Array.isArray(backup.storage.custom_learned) ? backup.storage.custom_learned.length : 0}\\n- Câu hỏi chưa biết: ${Array.isArray(backup.storage.custom_unknown_questions) ? backup.storage.custom_unknown_questions.length : 0}\\n- Hội thoại: ${Array.isArray(backup.storage['demi_atgt_chat_history_v1']) ? backup.storage['demi_atgt_chat_history_v1'].length : 0}\\n- Phiên bản kiến thức: ${backup.knowledgeHistory.versions.length}\\n- Đề xuất rà soát: ${backup.knowledgeHistory.reviews.length}\\n\\nDữ liệu hiện tại sẽ được thay bằng dữ liệu trong backup; lịch sử đã có được giữ và gộp. Bạn muốn tiếp tục?`
      );
      if (!confirmed) return;
      const signature = JSON.stringify(backup.bundledKnowledge);
      const restoredCustom = backup.storage[CUSTOM_KNOWLEDGE_KEY] ?? [];
      const restoredLearned = backup.storage[LEARNED_KEY] ?? [];
      const [previousCustom, previousLearned] = await Promise.all([
        getAllCustomKnowledge(),
        getAllLearnedKnowledge(),
      ]);

      try {
        await Promise.all([
          replaceAllCustomKnowledge(restoredCustom),
          replaceAllLearnedKnowledge(restoredLearned),
        ]);
        await mergeKnowledgeHistory(backup.knowledgeHistory);
        if (!restoreFullBackup(backup)) {
          throw new Error('Không thể ghi dữ liệu backup vào bộ nhớ trình duyệt.');
        }
      } catch (restoreError) {
        const rollback = await Promise.allSettled([
          replaceAllCustomKnowledge(previousCustom),
          replaceAllLearnedKnowledge(previousLearned),
        ]);
        if (rollback.some((result) => result.status === 'rejected')) {
          throw new Error(
            `Khôi phục backup thất bại và không thể khôi phục đầy đủ dữ liệu IndexedDB cũ. ` +
            `Lỗi khôi phục: ${restoreError instanceof Error ? restoreError.message : 'Lỗi không xác định.'}`,
            { cause: restoreError }
          );
        }
        throw restoreError;
      }

      setKnowledgeSnapshot({ data: backup.bundledKnowledge, signature });
      const customRecords = await getAllCustomKnowledge();
      void syncKnowledgeSource('bundled', backup.bundledKnowledge.qaData);
      void syncKnowledgeSource('custom', customRecords);
      setMessages(loadChatHistory());
      await refreshLearnedKnowledge();
      setUnknownQuestions(loadUnknownQuestions());
      setLearningHistory(loadLearningHistory());
      const count = Number(loadLearningSettings().learningCount);
      setLearningCount(Number.isSafeInteger(count) && count >= 0 ? count : 0);
      setExportReview(null);
      appendBotReply('Đã khôi phục backup Demi thành công. Toàn bộ dữ liệu được nạp lại và vẫn có thể sử dụng khi không có kết nối mạng.');
    } catch (error) {
      appendBotReply(`Không nhập được backup: ${error instanceof Error ? error.message : 'Lỗi không xác định.'}`);
    } finally {
      input.value = '';
    }
  };

  const handleKnowledgeImport = async (event) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file) {
      return;
    }

    try {
      if (file.size > MAX_IMPORT_SIZE_BYTES) {
        throw new Error('Tệp vượt quá giới hạn 32 MB.');
      }

      const importedEntries = parseKnowledgeImport(await file.text());
      const updatedKnowledge = getKnowledgeOverrides(
        knowledgeData.qaData,
        importedEntries
      );

      await replaceAllCustomKnowledge(updatedKnowledge);
      const customRecords = await getAllCustomKnowledge();
      const indexed = await syncKnowledgeSource('custom', customRecords);
      if (!indexed) throw new Error('Dữ liệu đã lưu nhưng chưa thể cập nhật chỉ mục tìm kiếm.');
      const legacyMirrorSaved = saveCustomKnowledge(
        updatedKnowledge,
        undefined,
        baseDataSignature
      );
      appendBotReply(
        `Đã nhập ${importedEntries.length} mục và đồng bộ kho dữ liệu cục bộ${legacyMirrorSaved ? '' : ' (bản sao localStorage tương thích chưa cập nhật)'}; dùng Export Backup để bảo vệ dữ liệu.`
      );
    } catch (error) {
      const message =
        error instanceof Error ? error.message : 'Lỗi không xác định.';
      appendBotReply(`Không nhập được dữ liệu: ${message}`);
    } finally {
      input.value = '';
    }
  };

  const handleKnowledgePackImportButtonClick = () => {
    knowledgePackInputRef.current?.click();
  };

  const handleKnowledgePackImport = async (event) => {
    const input = event.currentTarget;
    const files = Array.from(input.files || []);
    if (!files.length) return;

    try {
      const manifestFile = files.find((file) =>
        /(^|\\.)manifest\\.json$/i.test(file.name)
      ) || files.find((file) => file.name.toLowerCase().endsWith('.json'));
      const dataFile = files.find((file) => file.name.toLowerCase().endsWith('.jsonl'));

      if (!manifestFile || !dataFile) {
        throw new Error('Chọn đồng thời tệp manifest.json và tệp dữ liệu .jsonl.');
      }
      if (manifestFile.size + dataFile.size > MAX_KNOWLEDGE_PACK_BYTES) {
        throw new Error(`Tổng dung lượng gói vượt ${MAX_KNOWLEDGE_PACK_BYTES / 1024 / 1024} MB.`);
      }

      setIsDataLoading(true);
      const manifest = JSON.parse(await manifestFile.text());
      if (!indexReadyRef.current || !searchClientRef.current) {
        throw new Error('Kho tìm kiếm cục bộ chưa sẵn sàng. Hãy tải lại ứng dụng trước khi cài gói.');
      }
      const result = await searchClientRef.current.installPack(manifest, dataFile);
      appendBotReply(
        `Đã cài gói kiến thức "${result.packId}" với ${result.written.toLocaleString('vi-VN')} bản ghi. Gói được lưu cục bộ và có thể tìm kiếm ngay trên thiết bị.`
      );
    } catch (error) {
      appendBotReply(
        `Không cài được gói kiến thức: ${error instanceof Error ? error.message : 'Lỗi không xác định.'}`
      );
    } finally {
      setIsDataLoading(false);
      input.value = '';
    }
  };

  const getExportEntries = async () => {
    const [learnedEntries, customEntries] = await Promise.all([
      getAllLearnedKnowledge(),
      getAllCustomKnowledge(),
    ]);
    return [
      ...learnedEntries,
      ...customEntries.map((item) => ({
        id: item.id,
        question: (item.keywords || []).join(' '),
        keywords: item.keywords || [],
        answer: item.answer,
      })),
    ];
  };

  const exportKnowledge = async () => {
    const entries = await getExportEntries();
    const report = createKnowledgeExportReport(knowledgeData, entries);

    if (report.conflicts.length > 0) {
      setExportReview(report);
      setShowLearningManager(true);
      return false;
    }

    const {
      original,
      learned,
      added,
      duplicates,
      conflicts,
      total,
    } = report.stats;

    const confirmed = window.confirm(
      `Thống kê Export\n- Bản ghi gốc: ${original}\n- Bản ghi đã học: ${learned}\n- Bản ghi mới: ${added}\n- Bản ghi trùng đã xử lý: ${duplicates}\n- Xung đột: ${conflicts}\n- Tổng sau hợp nhất: ${total}\n\nBạn muốn tiếp tục tải JSON?`
    );
    if (!confirmed) return false;

    downloadJsonFile(report.data, 'demi-knowledge.json');
    return true;
  };

  const resolveExport = async (choices) => {
    const entries = await getExportEntries();
    const report = resolveKnowledgeExportConflicts(knowledgeData, entries, choices);

    if (report.conflicts.length > 0) {
      setExportReview(report);
      return;
    }

    const { original, learned, added, duplicates, skipped, total } = report.stats;
    const confirmed = window.confirm(
      `Đã xử lý xung đột.\nBản ghi gốc: ${original} · Đã học: ${learned} · Mới: ${added} · Trùng: ${duplicates} · Bỏ qua: ${skipped} · Tổng: ${total}\nTải demi-knowledge.json?`
    );
    if (!confirmed) return;

    downloadJsonFile(report.data, 'demi-knowledge.json');
    setExportReview(null);
    setShowLearningManager(false);
  };

  const handleRestoreLearning = async (snapshot) => {
    const before = createLearningSnapshot();
    if (!restoreLearningSnapshot(snapshot)) {
      appendBotReply('Không thể khôi phục dữ liệu học.');
      return;
    }

    const restoredLearned = loadLearnedKnowledge();
    try {
      await replaceAllLearnedKnowledge(restoredLearned);
    } catch (error) {
      appendBotReply('Khôi phục localStorage thành công nhưng không đồng bộ được IndexedDB: ' +
        (error instanceof Error ? error.message : 'Lỗi không xác định.'));
      return;
    }
    await refreshLearnedKnowledge();
    setUnknownQuestions(loadUnknownQuestions());
    setLearningHistory(loadLearningHistory());
    recordLearningHistory({
      action: 'restore',
      question: 'Khôi phục bản sao lưu học tập',
      before,
    });
    setLearningHistory(loadLearningHistory());
  };

  const handleDeleteHistoryEntry = (index) => {
    if (!deleteLearningHistoryEntry(index)) {
      appendBotReply('Không thể xóa mục lịch sử. Dữ liệu lưu trữ có thể không hợp lệ.');
      return false;
    }
    setLearningHistory(loadLearningHistory());
    return true;
  };

  const handleClearLearningHistory = () => {
    if (!clearLearningHistory()) {
      appendBotReply('Không thể xóa lịch sử học. Dữ liệu lưu trữ có thể không hợp lệ.');
      return false;
    }
    setLearningHistory([]);
    appendBotReply('Đã xóa toàn bộ lịch sử thao tác. Kiến thức đã học và câu hỏi chưa biết vẫn được giữ nguyên.');
    return true;
  };

  const handleEditLearned = async (id, patch) => {
    const question = typeof patch?.question === 'string' ? patch.question.trim() : '';
    const answer = typeof patch?.answer === 'string' ? patch.answer.trim() : '';
    const validation = validateLearnedKnowledge({ question, answer });
    if (!validation.valid) {
      appendBotReply(validation.error);
      return false;
    }

    const allLearned = await getAllLearnedKnowledge();
    const duplicate = allLearned.find((item) =>
      item.id !== id &&
      calculateSimilarity(question, item.question) >= 0.58
    );
    if (duplicate) {
      appendBotReply(`Câu hỏi này gần trùng với kiến thức “${duplicate.question}”. Hãy chỉnh sửa mục đã có để tránh tạo hai câu trả lời cạnh tranh.`);
      return false;
    }

    const before = createLearningSnapshot();
    const updatedEntry = allLearned.find((item) => item.id === id);
    if (!updatedEntry) return false;
    const nextEntry = {
      ...updatedEntry,
      question,
      answer,
      keywords: extractKeywords(question),
      updatedAt: new Date().toISOString(),
    };
    try {
      await saveLearnedKnowledgeRecord(nextEntry);
    } catch (error) {
      appendBotReply('Không lưu được thay đổi vào IndexedDB: ' +
        (error instanceof Error ? error.message : 'Lỗi không xác định.'));
      return false;
    }
    const nextLearned = allLearned.map((item) => item.id === id ? nextEntry : item);
    const legacyMirrorSaved = saveLearnedKnowledge(nextLearned);
    await refreshLearnedKnowledge();
    const historySaved = recordLearningHistory({ action: 'edit', id, question, before });
    setLearningHistory(loadLearningHistory());
    if (!legacyMirrorSaved) appendBotReply('Đã lưu kiến thức trong IndexedDB nhưng bản sao tương thích localStorage chưa cập nhật.');
    if (!historySaved) appendBotReply('Đã lưu kiến thức nhưng không ghi được lịch sử thao tác.');
    return true;
  };

  const handleDeleteLearned = async (id) => {
    const item = learnedKnowledge.find((entry) => entry.id === id);
    const before = createLearningSnapshot();

    try {
      await removeLearnedKnowledgeRecord(id);
    } catch (error) {
      appendBotReply('Không thể xóa kiến thức khỏi IndexedDB: ' +
        (error instanceof Error ? error.message : 'Lỗi không xác định.'));
      return;
    }

    const remainingLearned = (await getAllLearnedKnowledge()).filter((entry) => entry.id !== id);
    const legacyMirrorSaved = saveLearnedKnowledge(remainingLearned);
    await refreshLearnedKnowledge();
    const historySaved = recordLearningHistory({
      action: 'delete',
      id,
      question: item?.question,
      before,
    });
    setLearningHistory(loadLearningHistory());
    if (!legacyMirrorSaved) appendBotReply('Đã xóa kiến thức trong IndexedDB nhưng bản sao tương thích localStorage chưa cập nhật.');
    if (!historySaved) appendBotReply('Đã xóa kiến thức nhưng không ghi được lịch sử thao tác.');
  };

  const handleClearLearned = async () => {
    const before = createLearningSnapshot();
    try {
      await replaceAllLearnedKnowledge([]);
    } catch (error) {
      appendBotReply('Không thể xóa kho kiến thức trong IndexedDB: ' +
        (error instanceof Error ? error.message : 'Lỗi không xác định.'));
      return;
    }

    clearLearnedKnowledge();
    setLearnedKnowledge([]);
    setLearnedTotal(0);
    setUnknownQuestions([]);
    const historySaved = recordLearningHistory({
      action: 'clear',
      question: 'Xóa toàn bộ dữ liệu học',
      before,
    });
    setLearningHistory(loadLearningHistory());
    setExportReview(null);
    appendBotReply(
      historySaved
        ? 'Đã xóa toàn bộ dữ liệu học trên trình duyệt.'
        : 'Đã xóa dữ liệu học nhưng không lưu được lịch sử thao tác.'
    );
  };

  const handleImportButtonClick = () => {
    appendBotReply(
      'Chọn tệp JSON kho kiến thức Demi có đủ suggestedQuestions và qaData để nhập.'
    );
    knowledgeImportInputRef.current?.click();
  };

  const handleExportButtonClick = async () => {
    try {
      if (await exportKnowledge()) {
        appendBotReply(
          'Đã xuất kho kiến thức Demi. Hãy kiểm tra nội dung trước khi cập nhật dự án.'
        );
      }
    } catch (error) {
      const message =
        error instanceof Error ? error.message : 'Lỗi không xác định.';
      appendBotReply(`Không xuất được dữ liệu: ${message}`);
    }
  };

  const handleSendMessage = (rawText) => {
    const cleanText = rawText.trim();
    if (!cleanText || isTyping || isStreaming || isDataLoading) return;

    const userMsg = {
      id: `user-${Date.now()}`,
      sender: 'user',
      text: cleanText,
      time: formatMessageTime(new Date()),
    };
    setMessages((prev) => [...prev, userMsg]);

    const command = cleanText.match(/^\/([a-z]+)(?:\s|$)/i)?.[1]?.toLowerCase();
    if (command) {
      clearAllTimers();
      setIsTyping(false);
      setIsStreaming(false);
      if (command === 'help' || command === 'lenh') {
        appendBotReply(
          'Lệnh hỗ trợ:\n/learn [câu hỏi] | [câu trả lời]\n/import — chọn demi-knowledge.json; đồng bộ kho kiến thức\n/export — tải dữ liệu kiến thức đã hợp nhất\n\nDùng mục Học tập để sao lưu hoặc khôi phục dữ liệu.\n/help — xem hướng dẫn\n\nDữ liệu /learn được lưu trong trình duyệt hiện tại. Muốn cập nhật dữ liệu đóng gói, hãy /export, kiểm tra nội dung rồi cập nhật dự án.'
        );
      } else if (command === 'learn') {
        handleLearnCommand(cleanText.slice(command.length + 1).trim());
      } else if (command === 'import') {
        handleImportButtonClick();
      } else if (command === 'export') {
        handleExportButtonClick();
      } else {
        appendBotReply('Không nhận diện được lệnh. Gõ /help để xem lệnh hỗ trợ.');
      }
      return;
    }

    if (llmIdleTimerRef.current) {
      clearTimeout(llmIdleTimerRef.current);
      llmIdleTimerRef.current = null;
    }
    setIsTyping(true);
    clearAllTimers();
    thinkingTimerRef.current = setTimeout(async () => {
      let result;
      let retrievedContext;
      try {
        if (indexReadyRef.current && searchClientRef.current) {
          const searchResult = await searchClientRef.current.searchDetailed(cleanText);
          result = searchResult.result;
          retrievedContext = searchResult.candidates || [];
        } else {
          const candidates = await searchKnowledgeHybridCandidates(cleanText);
          result = findBestAnswer(cleanText, candidates);
          retrievedContext = candidates.slice(0, 3);
        }
      } catch (error) {
        console.warn('Demi: tìm kiếm chỉ mục thất bại; đang dùng phương án dự phòng.', error);
        try {
          const candidates = await searchKnowledgeCandidates(cleanText);
          result = findBestAnswer(cleanText, candidates);
          retrievedContext = candidates.slice(0, 3);
        } catch {
          result = findBestAnswer(cleanText, knowledgeData.qaData);
          retrievedContext = [];
        }
      }

      if (result.status === 'unknown') {
        recordUnknownQuestion(cleanText);
        setUnknownQuestions(loadUnknownQuestions());
      }

      const isNonExactGeneralAnswer =
        result.status === 'matched' &&
        result.entry?.category === 'general' &&
        result.score !== 1;
      const shouldUseLLM =
        llmState.status === 'loaded' &&
        result.status !== 'ambiguous' &&
        (result.status === 'unknown' || isNonExactGeneralAnswer);

      if (!shouldUseLLM || !llmClientRef.current) {
        startTypewriterReply(
          result.answer,
          result.status === 'unknown' ? { unknownQuestion: cleanText } : {}
        );
        if (llmClientRef.current && ['loaded', 'error'].includes(llmState.status)) {
          scheduleLLMIdleUnload();
        }
        return;
      }

      const generationId = ++llmGenerationRef.current;
      const botId = `bot-llm-${Date.now()}`;
      activeBotIdRef.current = botId;
      setIsTyping(false);
      setIsStreaming(true);
      setLLMState((current) => ({ ...current, status: 'generating', error: '' }));
      setMessages((prev) => [
        ...prev,
        {
          id: botId,
          sender: 'bot',
          text: '',
          time: formatMessageTime(new Date()),
          isStreaming: true,
          aiMode: 'llm',
        },
      ]);

      try {
        const generationResult = await llmClientRef.current.generate({
          prompt: cleanText,
          history: messages.slice(-6).map((message) => ({
            role: message.sender === 'user' ? 'user' : 'assistant',
            content: message.text,
          })),
          context: [
            ...(result.entry ? [result.entry] : []),
            ...retrievedContext.filter((item) => !result.entry || item.id !== result.entry.id),
          ].slice(0, 3).map((item, index) => ({
            title: item.question || item.id || 'Tài liệu ' + (index + 1),
            content: item.answer || (Array.isArray(item.keywords) ? item.keywords.join(', ') : ''),
          })),
          maxNewTokens: 384,
        }, {
          onToken: (token) => {
            if (generationId !== llmGenerationRef.current) return;
            setMessages((prev) => prev.map((message) =>
              message.id === botId
                ? { ...message, text: message.text + token, isStreaming: true }
                : message
            ));
          },
        });

        if (generationId !== llmGenerationRef.current) return;
        setMessages((prev) => prev.map((message) =>
          message.id === botId ? { ...message, isStreaming: false } : message
        ));
        activeBotIdRef.current = null;
        setIsStreaming(false);
        setLLMState((current) => ({
          ...current,
          status: 'loaded',
          device: generationResult.device ?? current.device,
          dtype: generationResult.dtype ?? current.dtype,
        }));
        scheduleLLMIdleUnload();
      } catch (error) {
        if (generationId !== llmGenerationRef.current) return;
        const message = error instanceof Error ? error.message : 'Lỗi suy luận không xác định.';
        setMessages((prev) => prev.map((item) =>
          item.id === botId
            ? {
                ...item,
                text: item.text || 'Mô hình chưa thể tạo câu trả lời. ' + message,
                isStreaming: false,
              }
            : item
        ));
        activeBotIdRef.current = null;
        setIsStreaming(false);
        setLLMState((current) => ({ ...current, status: 'error', error: message }));
        scheduleLLMIdleUnload();
      }
    }, 250);
  };

  const handleLoadLLM = async () => {
    const client = llmClientRef.current;
    if (!client || ['loading', 'generating', 'removing'].includes(llmState.status)) return;
    setLLMState((current) => ({ ...current, status: 'loading', progress: null, error: '' }));
    try {
      const result = await client.load(DEFAULT_LLM_MODEL, {
        onProgress: (progress) => setLLMState((current) => ({
          ...current,
          status: 'loading',
          progress,
          error: '',
        })),
      });
      setLLMState({
        status: 'loaded',
        progress: null,
        error: '',
        modelId: result.modelId,
        device: result.device,
        dtype: result.dtype,
        cached: result.cached,
      });
      scheduleLLMIdleUnload();
    } catch (error) {
      setLLMState((current) => ({
        ...current,
        status: 'error',
        progress: null,
        error: error instanceof Error ? error.message : 'Không thể nạp mô hình AI.',
      }));
    }
  };

  const handleUnloadLLM = async () => {
    const client = llmClientRef.current;
    if (!client) return;
    if (llmIdleTimerRef.current) clearTimeout(llmIdleTimerRef.current);
    llmGenerationRef.current += 1;
    try {
      await client.unload();
      setLLMState((current) => ({ ...current, status: 'not-loaded', progress: null, error: '' }));
    } catch (error) {
      setLLMState((current) => ({ ...current, status: 'error', error: error instanceof Error ? error.message : 'Không thể giải phóng mô hình.' }));
    }
  };

  const handleRemoveLLM = async () => {
    const client = llmClientRef.current;
    if (!client) return;
    if (llmIdleTimerRef.current) clearTimeout(llmIdleTimerRef.current);
    llmGenerationRef.current += 1;
    setLLMState((current) => ({ ...current, status: 'removing', error: '', progress: null }));
    try {
      await client.unload();
      await client.removeCache(DEFAULT_LLM_MODEL);
      setLLMState({
        status: 'not-loaded',
        progress: null,
        error: '',
        modelId: DEFAULT_LLM_MODEL_ID,
        device: null,
        dtype: null,
        cached: null,
      });
    } catch (error) {
      setLLMState((current) => ({
        ...current,
        status: 'error',
        error: error instanceof Error ? error.message : 'Không thể gỡ dữ liệu mô hình.',
      }));
    }
  };

  const handleInstallEmbeddingModel = async () => {
    if (!searchClientRef.current || ['downloading', 'indexing', 'removing'].includes(embeddingState.status)) return;
    setEmbeddingState({ status: 'downloading', progress: null, error: '' });
    try {
      const result = await searchClientRef.current.installEmbeddingModel((progress) => {
        setEmbeddingState({
          status: progress.stage === 'index' ? 'indexing' : 'downloading',
          progress,
          error: '',
        });
      });
      setEmbeddingState({
        status: 'ready',
        progress: { stage: 'complete', processed: result.index.processed, total: result.index.total },
        error: '',
      });
    } catch (error) {
      setEmbeddingState({
        status: 'error',
        progress: null,
        error: error instanceof Error ? error.message : 'Không thể cài đặt mô hình embedding.',
      });
    }
  };

  const handleRemoveEmbeddingModel = async () => {
    const searchClient = searchClientRef.current;
    if (!searchClient || ['downloading', 'indexing', 'removing'].includes(embeddingState.status)) return;

    setEmbeddingState({ status: 'removing', progress: null, error: '' });
    try {
      await searchClient.removeEmbeddingModel((progress) => {
        setEmbeddingState({
          status: 'removing',
          progress,
          error: '',
        });
      });
      setEmbeddingState({ status: 'not-installed', progress: null, error: '' });
    } catch (error) {
      setEmbeddingState({
        status: 'error',
        progress: null,
        error: error instanceof Error ? error.message : 'Không thể gỡ mô hình embedding.',
      });
    } finally {
      searchClient.dispose();
    }
  };

  const handleClearHistory = () => {
    clearAllTimers();
    llmGenerationRef.current += 1;
    if (llmIdleTimerRef.current) clearTimeout(llmIdleTimerRef.current);
    if (llmClientRef.current && ['loaded', 'generating', 'error'].includes(llmState.status)) {
      if (llmState.status === 'generating') {
        llmClientRef.current.stop().catch(() => {});
        setLLMState((current) => ({ ...current, status: 'loaded' }));
      }
      scheduleLLMIdleUnload();
    }
    activeBotIdRef.current = null;
    setIsTyping(false);
    setIsStreaming(false);
    clearChatHistory();
    setMessages([]);
  };

  return (
    <div className="flex h-dvh min-h-0 min-w-0 overflow-hidden bg-slate-100 text-slate-900">
      <ChatSidebar
        onSelectQuestion={handleSendMessage}
        onNewChat={handleClearHistory}
        suggestedQuestions={knowledgeData.suggestedQuestions}
        disabled={isTyping || isStreaming || isDataLoading}
        mobileOpen={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
      />

      <ChatWindow
        messages={messages}
        onOpenLearningManager={() => setShowLearningManager(true)}
        onTeachQuestion={(question) => setInputDraft('/learn ' + question + ' |')}
        suggestedQuestions={knowledgeData.suggestedQuestions}
        isTyping={isTyping}
        isStreaming={isStreaming}
        onSendMessage={handleSendMessage}
        inputDraft={inputDraft}
        onInputDraftChange={setInputDraft}
        onStopGenerating={stopStreamingCleanly}
        onClearHistory={handleClearHistory}
        onOpenMobileSidebar={() => setMobileSidebarOpen(true)}
        onImportKnowledge={handleImportButtonClick}
        onImportKnowledgePack={handleKnowledgePackImportButtonClick}
        onExportKnowledge={handleExportButtonClick}
        knowledgeActionsDisabled={
          isTyping || isStreaming || isDataLoading
        }
        isDataLoading={isDataLoading}
      />
      {showLearningManager && <LearningManager llmState={llmState} onLoadLLM={handleLoadLLM} onUnloadLLM={handleUnloadLLM} onRemoveLLM={handleRemoveLLM} learned={learnedKnowledge} unknown={unknownQuestions} history={learningHistory} reviewProposals={reviewProposals} onResolveReview={handleResolveReviewProposal} onLoadVersions={handleLoadLearnedVersions} onRestoreVersion={handleRestoreLearnedVersion} learningCount={learningCount} originalCount={knowledgeData.qaData.length} exportReview={exportReview} onEdit={handleEditLearned} onDelete={handleDeleteLearned} onClearAll={handleClearLearned} onExport={exportKnowledge} onResolveExport={resolveExport} onRestore={handleRestoreLearning} onDeleteHistoryEntry={handleDeleteHistoryEntry} onClearHistory={handleClearLearningHistory} onExportBackup={handleBackupExport} onImportBackup={handleBackupImportButtonClick} onExportStreamingBackup={handleStreamingBackupExport} onImportStreamingBackup={handleStreamingBackupImportButtonClick} onLoadPage={getLearnedKnowledgePage} learnedTotal={learnedTotal} onInstallEmbeddingModel={handleInstallEmbeddingModel} onRemoveEmbeddingModel={handleRemoveEmbeddingModel} embeddingState={embeddingState} onCancelExport={() => {setShowLearningManager(false);setExportReview(null);}} />}
      <input ref={backupImportInputRef} type="file" accept=".json,application/json" aria-label="Nhập backup Demi" className="hidden" onChange={handleBackupImport} />
      <input ref={streamBackupInputRef} type="file" accept=".ndjson,application/x-ndjson" aria-label="Nhập backup kiến thức streaming" className="hidden" onChange={handleStreamingBackupImport} />
      <input ref={knowledgePackInputRef} type="file" multiple accept=".json,.jsonl,application/json,application/x-ndjson" aria-label="Nhập gói kiến thức Demi" className="hidden" onChange={handleKnowledgePackImport} />
      <input
        ref={knowledgeImportInputRef}
        type="file"
        accept=".json,application/json"
        aria-label="Nhập tệp dữ liệu JSON"
        className="hidden"
        onChange={handleKnowledgeImport}
      />
    </div>
  );
}
