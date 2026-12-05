import {
  getAllCustomKnowledge,
  getAllLearnedKnowledge,
} from '../../infrastructure/database/repositories.js';
import {
  getGenerationCutoverConfig,
  getKnowledgeReviewPage,
  getKnowledgeVersionPage,
  rollbackActiveGeneration,
} from '../../infrastructure/database/knowledgeDatabase.js';
import {
  commitStagedKnowledgeRestore,
  createKnowledgeBackupStream,
  discardStagedKnowledgeRestore,
  restoreKnowledgeStreamToGeneration,
  stageKnowledgeRecordsRestore,
  stageKnowledgeRestore,
} from '../../infrastructure/backup/knowledgeBackup.js';
import { MAX_KNOWLEDGE_PACK_BYTES } from '../knowledge/knowledgePack.js';
import {
  CUSTOM_KNOWLEDGE_KEY,
  createFullBackup,
  downloadJsonFile,
  LEARNED_KEY,
  loadChatHistory,
  parseFullBackup,
  restoreFullBackup,
} from '../../utils/chatStorage.js';

async function loadKnowledgeHistory() {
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

export async function exportFullBackup(knowledgeData, storage) {
  const [customEntries, learnedEntries, history] = await Promise.all([
    getAllCustomKnowledge(),
    getAllLearnedKnowledge(),
    loadKnowledgeHistory(),
  ]);
  return createFullBackup(knowledgeData, storage, {
    [CUSTOM_KNOWLEDGE_KEY]: customEntries,
    [LEARNED_KEY]: learnedEntries,
  }, history);
}

export function exportStreamingBackup() {
  return createKnowledgeBackupStream();
}

export function stageStreamingBackup(file, options) {
  return stageKnowledgeRestore(file, options);
}

export async function commitStreamingBackup(restoreId, options) {
  return commitStagedKnowledgeRestore(restoreId, options);
}

export function discardStreamingBackup(restoreId) {
  return discardStagedKnowledgeRestore(restoreId);
}

export function restoreStreamingToGeneration(file, options) {
  return restoreKnowledgeStreamToGeneration(file, options);
}

export function rollbackGenerationRestore(targetGenerationId = null) {
  return rollbackActiveGeneration(targetGenerationId);
}

export { getGenerationCutoverConfig };

/**
 * @param {{
 *   storage: Record<string, unknown>,
 *   bundledKnowledge: { qaData: Record<string, unknown>[] },
 *   knowledgeHistory: { versions: Record<string, unknown>[], reviews: Record<string, unknown>[] },
 * }} backup
 * @param {Record<string, unknown>} currentKnowledge
 * @param {{ storage?: Storage }} [options]
 */
export async function restoreFullBackupData(backup, currentKnowledge, { storage } = {}) {
  const previousLocalBackup = createFullBackup(currentKnowledge, storage);
  const restoredCustom = backup.storage[CUSTOM_KNOWLEDGE_KEY] ?? [];
  const restoredLearned = backup.storage[LEARNED_KEY] ?? [];
  if (!Array.isArray(restoredCustom) || !Array.isArray(restoredLearned)) {
    throw new TypeError('Backup thiếu danh sách kiến thức cần khôi phục.');
  }
  const staged = await stageKnowledgeRecordsRestore({
    records: [
      ...backup.bundledKnowledge.qaData.map((record) => ({ ...record, source: 'bundled' })),
      ...restoredCustom.map((record) => ({ ...record, source: 'custom' })),
      ...restoredLearned.map((record) => ({ ...record, source: 'learned' })),
    ],
    history: backup.knowledgeHistory,
  });

  let localStorageRestored = false;
  try {
    if (!restoreFullBackup(backup, storage)) {
      throw new Error('Không thể ghi dữ liệu backup vào bộ nhớ trình duyệt.');
    }
    localStorageRestored = true;
    await commitStagedKnowledgeRestore(staged.restoreId, {
      replaceSources: ['bundled', 'custom', 'learned'],
    });
    return { committed: true, stagedRecords: staged.records };
  } catch (restoreError) {
    const rollbackFailures = [];
    if (localStorageRestored && !restoreFullBackup(previousLocalBackup, storage)) {
      rollbackFailures.push('không thể khôi phục localStorage');
    }
    await discardStagedKnowledgeRestore(staged.restoreId).catch((error) => {
      rollbackFailures.push(error instanceof Error ? error.message : 'không thể dọn dữ liệu staging');
    });
    if (rollbackFailures.length) {
      throw new Error(
        `Khôi phục backup thất bại; ${rollbackFailures.join('; ')}. ` +
        `Lỗi gốc: ${restoreError instanceof Error ? restoreError.message : 'Lỗi không xác định.'}`,
        { cause: restoreError }
      );
    }
    throw restoreError;
  }
}

export function createBackupManagement({
  knowledgeData,
  setKnowledgeSnapshot,
  setMessages,
  refreshAfterFullRestore,
  refreshLearnedKnowledge,
  refreshReviewProposals,
  clearExportReview,
  appendBotReply,
}) {
  const handleBackupExport = async () => {
    try {
      const backup = await exportFullBackup(knowledgeData);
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
      await exportStreamingBackup().pipeTo(writable);
      appendBotReply('Đã xuất backup streaming cho toàn bộ kho kiến thức IndexedDB và xác minh checksum từng chunk.');
    } catch (error) {
      if (error?.name === 'AbortError') return;
      appendBotReply(`Không tạo được backup streaming: ${error instanceof Error ? error.message : 'Lỗi không xác định.'}`);
    }
  };

  const handleStreamingBackupImport = async (event) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file) return;
    let staged;
    let committed = false;
    try {
      staged = await stageStreamingBackup(file);
      const confirmed = window.confirm(
        `Đã kiểm tra backup streaming.\n- Bản ghi và lịch sử: ${staged.records}\n- Chunk: ${staged.chunks}\n- SHA-256 root: ${staged.rootChecksum}\n\nKhôi phục thay bản ghi kiến thức hiện tại; lịch sử phiên bản và rà soát trong backup được bổ sung, còn lịch sử sẵn có được giữ lại. Tiếp tục?`
      );
      if (!confirmed) {
        await discardStreamingBackup(staged.restoreId);
        return;
      }
      await commitStreamingBackup(staged.restoreId);
      committed = true;
      await refreshLearnedKnowledge();
      await refreshReviewProposals();
      appendBotReply('Đã khôi phục kho kiến thức từ backup streaming trong một transaction IndexedDB nguyên tử. Lịch sử phiên bản và đề xuất rà soát được giữ lại hoặc bổ sung, không bị xóa.');
    } catch (error) {
      let reportedError = error;
      if (staged?.restoreId) {
        try {
          await discardStreamingBackup(staged.restoreId);
        } catch (cleanupError) {
          reportedError = new Error(
            `Không thể dọn dữ liệu khôi phục tạm: ${cleanupError instanceof Error ? cleanupError.message : 'Lỗi không xác định.'}`,
            { cause: error }
          );
        }
      }
      appendBotReply(committed
        ? `Backup streaming đã được khôi phục nhưng không làm mới được giao diện: ${reportedError instanceof Error ? reportedError.message : 'Lỗi không xác định.'}`
        : `Không khôi phục được backup streaming; dữ liệu đang hoạt động được giữ nguyên: ${reportedError instanceof Error ? reportedError.message : 'Lỗi không xác định.'}`);
    } finally {
      input.value = '';
    }
  };

  const handleBackupImport = async (event) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file) return;
    let committed = false;
    try {
      if (file.size > MAX_KNOWLEDGE_PACK_BYTES) throw new Error('Tệp vượt quá giới hạn 32 MB.');
      const backup = parseFullBackup(await file.text());
      const confirmed = window.confirm(
        `Khôi phục backup Demi phiên bản ${backup.schemaVersion}?\\n- Kiến thức gốc: ${backup.bundledKnowledge.qaData.length}\\n- Kiến thức đã học: ${Array.isArray(backup.storage.custom_learned) ? backup.storage.custom_learned.length : 0}\\n- Câu hỏi chưa biết: ${Array.isArray(backup.storage.custom_unknown_questions) ? backup.storage.custom_unknown_questions.length : 0}\\n- Hội thoại: ${Array.isArray(backup.storage['demi_atgt_chat_history_v1']) ? backup.storage['demi_atgt_chat_history_v1'].length : 0}\\n- Phiên bản kiến thức: ${backup.knowledgeHistory.versions.length}\\n- Đề xuất rà soát: ${backup.knowledgeHistory.reviews.length}\\n\\nDữ liệu hiện tại sẽ được thay bằng dữ liệu trong backup; lịch sử đã có được giữ và gộp. Bạn muốn tiếp tục?`
      );
      if (!confirmed) return;
      const signature = JSON.stringify(backup.bundledKnowledge);
      await restoreFullBackupData(backup, knowledgeData);
      committed = true;
      setKnowledgeSnapshot({ data: backup.bundledKnowledge, signature });
      setMessages(loadChatHistory());
      await refreshAfterFullRestore();
      clearExportReview();
      appendBotReply('Đã khôi phục backup Demi thành công. Toàn bộ dữ liệu được nạp lại và vẫn có thể sử dụng khi không có kết nối mạng.');
    } catch (error) {
      appendBotReply(committed
        ? `Backup đã được khôi phục nhưng không làm mới được giao diện: ${error instanceof Error ? error.message : 'Lỗi không xác định.'}`
        : `Không nhập được backup: ${error instanceof Error ? error.message : 'Lỗi không xác định.'}`);
    } finally {
      input.value = '';
    }
  };

  return {
    handleBackupExport,
    handleStreamingBackupExport,
    handleStreamingBackupImport,
    handleBackupImport,
  };
}
