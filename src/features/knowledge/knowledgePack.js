import { replaceKnowledgePack } from '../../infrastructure/database/knowledgeDatabase.js';
import {
  getAllCustomKnowledge,
  getAllLearnedKnowledge,
  replaceAllCustomKnowledge,
} from '../../infrastructure/database/repositories.js';
import {
  createKnowledgeExportReport,
  getKnowledgeOverrides,
  parseKnowledgeImport,
  resolveKnowledgeExportConflicts,
  saveCustomKnowledge,
} from '../../utils/chatStorage.js';
import { downloadJsonFile } from '../../utils/downloadJsonFile.js';
import { normalizeText } from '../../utils/textNormalization.js';

export const KNOWLEDGE_PACK_SCHEMA_VERSION = 1;
export const MAX_KNOWLEDGE_PACK_BYTES = 32 * 1024 * 1024;
const MAX_KNOWLEDGE_PACK_RECORDS = 20000;

function validateManifest(manifest) {
  if (!manifest || typeof manifest !== 'object' || Array.isArray(manifest)) {
    throw new Error('Manifest gói kiến thức không hợp lệ.');
  }
  if (manifest.schemaVersion !== KNOWLEDGE_PACK_SCHEMA_VERSION) {
    throw new Error('Phiên bản schema của gói kiến thức không được hỗ trợ.');
  }
  if (typeof manifest.packId !== 'string' ||
    !/^[a-z0-9][a-z0-9._-]{1,100}$/i.test(manifest.packId)) {
    throw new Error('Manifest thiếu packId hợp lệ.');
  }
  if (!Number.isInteger(manifest.recordCount) ||
    manifest.recordCount < 1 ||
    manifest.recordCount > MAX_KNOWLEDGE_PACK_RECORDS) {
    throw new Error(`Số bản ghi trong gói phải từ 1 đến ${MAX_KNOWLEDGE_PACK_RECORDS}.`);
  }
  if (manifest.format !== 'jsonl') {
    throw new Error('Định dạng gói hiện chỉ hỗ trợ JSONL.');
  }
  if (typeof manifest.sha256 !== 'string' || !/^[a-f0-9]{64}$/i.test(manifest.sha256)) {
    throw new Error('Manifest cần checksum SHA-256 hợp lệ.');
  }
  if (typeof manifest.locale !== 'string' || !manifest.locale.trim()) {
    throw new Error('Manifest cần khai báo locale.');
  }
  if (typeof manifest.categoryId !== 'string' || !manifest.categoryId.trim()) {
    throw new Error('Manifest cần khai báo categoryId.');
  }
  return manifest;
}

export async function sha256Hex(buffer) {
  if (!globalThis.crypto?.subtle) {
    throw new Error('Trình duyệt không hỗ trợ Web Crypto để xác minh gói.');
  }
  const digest = await globalThis.crypto.subtle.digest('SHA-256', buffer);
  return [...new Uint8Array(digest)]
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
}

export function parseKnowledgePackJsonl(text, manifest) {
  validateManifest(manifest);
  if (typeof text !== 'string') throw new TypeError('Nội dung gói phải là văn bản.');

  const records = [];
  const ids = new Set();
  const fingerprints = new Set();
  const lines = text.split(/\r?\n/);
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index].trim();
    if (!line) continue;
    let record;
    try {
      record = JSON.parse(line);
    } catch {
      throw new Error(`Dòng JSONL số ${index + 1} không hợp lệ.`);
    }
    if (!record || typeof record !== 'object' || Array.isArray(record)) {
      throw new Error(`Dòng JSONL số ${index + 1} phải là một object.`);
    }
    const id = typeof record.id === 'string' ? record.id.trim() : '';
    const title = typeof record.title === 'string' ? record.title.trim() :
      (typeof record.question === 'string' ? record.question.trim() : '');
    const content = typeof record.content === 'string' ? record.content.trim() :
      (typeof record.answer === 'string' ? record.answer.trim() : '');
    const maxRawIdLength = 159 - manifest.packId.length;
    if (!id || id.length > maxRawIdLength || ids.has(id) || !title || !content) {
      throw new Error(`Bản ghi dòng ${index + 1} thiếu ID/tiêu đề/nội dung hoặc có ID trùng.`);
    }

    const fingerprint = `${normalizeText(title)}\n${normalizeText(content)}`;
    if (fingerprints.has(fingerprint)) {
      throw new Error(`Bản ghi dòng ${index + 1} trùng nội dung đã chuẩn hóa.`);
    }

    const provenance = record.provenance;
    const validProvenance = provenance && typeof provenance === 'object' &&
      ['official', 'publication', 'documentation', 'authored', 'expert_review'].includes(provenance.type) &&
      typeof provenance.reference === 'string' && provenance.reference.trim() &&
      typeof provenance.license === 'string' && provenance.license.trim();
    if (!validProvenance) {
      throw new Error(`Bản ghi dòng ${index + 1} thiếu nguồn gốc hoặc giấy phép hợp lệ.`);
    }
    if (record.status !== 'published' ||
      !['curated', 'source_verified'].includes(record.trustLevel)) {
      throw new Error(`Bản ghi dòng ${index + 1} chưa được kiểm duyệt hoặc xác minh.`);
    }

    ids.add(id);
    fingerprints.add(fingerprint);
    records.push({
      ...record,
      locale: record.locale || manifest.locale,
      categoryId: record.categoryId || manifest.categoryId,
    });
    if (records.length > manifest.recordCount) {
      throw new Error('Gói chứa nhiều bản ghi hơn manifest đã khai báo.');
    }
  }

  if (records.length !== manifest.recordCount) {
    throw new Error(`Manifest khai báo ${manifest.recordCount} bản ghi nhưng tệp có ${records.length}.`);
  }
  return records;
}

export async function installKnowledgePack({ manifest, file }) {
  validateManifest(manifest);
  if (!file || typeof file.arrayBuffer !== 'function' || !Number.isFinite(file.size)) {
    throw new TypeError('Cần chọn tệp gói kiến thức hợp lệ.');
  }
  if (file.size > MAX_KNOWLEDGE_PACK_BYTES) {
    throw new Error(`Gói vượt giới hạn ${MAX_KNOWLEDGE_PACK_BYTES / 1024 / 1024} MB.`);
  }

  const buffer = await file.arrayBuffer();
  const actualChecksum = await sha256Hex(buffer);
  if (actualChecksum.toLowerCase() !== manifest.sha256.toLowerCase()) {
    throw new Error('Checksum SHA-256 không khớp. Gói có thể đã hỏng hoặc bị thay đổi.');
  }

  let text;
  try {
    text = new TextDecoder('utf-8', { fatal: true }).decode(buffer);
  } catch {
    throw new Error('Tệp JSONL không phải UTF-8 hợp lệ.');
  }
  const records = parseKnowledgePackJsonl(text, manifest);
  const result = await replaceKnowledgePack(manifest.packId, records);
  return {
    ...result,
    checksum: actualChecksum,
    locale: manifest.locale,
    categoryId: manifest.categoryId,
    version: typeof manifest.version === 'string' ? manifest.version : '1',
  };
}

const MAX_IMPORT_SIZE_BYTES = 32 * 1024 * 1024;

export function createKnowledgeController({
  knowledgeData,
  baseDataSignature,
  searchClientRef,
  indexReadyRef,
  setIsDataLoading,
  setExportReview,
  setShowLearningManager,
  appendBotReply,
}) {
  const handleKnowledgeImport = async (event) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file) return;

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

  const handleKnowledgePackImport = async (event) => {
    const input = event.currentTarget;
    const files = Array.from(input.files || []);
    if (!files.length) return;

    try {
      const manifestFile = files.find((file) =>
        /(^|\.)manifest\.json$/i.test(file.name)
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

  return {
    handleKnowledgeImport,
    handleKnowledgePackImport,
    handleExportButtonClick,
    exportKnowledge,
    resolveExport,
  };
}
