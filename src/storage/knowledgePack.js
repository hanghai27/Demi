import { replaceKnowledgePack } from './knowledgeDatabase.js';
import { normalizeVietnamese } from '../utils/chatbotEngine.js';

export const KNOWLEDGE_PACK_SCHEMA_VERSION = 1;
export const MAX_KNOWLEDGE_PACK_BYTES = 32 * 1024 * 1024;
export const MAX_KNOWLEDGE_PACK_RECORDS = 20000;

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

    const fingerprint = `${normalizeVietnamese(title)}\n${normalizeVietnamese(content)}`;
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
