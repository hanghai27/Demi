import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { normalizeText } from './../src/utils/textNormalization.ts';
import { buildFlatKnowledgeBuffer, FLAT_KNOWLEDGE_BUFFER_VERSION } from './../src/features/knowledge/knowledgePack.ts';

export const KNOWLEDGE_PACK_SCHEMA_VERSION = 1;
const MAX_PACK_RECORDS = 20000;

const PROVENANCE_TYPES = new Set([
  'official',
  'publication',
  'documentation',
  'authored',
  'expert_review',
]);

export function validatePackRecords(records, packId = '') {
  if (!Array.isArray(records) || records.length === 0 || records.length > MAX_PACK_RECORDS) {
    throw new Error(`Nguồn dữ liệu phải có từ 1 đến ${MAX_PACK_RECORDS} bản ghi.`);
  }

  const ids = new Set();
  const fingerprints = new Set();

  records.forEach((record, index) => {
    if (!record || typeof record !== 'object' || Array.isArray(record)) {
      throw new Error(`Bản ghi ${index + 1} không phải object hợp lệ.`);
    }

    const id = typeof record.id === 'string' ? record.id.trim() : '';
    const title = typeof record.title === 'string' ? record.title.trim() :
      (typeof record.question === 'string' ? record.question.trim() : '');
    const content = typeof record.content === 'string' ? record.content.trim() :
      (typeof record.answer === 'string' ? record.answer.trim() : '');

    const maxRawIdLength = packId ? 159 - packId.length : 160;
    if (!id || id.length > maxRawIdLength || ids.has(id)) {
      throw new Error(`ID bản ghi ${index + 1} bị thiếu, quá dài hoặc trùng: "${id}".`);
    }
    if (!title || !content) {
      throw new Error(`Bản ghi "${id}" cần title/question và content/answer.`);
    }
    if (record.status !== 'published') {
      throw new Error(`Bản ghi "${id}" chưa có trạng thái published sau kiểm duyệt.`);
    }
    if (!['curated', 'source_verified'].includes(record.trustLevel)) {
      throw new Error(`Bản ghi "${id}" cần trustLevel curated hoặc source_verified.`);
    }

    const provenance = record.provenance;
    if (!provenance || typeof provenance !== 'object' ||
      !PROVENANCE_TYPES.has(provenance.type) ||
      typeof provenance.reference !== 'string' || !provenance.reference.trim() ||
      typeof provenance.license !== 'string' || !provenance.license.trim()) {
      throw new Error(`Bản ghi "${id}" thiếu nguồn gốc hoặc thông tin giấy phép hợp lệ.`);
    }

    const fingerprint = createHash('sha256')
      .update(normalizeText(title))
      .update('\n')
      .update(normalizeText(content))
      .digest('hex');
    if (fingerprints.has(fingerprint)) {
      throw new Error(`Bản ghi "${id}" trùng nội dung chuẩn hóa với một bản ghi khác.`);
    }

    ids.add(id);
    fingerprints.add(fingerprint);
  });

  return records;
}

/**
 * @param {Record<string, unknown>[]} records
 * @param {{ packId?: string, locale?: string, categoryId?: string, version?: string }} options
 */
export function buildKnowledgePack(records, {
  packId,
  locale = 'vi',
  categoryId,
  version = '1.0.0',
} = {}) {
  if (typeof packId !== 'string' || !/^[a-z0-9][a-z0-9._-]{1,100}$/i.test(packId)) {
    throw new Error('packId không hợp lệ.');
  }
  if (typeof locale !== 'string' || !locale.trim()) throw new Error('locale không hợp lệ.');
  if (typeof categoryId !== 'string' || !categoryId.trim()) throw new Error('categoryId không hợp lệ.');

  validatePackRecords(records, packId);
  const jsonl = records.map((record) => JSON.stringify({
    ...record,
    locale: record.locale || locale,
    categoryId: record.categoryId || categoryId,
  })).join('\n') + '\n';
  const sha256 = createHash('sha256').update(jsonl, 'utf8').digest('hex');

  const manifest = {
    schemaVersion: KNOWLEDGE_PACK_SCHEMA_VERSION,
    packId,
    version,
    locale,
    categoryId,
    format: 'jsonl',
    recordCount: records.length,
    fileName: `${packId}.jsonl`,
    sha256,
  };

  return { manifest, jsonl };
}

async function writeKnowledgePack(records, options, outputDirectory) {
  const { manifest, jsonl } = buildKnowledgePack(records, options);
  const directory = path.resolve(outputDirectory);
  await mkdir(directory, { recursive: true });
  // [SQLITE] Also emit the Flat Binary Buffer artifact: one linear ArrayBuffer
  // (header + Uint32 offset table + UTF-8 payload) that the runtime loads
  // directly into RAM for O(1) Top-K hydration without per-record JS objects.
  const flatBuffer = buildFlatKnowledgeBuffer(records);
  const flatFileName = `${manifest.packId}.flatbin`;
  const flatSha256 = createHash('sha256').update(Buffer.from(flatBuffer)).digest('hex');
  manifest.flatbin = {
    format: 'flatbin',
    version: FLAT_KNOWLEDGE_BUFFER_VERSION,
    fileName: flatFileName,
    bytes: flatBuffer.byteLength,
    sha256: flatSha256,
  };
  await Promise.all([
    writeFile(path.join(directory, manifest.fileName), jsonl, 'utf8'),
    writeFile(path.join(directory, flatFileName), Buffer.from(flatBuffer)),
    writeFile(
      path.join(directory, `${manifest.packId}.manifest.json`),
      `${JSON.stringify(manifest, null, 2)}\n`,
      'utf8'
    ),
  ]);
  return { manifest, outputDirectory: directory };
}

async function main() {
  const [inputPath, packId, locale, categoryId, outputDirectory = 'public/knowledge-packs'] =
    process.argv.slice(2);
  if (!inputPath || !packId || !locale || !categoryId) {
    throw new Error(
      'Cách dùng: node scripts/build-knowledge-pack.mjs <input.json> <pack-id> <locale> <category-id> [output-dir]'
    );
  }

  const parsed = JSON.parse(await readFile(inputPath, 'utf8'));
  const records = Array.isArray(parsed) ? parsed : parsed.records;
  const result = await writeKnowledgePack(
    records,
    { packId, locale, categoryId, version: parsed.version || '1.0.0' },
    outputDirectory
  );
  process.stdout.write(
    `Đã tạo ${result.manifest.recordCount} bản ghi trong ${result.manifest.packId}.jsonl\nSHA-256: ${result.manifest.sha256}\nThư mục: ${result.outputDirectory}\n`
  );
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  main().catch((error) => {
    process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
    process.exitCode = 1;
  });
}
