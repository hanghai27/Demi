import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import {
  buildFlatKnowledgeBuffer,
  buildKnowledgePack,
  FLAT_KNOWLEDGE_BUFFER_VERSION,
  KNOWLEDGE_PACK_SCHEMA_VERSION,
  validatePackRecords,
} from './../src/features/knowledge/knowledgePack.ts';

export {
  buildKnowledgePack,
  KNOWLEDGE_PACK_SCHEMA_VERSION,
  validatePackRecords,
};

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
