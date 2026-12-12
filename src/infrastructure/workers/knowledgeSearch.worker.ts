import { formatErrorMessage, sliceTextHeadSafe, type UnknownRecord } from './../../utils/textNormalization.ts';
import { installWasmEngines, loadDemiWasm } from '../../bindings/demiWasm.ts';
import { findBestAnswer } from './../../engines/retrieval/chatbotEngine.ts';
import {
  installPretrainedEmbeddingModel,
  removePretrainedEmbeddingModel,
} from './../../engines/retrieval/embeddingEngine.ts';
import {
  installKnowledgePack,
  prepareVerifiedExportReport,
  resolveVerifiedExportReport,
  type ExportProgressInfo,
} from './../../features/knowledge/knowledgePack.ts';
import {
  clearPretrainedEmbeddingIndex,
  rebuildPretrainedEmbeddingIndex,
  searchKnowledgeHybridCandidates,
  setKnowledgeMetadata,
  type KnowledgeProgress,
} from './../database/knowledgeDatabase.ts';
import * as knowledgeDatabaseModule from './../database/knowledgeDatabase.ts';
import * as knowledgeBackupModule from './../backup/knowledgeBackup.ts';
import * as generationIndexingModule from './../database/generationIndexing.ts';
import {
  deserializeRpcArgs,
  initSqliteKnowledgeDb,
} from './../database/generationIndexing.ts';

const wasmRuntimeReady = loadDemiWasm().then((wasm) => {
  installWasmEngines(wasm);
}).catch((error) => {
  // Never leave RPC callers hanging: WASM-dependent calls fail per-request
  // with their own errors, while pure-SQL db-invoke paths stay usable.
  console.error('Demi WASM không khởi tạo được trong worker tìm kiếm.', error);
});

// ---------------------------------------------------------------------------
// SQLite RPC host.
//
// This worker owns the OPFS-backed SQLite store (createSyncAccessHandle only
// exists inside workers). The browser main thread proxies every knowledgeDatabase
// / knowledgeBackup call here via {type:'db-invoke'|'db-store-invoke'} messages;
// stream-producing exports use the pull-based db-stream-* protocol so
// ReadableStream results never cross postMessage.
// ---------------------------------------------------------------------------

const RPC_MODULES: Record<string, Record<string, unknown>> = {
  knowledgeDatabase: knowledgeDatabaseModule as unknown as Record<string, unknown>,
  knowledgeBackup: knowledgeBackupModule as unknown as Record<string, unknown>,
};

const rpcStreamReaders = new Map<number, ReadableStreamDefaultReader<unknown>>();

function serializeRpcError(error: unknown): UnknownRecord {
  const record = (error && typeof error === 'object' ? error : {}) as Record<string, unknown>;
  return {
    name: typeof record.name === 'string' ? record.name : 'Error',
    message: typeof record.message === 'string' ? record.message : String(error),
    code: typeof record.code === 'string' ? record.code : undefined,
    stack: typeof record.stack === 'string' ? record.stack : undefined,
  };
}

type RpcCallbackFactory = (index: number) => (...callbackArgs: unknown[]) => void;

function makeRpcCallbackFactory(channelId: number, useStreamId: boolean, channel: unknown): RpcCallbackFactory {
  return (index: number) => (...callbackArgs: unknown[]) => {
    self.postMessage(
      useStreamId
        ? { streamId: channelId, cb: index, data: callbackArgs[0], channel }
        : { requestId: channelId, cb: index, data: callbackArgs[0], channel },
    );
  };
}

async function resolveRpcCallable(
  moduleName: string | undefined,
  store: boolean,
  fn: string,
): Promise<{ callable: (...args: unknown[]) => unknown }> {
  if (store) {
    const db = await initSqliteKnowledgeDb();
    if (!db) throw new Error('Kho kiến thức không khả dụng trong môi trường này.');
    const target = (generationIndexingModule as unknown as Record<string, unknown>)[fn];
    if (typeof target !== 'function') {
      throw new Error(`Thao tác kho kiến thức không hợp lệ: ${fn}.`);
    }
    return {
      callable: (target as (database: unknown, ...args: unknown[]) => unknown).bind(null, db),
    };
  }
  const moduleRecord = RPC_MODULES[String(moduleName || 'knowledgeDatabase')];
  if (!moduleRecord) {
    throw new Error(`Module kho kiến thức không hợp lệ: ${String(moduleName)}.`);
  }
  const target = moduleRecord[fn];
  if (typeof target !== 'function') {
    throw new Error(`Thao tác kho kiến thức không hợp lệ: ${fn}.`);
  }
  return { callable: target as (...args: unknown[]) => unknown };
}

async function handleDbInvoke(message: UnknownRecord) {
  const requestId = message.requestId as number;
  const fn = String(message.fn || '');
  const args = Array.isArray(message.args) ? message.args : [];
  try {
    const { callable } = await resolveRpcCallable(
      message.module as string | undefined,
      message.store === true,
      fn,
    );
    const preparedArgs = deserializeRpcArgs(args, makeRpcCallbackFactory(requestId, false, message.channel));
    const result = await callable(...preparedArgs);
    self.postMessage({ requestId, channel: message.channel, result });
  } catch (error) {
    self.postMessage({ requestId, channel: message.channel, error: serializeRpcError(error) });
  }
}

async function handleDbStreamOpen(message: UnknownRecord) {
  const streamId = message.streamId as number;
  const fn = String(message.fn || '');
  const args = Array.isArray(message.args) ? message.args : [];
  try {
    const { callable } = await resolveRpcCallable(
      message.module as string | undefined,
      message.store === true,
      fn,
    );
    const preparedArgs = deserializeRpcArgs(args, makeRpcCallbackFactory(streamId, true, message.channel));
    const result = await callable(...preparedArgs);
    if (!(result instanceof ReadableStream)) {
      throw new TypeError(`Thao tác ${fn} không trả về ReadableStream.`);
    }
    rpcStreamReaders.set(streamId, result.getReader());
    self.postMessage({ streamId, channel: message.channel, ready: true });
  } catch (error) {
    self.postMessage({ streamId, channel: message.channel, error: serializeRpcError(error) });
  }
}

async function handleDbStreamNext(message: UnknownRecord) {
  const streamId = message.streamId as number;
  const reader = rpcStreamReaders.get(streamId);
  if (!reader) {
    self.postMessage({ streamId, channel: message.channel, error: { name: 'Error', message: `Luồng ${streamId} không tồn tại.` } });
    return;
  }
  try {
    const { done, value } = await reader.read();
    if (done) {
      rpcStreamReaders.delete(streamId);
      self.postMessage({ streamId, channel: message.channel, done: true });
    } else {
      self.postMessage({ streamId, channel: message.channel, chunk: value });
    }
  } catch (error) {
    rpcStreamReaders.delete(streamId);
    self.postMessage({ streamId, channel: message.channel, error: serializeRpcError(error) });
  }
}

function handleDbStreamCancel(message: UnknownRecord) {
  const streamId = message.streamId as number;
  const reader = rpcStreamReaders.get(streamId);
  rpcStreamReaders.delete(streamId);
  if (reader) {
    void reader.cancel().catch(() => {});
  }
}

async function handleDbRequest(message: UnknownRecord) {
  switch (message.type) {
    case 'db-invoke':
      await handleDbInvoke(message);
      return;
    case 'db-stream-open':
      await handleDbStreamOpen(message);
      return;
    case 'db-stream-next':
      await handleDbStreamNext(message);
      return;
    case 'db-stream-cancel':
      handleDbStreamCancel(message);
      return;
    default:
      return;
  }
}

const SUPPORTED_WORKER_TYPES = new Set([
  'search',
  'install-pack',
  'install-embedding-model',
  'remove-embedding-model',
  'prepare-export-report',
  'resolve-export-report',
]);

self.addEventListener('message', async (event) => {
  await wasmRuntimeReady;
  const {
    requestId,
    channel,
    type,
    query,
    manifest,
    buffer,
    includeCandidates,
    baseData,
    entries,
    choices,
    precomputedReport,
  } = event.data || {};
  if (typeof type === 'string' && type.startsWith('db-')) {
    await handleDbRequest(event.data || {});
    return;
  }
  if (!Number.isSafeInteger(requestId) || requestId < 1) return;
  if (!SUPPORTED_WORKER_TYPES.has(type)) {
    self.postMessage({ requestId, channel, error: 'Loại yêu cầu worker không hợp lệ.' });
    return;
  }

  try {
    if (type === 'prepare-export-report') {
      const result = await prepareVerifiedExportReport(baseData, entries, {
        chunkSize: 25,
        yieldBetweenChunks: false,
        onProgress: (progress: { stage: string; processed: number; total: number }) => self.postMessage({ requestId, channel, progress }),
      });
      self.postMessage({ requestId, channel, result });
      return;
    }

    if (type === 'resolve-export-report') {
      const result = await resolveVerifiedExportReport(
        baseData,
        entries,
        choices,
        precomputedReport,
        (progress: ExportProgressInfo) => self.postMessage({ requestId, channel, progress }),
      );
      self.postMessage({ requestId, channel, result });
      return;
    }

    if (type === 'remove-embedding-model') {
      const index = await clearPretrainedEmbeddingIndex({
        onProgress: (progress: KnowledgeProgress) => self.postMessage({
          requestId,
          channel,
          progress: { stage: 'remove-index', ...progress },
        }),
      });
      const cache = await removePretrainedEmbeddingModel();
      self.postMessage({ requestId, channel, result: { index, cache } });
      return;
    }

    if (type === 'install-embedding-model') {
      const model = await installPretrainedEmbeddingModel((progress: unknown) => {
        self.postMessage({ requestId, channel, progress: { stage: 'download', ...(progress as Record<string, unknown>) } });
      });
      // Do not advertise an old or partially rebuilt index as ready.
      await setKnowledgeMetadata('pretrained-embedding-v1', { ready: false, indexed: 0 });
      const index = await rebuildPretrainedEmbeddingIndex({
        batchSize: 16,
        onProgress: (progress: KnowledgeProgress) => self.postMessage({
          requestId,
          channel,
          progress: { stage: 'index', ...progress },
        }),
      });
      if (index.skipped > 0) {
        throw new Error(
          `Embedding index changed while rebuilding (${index.skipped} records skipped). Retry model indexing.`
        );
      }
      await setKnowledgeMetadata('pretrained-embedding-v1', {
        ready: true,
        model: model.model,
        dtype: model.dtype,
        dimensions: model.dimensions,
        indexed: index.processed,
        installedAt: new Date().toISOString(),
      });
      self.postMessage({ requestId, channel, result: { model, index } });
      return;
    }

    if (type === 'install-pack') {
      if (!(buffer instanceof ArrayBuffer || ArrayBuffer.isView(buffer)) || buffer.byteLength <= 0) {
        throw new TypeError('Dữ liệu gói kiến thức không hợp lệ hoặc rỗng.');
      }
      const file = new Blob([buffer as BlobPart]);
      const result = await installKnowledgePack({ manifest, file });
      self.postMessage({ requestId, channel, result });
      return;
    }

    if (typeof query !== 'string' || !query.trim()) {
      self.postMessage({ requestId, channel, error: 'Câu hỏi tìm kiếm không hợp lệ.' });
      return;
    }
    const candidates = await searchKnowledgeHybridCandidates(query);
    const result = findBestAnswer(query, candidates);
    const context = includeCandidates
      ? candidates.slice(0, 3).map((item) => ({
          id: item.id,
          question: item.question || '',
          keywords: Array.isArray(item.keywords) ? item.keywords.slice(0, 12) : [],
          answer: typeof item.answer === 'string' ? sliceTextHeadSafe(item.answer, 2400) : '',
          source: item.source || '',
          category: item.category || item.categoryId || '',
          categoryId: item.categoryId || item.category || '',
        }))
      : undefined;
    self.postMessage({
      requestId,
      channel,
      result,
      candidateCount: candidates.length,
      ...(context ? { candidates: context } : {}),
    });
  } catch (error) {
    self.postMessage({
      requestId,
      channel,
      error: formatErrorMessage(error, 'Không thể tìm kiếm kho kiến thức.'),
    });
  }
});
