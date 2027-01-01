import {
  DEFAULT_LLM_MODEL,
  LLM_MEMORY_EXHAUSTED_CODE,
  LLM_MEMORY_EXHAUSTED_NOTE,
  LLM_MODEL_CATALOG,
  buildAlternatingChatMessages,
} from '../../engines/engines.ts';
import {
  configureOnnxWasmPaths,
  configureTransformersEnv,
  formatErrorMessage,
  isAbortError,
  isWasmMultiThreadingSupported,
  resolveOptimalWasmThreads,
  type TransformersModule,
  type UnknownRecord,
} from '../../utils/coreUtils.ts';

type CatalogModel = (typeof LLM_MODEL_CATALOG)[number];

interface TextGenerationGenerator {
  (...args: unknown[]): Promise<unknown>;
  tokenizer?: ConstructorParameters<TransformersModule['TextStreamer']>[0] | null;
  model?: { dispose?: () => Promise<unknown> } | null;
  processor?: unknown;
  dispose?: () => Promise<unknown>;
}

interface RuntimeChoice {
  device: string;
  dtype: string;
  reason: string;
  adapter?: GPUAdapter | null;
}

const DISALLOWED_DTYPES = new Set(['fp32']);
const LEGACY_MODEL_CACHE_TOKENS = ['qwen2.5-0.5b', 'qwen3-0.6b'];
let legacyCachePurged = false;

interface OpfsDirEntry {
  kind?: string;
  entries?: () => AsyncIterable<[string, OpfsDirEntry]>;
  removeEntry?: (name: string, options?: { recursive?: boolean }) => Promise<void>;
}

function matchesLegacyModelToken(value: string): boolean {
  const lower = value.toLowerCase();
  return LEGACY_MODEL_CACHE_TOKENS.some((token) => lower.includes(token));
}

async function purgeLegacyOpfsDirectory(dir: OpfsDirEntry, depth = 0): Promise<number> {
  if (typeof dir.entries !== 'function' || typeof dir.removeEntry !== 'function' || depth > 4) {
    return 0;
  }
  let removed = 0;
  for await (const [name, entry] of dir.entries()) {
    if (matchesLegacyModelToken(name)) {
      await dir.removeEntry(name, { recursive: entry?.kind === 'directory' }).catch(() => {});
      removed += 1;
      continue;
    }
    if (entry?.kind === 'directory') {
      removed += await purgeLegacyOpfsDirectory(entry, depth + 1);
    }
  }
  return removed;
}

export async function purgeLegacyModelCaches(): Promise<{ cacheEntriesDeleted: number; opfsEntriesDeleted: number }> {
  let cacheEntriesDeleted = 0;
  let opfsEntriesDeleted = 0;

  if (typeof caches !== 'undefined') {
    try {
      const cacheNames = await caches.keys();
      for (const cacheName of cacheNames) {
        if (matchesLegacyModelToken(cacheName)) {
          if (await caches.delete(cacheName)) {
            cacheEntriesDeleted += 1;
          }
          continue;
        }
        try {
          const cache = await caches.open(cacheName);
          const requests = await cache.keys();
          for (const request of requests) {
            if (matchesLegacyModelToken(request.url)) {
              if (await cache.delete(request)) {
                cacheEntriesDeleted += 1;
              }
            }
          }
        } catch {
          // Ignore individual CacheStorage access failures.
        }
      }
    } catch {
      // CacheStorage may be blocked in restricted contexts.
    }
  }

  const getDirectory = (typeof navigator !== 'undefined'
    ? (navigator as { storage?: { getDirectory?: () => Promise<OpfsDirEntry> } }).storage?.getDirectory
    : undefined);
  if (typeof getDirectory === 'function') {
    try {
      const root = await getDirectory.call((navigator as { storage: { getDirectory: () => Promise<OpfsDirEntry> } }).storage);
      opfsEntriesDeleted = await purgeLegacyOpfsDirectory(root);
    } catch {
      // OPFS directory inspection is best-effort.
    }
  }

  return { cacheEntriesDeleted, opfsEntriesDeleted };
}

type RuntimeProfile = ReturnType<typeof getInferenceRuntimeProfile>;

let transformersPromise: Promise<TransformersModule> | null = null;
let transformersModule: TransformersModule | null = null;

async function getTransformers() {
  transformersPromise ??= import('@huggingface/transformers').then((transformers) => {
    configureTransformersEnv(transformers, {
      cacheKey: 'demi-transformers-cache',
      clearWebGpuPowerPreference: true,
    });
    transformersModule = transformers;
    return transformers;
  }).catch((error) => {
    transformersPromise = null;
    transformersModule = null;
    throw error;
  });
  return transformersPromise;
}
let generator: TextGenerationGenerator | null = null;
let activeModelId: string | null = null;
let activeModelRevision: string | null = null;
let activeDevice: string | null = null;
let activeDtype: string | null = null;
let activeWasmThreads = 1;
let initializedWasmDevice: string | null = null;
let webgpuFailed = false;
let hasCompiledWebGpuShader = false;
const failedWasmDtypes = new Set<string>();
let inFlightGeneration: Promise<unknown> | null = null;
let interruptCriteria: InstanceType<TransformersModule['InterruptableStoppingCriteria']> | null = null;
let generating = false;
let stopRequested = false;
let activeGenerationId: number | null = null;
let lifecycleTail: Promise<unknown> = Promise.resolve();
let lifecycleActiveCount = 0;

function runSerializedLifecycle(task: () => unknown) {
  lifecycleActiveCount += 1;
  const next = lifecycleTail.then(async () => {
    try {
      return await task();
    } finally {
      lifecycleActiveCount = Math.max(0, lifecycleActiveCount - 1);
    }
  });
  lifecycleTail = next.catch(() => {});
  return next;
}


function send(requestId: number, payload: UnknownRecord) {
  self.postMessage({ requestId, ...payload });
}

function emitStatusProgress(requestId: number, status: string, progress: number | null = 0) {
  send(requestId, { type: 'progress', progress: { status, progress } });
}

function createWasmRestartError() {
  const error = new Error('Cần khởi động lại Worker để chuyển sang WASM runtime chuẩn.') as Error & { code?: string };
  error.code = 'WASM_WORKER_RESTART_REQUIRED';
  return error;
}

function isInputOrTemplateError(error: unknown) {
  const code = (error as { code?: unknown } | null)?.code;
  if (typeof code === 'string' && ['INVALID_PROMPT', 'INVALID_CHAT_MESSAGES', 'CHAT_TEMPLATE_ERROR'].includes(code)) {
    return true;
  }
  const message = formatErrorMessage(error, '');
  return /Conversation roles must alternate|apply_chat_template|chat template/i.test(message);
}

function markWebGpuUnavailable(error: unknown, phase: 'nạp mô hình' | 'suy luận'): void {
  webgpuFailed = true;
  console.warn(`Demi: WebGPU lỗi khi ${phase}; chuyển sang WASM CPU cho phiên hiện tại.`, error);
}

type WasmRuntimeErrorKind = 'oom' | 'memory-bounds' | 'unaligned' | 'none';

function classifyWasmRuntimeError(error: unknown): WasmRuntimeErrorKind {
  const record = error !== null && typeof error === 'object'
    ? error as Record<string, unknown>
    : null;
  const message = formatErrorMessage(error, String(error ?? ''));
  if (/operation does not support unaligned accesses/i.test(message)) {
    return 'unaligned';
  }
  if (
    record?.code === 6 ||
    /ERROR_CODE\s*:\s*6|std::bad_alloc|bad_alloc|out of memory|cannot enlarge memory|cannot allocate/i.test(message)
  ) {
    return 'oom';
  }
  if (
    /memory access out of bounds|offset is out of bounds|wasm trap|unreachable/i.test(message) ||
    (error instanceof RangeError && /offset|bound/i.test(message))
  ) {
    return 'memory-bounds';
  }
  return 'none';
}

function createMemoryExhaustedError(cause: unknown, reason: 'oom' | 'memory-bounds' = 'oom'): Error & { code: string } {
  const detail = reason === 'memory-bounds'
    ? 'ONNX/WASM gặp lỗi vượt giới hạn bộ nhớ khi suy luận.'
    : LLM_MEMORY_EXHAUSTED_NOTE;
  const error = new Error(
    `${detail} Hãy thử lại sau khi giải phóng bộ nhớ trình duyệt.`,
    { cause },
  ) as Error & { code: string };
  error.code = LLM_MEMORY_EXHAUSTED_CODE;
  return error;
}

const IN_FLIGHT_DRAIN_MS = 2_000;

async function waitForInFlightDrain(promise: Promise<unknown> | null, timeoutMs = IN_FLIGHT_DRAIN_MS): Promise<void> {
  if (!promise) return;
  let timer: ReturnType<typeof setTimeout> | null = null;
  try {
    await Promise.race([
      promise.catch(() => {}),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, timeoutMs);
      }),
    ]);
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

function releaseGeneratorReferences(target: TextGenerationGenerator | null): void {
  if (!target) return;
  try {
    target.tokenizer = null;
  } catch {
    // Ignore non-writable wrapper properties.
  }
  try {
    target.model = null;
  } catch {
    // Ignore non-writable wrapper properties.
  }
  try {
    target.processor = null;
  } catch {
    // Ignore non-writable wrapper properties.
  }
}

function resetLoadedModelState() {
  activeModelId = null;
  activeModelRevision = null;
  activeDevice = null;
  activeDtype = null;
  activeWasmThreads = 1;
  hasCompiledWebGpuShader = false;
}

async function disposeCurrentGenerator(message: string, drainTimeoutMs = IN_FLIGHT_DRAIN_MS): Promise<void> {
  const currentGenerator = generator;
  generator = null;
  hasCompiledWebGpuShader = false;
  interruptCriteria?.interrupt();
  if (inFlightGeneration) {
    await waitForInFlightDrain(inFlightGeneration, drainTimeoutMs);
  }
  if (!currentGenerator) return;
  try {
    if (typeof currentGenerator.dispose === 'function') {
      await currentGenerator.dispose();
    } else if (typeof currentGenerator.model?.dispose === 'function') {
      await currentGenerator.model.dispose();
    }
  } catch (error) {
    console.info(`Demi: ${message}`, error);
  } finally {
    releaseGeneratorReferences(currentGenerator);
  }
}

function emitCancelled(requestId: number, device: string | null = null, dtype: string | null = null) {
  send(requestId, {
    type: 'cancelled',
    text: '',
    stopped: true,
    device,
    dtype,
  });
}


function resolveModelDescriptor(candidate: unknown) {
  const descriptor = candidate as { id?: unknown; revision?: unknown } | null | undefined;
  const model = LLM_MODEL_CATALOG.find((item) =>
    typeof candidate === 'string'
      ? item.id === candidate
      : item.id === descriptor?.id && item.revision === descriptor?.revision
  );
  if (!model) {
    const error = new Error('Model descriptor chưa được xác minh trong danh mục.') as Error & { code?: string };
    error.code = 'INVALID_MODEL';
    throw error;
  }
  return model;
}

const WEBGPU_PIPELINE_STALL_MS = 45_000;
const WEBGPU_COLD_FIRST_TOKEN_TIMEOUT_MS = 60_000;
const WEBGPU_WARM_FIRST_TOKEN_TIMEOUT_MS = 25_000;
const REMOTE_METADATA_TIMEOUT_MS = 12_000;

function withTimeout(promise: Promise<unknown>, timeoutMs: number, message: string) {
  let timer: ReturnType<typeof setTimeout> | null = null;
  return Promise.race([
    promise,
    new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error(message)), timeoutMs);
    }),
  ]).finally(() => {
    if (timer !== null) clearTimeout(timer);
  });
}

type GetAvailableDtypesOptions = NonNullable<Parameters<TransformersModule['ModelRegistry']['get_available_dtypes']>[1]>;
type IsPipelineCachedOptions = NonNullable<Parameters<TransformersModule['ModelRegistry']['is_pipeline_cached']>[2]>;
type ClearPipelineCacheOptions = NonNullable<Parameters<TransformersModule['ModelRegistry']['clear_pipeline_cache']>[2]>;
type TextGenPipelineOptions = NonNullable<Parameters<TransformersModule['pipeline']>[2]>;
type StoppingCriteriaListConstructor = TransformersModule['StoppingCriteriaList'];
type StoppingCriteriaItem = Parameters<InstanceType<StoppingCriteriaListConstructor>['push']>[0];
type TextStreamerTokenizer = ConstructorParameters<TransformersModule['TextStreamer']>[0];

async function getAvailableDtypes(modelId: string, options: { revision?: string } = {}): Promise<string[]> {
  const { ModelRegistry } = await getTransformers();
  const cachedOptions: GetAvailableDtypesOptions = {
    ...options,
    local_files_only: true,
  };
  const cached = await ModelRegistry.get_available_dtypes(modelId, cachedOptions).catch(() => []);

  if (Array.isArray(cached) && cached.length > 0) {
    return [...new Set(cached)] as string[];
  }

  // Khi chưa có bản cache cục bộ, tra cứu metadata từ repository với timeout ngắn để tránh treo vô hạn.
  const remoteOptions: GetAvailableDtypesOptions = {
    ...options,
    local_files_only: false,
  };
  const remote = await withTimeout(
    ModelRegistry.get_available_dtypes(modelId, remoteOptions),
    REMOTE_METADATA_TIMEOUT_MS,
    'Hết thời gian kiểm tra định dạng mô hình từ máy chủ.'
  ).catch(() => []);

  return [...new Set([...(cached || []), ...((remote || []) as string[])])] as string[];
}

function getRuntimePreferences(model: CatalogModel) {
  const quantization = model.quantization || 'runtime-selected';
  const flexible = quantization === 'auto' || quantization === 'runtime-selected';
  return {
    expectedDevices: model.runtimeCompatibility?.expectedDevices || ['webgpu', 'wasm'],
    quantization,
    flexible,
    preferredWebGpuDtypes: flexible ? ['q4', 'q4f16', 'int8'] : [quantization],
    preferredWasmDtypes: model.runtimeCompatibility?.preferredWasmDtypes ||
      (flexible ? ['q4', 'int8'] : [quantization]),
  };
}

function filterAllowedDtypes(dtypes: readonly string[]): string[] {
  return dtypes.filter((item) => !DISALLOWED_DTYPES.has(item));
}

function adapterSupportsShaderF16(adapter: GPUAdapter | null | undefined): boolean {
  try {
    return Boolean(adapter?.features?.has?.('shader-f16'));
  } catch {
    return false;
  }
}

function selectWasmDtype(
  model: CatalogModel,
  dtypes: readonly string[],
  notFoundMessage: string,
  excludedDtypes: ReadonlySet<string> = failedWasmDtypes,
) {
  const { quantization, preferredWasmDtypes } = getRuntimePreferences(model);
  if (DISALLOWED_DTYPES.has(quantization)) {
    throw new Error('Không hỗ trợ định dạng không lượng tử hóa fp32: ' + quantization);
  }
  const allowed = filterAllowedDtypes(dtypes).filter((item) => !excludedDtypes.has(item));
  const dtype = preferredWasmDtypes.find((item) => allowed.includes(item));
  if (!dtype) throw new Error(notFoundMessage);
  return dtype;
}

async function chooseRuntime(model: CatalogModel): Promise<RuntimeChoice> {
  const { expectedDevices, quantization, flexible, preferredWebGpuDtypes } = getRuntimePreferences(model);
  if (!flexible && DISALLOWED_DTYPES.has(quantization)) {
    throw new Error('Không hỗ trợ định dạng lượng tử hóa fp32 hoặc q4f16: ' + quantization);
  }
  const rawDtypes = await getAvailableDtypes(model.id, { revision: model.revision });
  const dtypes = filterAllowedDtypes(rawDtypes);
  const canUseWebGPU = !webgpuFailed && expectedDevices.includes('webgpu');
  const adapter = canUseWebGPU && typeof navigator !== 'undefined' && navigator.gpu
    ? await navigator.gpu.requestAdapter().catch(() => null)
    : null;

  if (adapter && canUseWebGPU) {
    const supportsF16 = adapterSupportsShaderF16(adapter);
    const compatibleWebGpuDtypes = supportsF16
      ? preferredWebGpuDtypes
      : preferredWebGpuDtypes.filter((item) => item !== 'q4f16');
    const webGpuDtype = compatibleWebGpuDtypes.find((item) => dtypes.includes(item));
    if (webGpuDtype) {
      return { device: 'webgpu', dtype: webGpuDtype, reason: 'webgpu-q4', adapter };
    }
  }

  if (!flexible && !dtypes.includes(quantization)) {
    throw new Error('Model không cung cấp dtype đã cấu hình: ' + quantization);
  }

  if (!expectedDevices.includes('wasm')) {
    throw new Error('Model yêu cầu WebGPU với định dạng q4 nhưng không khả dụng trên thiết bị hiện tại.');
  }

  const dtype = selectWasmDtype(
    model,
    dtypes,
    'Model không có định dạng lượng tử hóa tương thích với WASM (cần q4, q4f16 hoặc int8).',
  );

  return {
    device: 'wasm',
    dtype,
    reason: adapter ? 'webgpu-incompatible-use-wasm' : 'webgpu-unavailable',
  };
}

async function chooseWasmRuntime(
  model: CatalogModel,
  excludedDtypes: ReadonlySet<string> = failedWasmDtypes,
): Promise<RuntimeChoice> {
  const { expectedDevices } = getRuntimePreferences(model);
  if (!expectedDevices.includes('wasm')) {
    throw new Error('Model không cho phép chuyển sang WASM khi WebGPU gặp lỗi.');
  }

  const dtypes = await getAvailableDtypes(model.id, { revision: model.revision });
  const dtype = selectWasmDtype(
    model,
    dtypes,
    'Model không có định dạng WASM tương thích với cấu hình hiện tại (cần q4, q4f16 hoặc int8).',
    excludedDtypes,
  );
  return { device: 'wasm', dtype, reason: 'wasm-fallback' };
}

interface StorageBudget {
  supported: boolean;
  cached?: boolean;
  known?: boolean;
  sufficient: boolean;
  downloadBytes?: number;
  remaining?: number;
  required?: number;
  warning?: string;
}

async function checkStorage(modelId: string, options: { revision?: string }, cached = false): Promise<StorageBudget> {
  if (cached) return { supported: true, cached: true, sufficient: true };
  if (typeof navigator === 'undefined' || !navigator.storage?.estimate) {
    return { supported: false, sufficient: true };
  }

  try {
    const estimate = await navigator.storage.estimate();
    const quota = Number(estimate.quota);
    if (!Number.isFinite(quota) || quota <= 0) {
      return { supported: true, known: false, sufficient: true };
    }

    const { ModelRegistry } = await getTransformers();
    const files = await ModelRegistry.get_pipeline_files('text-generation', modelId);
    const metadata = await Promise.all(
      files.map((file) => ModelRegistry.get_file_metadata(
        modelId, file, { revision: options.revision }
      ))
    );
    const downloadBytes = metadata.reduce(
      (sum: number, item: { size?: unknown } | null | undefined) => sum + (Number(item?.size) || 0),
      0
    );
    const remaining = Math.max(0, quota - Number(estimate.usage || 0));
    const required = Math.ceil(downloadBytes * 1.5);
    return {
      supported: true,
      known: true,
      downloadBytes,
      remaining,
      required,
      sufficient: remaining >= required,
    };
  } catch (error) {
    return {
      supported: true,
      known: false,
      sufficient: true,
      warning: formatErrorMessage(error, 'Không thể ước lượng dung lượng.'),
    };
  }
}

async function unload() {
  stopRequested = true;
  try {
    await disposeCurrentGenerator('không thể giải phóng hoàn toàn pipeline khi unload.', 1_500);
  } finally {
    interruptCriteria = null;
    resetLoadedModelState();
  }
}

function progressCallback(requestId: number) {
  let lastEmitAt = 0;
  let lastStatus = '';
  return (event: UnknownRecord) => {
    const status = (event.status as string) || 'loading';
    const rawProgress = event.progress;
    const progress = typeof rawProgress === 'number' && Number.isFinite(rawProgress) ? rawProgress : null;
    const now = Date.now();
    const isProgressTick = status === 'progress' && (progress === null || progress < 100);
    if (isProgressTick && status === lastStatus && now - lastEmitAt < 80) {
      return;
    }
    lastEmitAt = now;
    lastStatus = status;
    send(requestId, {
      type: 'progress',
      progress: {
        status,
        file: event.file || '',
        progress,
        loaded: event.loaded || 0,
        total: event.total || 0,
      },
    });
  };
}

function setOnnxWebGpuAdapter(transformers: unknown, adapter: unknown) {
  const env = (transformers as {
    env?: { backends?: { onnx?: { webgpu?: { powerPreference?: unknown; adapter?: unknown } } } };
  } | null | undefined)?.env;
  const webgpuEnv = env?.backends?.onnx?.webgpu;
  if (!webgpuEnv) return;
  webgpuEnv.powerPreference = undefined;
  webgpuEnv.adapter = adapter || undefined;
}

async function createPipeline(
  model: CatalogModel,
  options: RuntimeChoice,
  requestId: number,
  threadLimit?: number,
): Promise<TextGenerationGenerator> {
  const transformers = await getTransformers();
  const { pipeline } = transformers;
  const { adapter, reason: _reason, ...pipelineOptions } = options;
  setOnnxWebGpuAdapter(transformers, pipelineOptions.device === 'webgpu' ? adapter : null);
  configureOnnxWasmPaths(transformers, pipelineOptions.device, threadLimit);
  initializedWasmDevice = pipelineOptions.device;
  if (pipelineOptions.device === 'wasm') {
    const optimalThreads = resolveOptimalWasmThreads();
    activeWasmThreads = threadLimit === undefined
      ? optimalThreads
      : Math.max(1, Math.min(optimalThreads, Math.floor(threadLimit)));
  } else {
    activeWasmThreads = 1;
    hasCompiledWebGpuShader = false;
  }

  const createOptions: TextGenPipelineOptions = {
    device: pipelineOptions.device as TextGenPipelineOptions['device'],
    dtype: pipelineOptions.dtype as TextGenPipelineOptions['dtype'],
    revision: model.revision,
    progress_callback: progressCallback(requestId) as TextGenPipelineOptions['progress_callback'],
    session_options: pipelineOptions.device === 'wasm'
      ? { enableCpuMemArena: false, enableMemPattern: false }
      : { enableMemPattern: false },
  };

  if (pipelineOptions.device !== 'webgpu') {
    return pipeline('text-generation', model.id, createOptions) as unknown as Promise<TextGenerationGenerator>;
  }

  // Bảo vệ khỏi trường hợp WebGPU shader/session bị treo sau khi tải tệp xong.
  let stallTimer: ReturnType<typeof setTimeout> | null = null;
  let settled = false;
  const baseProgress = progressCallback(requestId);
  const resetStallTimer = (rejectStall: (reason?: unknown) => void) => {
    if (stallTimer !== null) clearTimeout(stallTimer);
    stallTimer = setTimeout(() => {
      if (!settled) {
        settled = true;
        stallTimer = null;
        rejectStall(new Error('Khởi tạo WebGPU vượt quá thời gian chờ; chuyển sang WASM.'));
      }
    }, WEBGPU_PIPELINE_STALL_MS);
  };

  return new Promise<TextGenerationGenerator>((resolve, reject) => {
    resetStallTimer(reject);
    const webGpuOptions: TextGenPipelineOptions = {
      ...createOptions,
      progress_callback: ((event: UnknownRecord) => {
        if (settled) return;
        resetStallTimer(reject);
        baseProgress(event);
      }) as TextGenPipelineOptions['progress_callback'],
    };
    pipeline('text-generation', model.id, webGpuOptions).then((instance) => {
      if (settled) {
        instance?.dispose?.().catch?.(() => {});
        return;
      }
      settled = true;
      if (stallTimer !== null) {
        clearTimeout(stallTimer);
        stallTimer = null;
      }
      resolve(instance as unknown as TextGenerationGenerator);
    }, (error) => {
      if (settled) return;
      settled = true;
      if (stallTimer !== null) {
        clearTimeout(stallTimer);
        stallTimer = null;
      }
      reject(error);
    });
  });
}

async function checkRuntimeBudget(model: CatalogModel, options: RuntimeChoice, budgetErrorPrefix: string, causeError?: unknown) {
  const { ModelRegistry } = await getTransformers();
  const modelOptions: IsPipelineCachedOptions = {
    device: options.device as IsPipelineCachedOptions['device'],
    dtype: options.dtype as IsPipelineCachedOptions['dtype'],
    revision: model.revision,
  };
  const cached = await ModelRegistry.is_pipeline_cached(
    'text-generation', model.id, modelOptions
  ).catch(() => false);
  const budget = await checkStorage(model.id, { revision: model.revision }, cached);
  if (!budget.sufficient) {
    throw new Error(
      `${budgetErrorPrefix}: cần khoảng ` +
      Math.ceil((budget.required ?? 0) / 1048576) +
      ' MiB, còn ' + Math.floor((budget.remaining ?? 0) / 1048576) + ' MiB.',
      causeError ? { cause: causeError } : undefined
    );
  }
  return { options, cached, budget };
}

async function prepareWasmFallback(model: CatalogModel, causeError: unknown, budgetErrorPrefix: string) {
  const options = await chooseWasmRuntime(model);
  return checkRuntimeBudget(model, options, budgetErrorPrefix, causeError);
}

async function load(
  requestId: number,
  candidate: unknown,
  runtimeOptions: { forceWasm?: boolean; supportsWasmWorkerRestart?: boolean } = {},
) {
  const model = resolveModelDescriptor(candidate || DEFAULT_LLM_MODEL);
  const selectedId = model.id;
  const forceWasm = Boolean(runtimeOptions.forceWasm);
  const supportsWasmWorkerRestart = Boolean(runtimeOptions.supportsWasmWorkerRestart);

  if (
    generator &&
    activeModelId === selectedId &&
    activeModelRevision === model.revision &&
    (!forceWasm || activeDevice === 'wasm')
  ) {
    send(requestId, {
      type: 'loaded',
      modelId: activeModelId,
      revision: activeModelRevision,
      device: activeDevice,
      dtype: activeDtype,
      cached: true,
    });
    return;
  }

  await getTransformers();
  await unload();
  if (!legacyCachePurged) {
    legacyCachePurged = true;
    await purgeLegacyModelCaches();
  }
  emitStatusProgress(requestId, 'checking', 0);

  let options = forceWasm || webgpuFailed || initializedWasmDevice === 'wasm'
    ? await chooseWasmRuntime(model)
    : await chooseRuntime(model);
  let { cached, budget } = await checkRuntimeBudget(model, options, 'Không đủ dung lượng');

  emitStatusProgress(requestId, cached ? 'loading-cache' : 'downloading', 0);

  try {
    generator = await createPipeline(model, options, requestId);
  } catch (initialError) {
    generator = null;
    if (options.device !== 'webgpu' || isAbortError(initialError)) throw initialError;

    markWebGpuUnavailable(initialError, 'nạp mô hình');

    emitStatusProgress(requestId, 'gpu-fallback', null);

    ({ options, cached, budget } = await prepareWasmFallback(
      model,
      initialError,
      'Không đủ dung lượng cho WASM fallback'
    ));

    if (supportsWasmWorkerRestart && initializedWasmDevice === 'webgpu') {
      throw createWasmRestartError();
    }

    emitStatusProgress(requestId, cached ? 'loading-cache' : 'downloading', 0);
    generator = await createPipeline(model, options, requestId);
  }

  activeModelId = selectedId;
  activeModelRevision = model.revision;
  activeDevice = options.device;
  activeDtype = options.dtype;
  send(requestId, {
    type: 'loaded',
    modelId: activeModelId,
    revision: activeModelRevision,
    device: activeDevice,
    dtype: activeDtype,
    cached,
    storage: budget,
    runtimeReason: options.reason,
  });
}

function getInferenceRuntimeProfile(device: string | null, wasmThreads = activeWasmThreads) {
  if (device === 'webgpu') {
    return {
      maxPairs: 3,
      maxChars: 1800,
      maxItemChars: 700,
      maxContextItems: 3,
      maxContextChars: 600,
      defaultMaxNewTokens: 384,
      doSample: true,
      topK: 24,
    };
  }
  if (wasmThreads > 1 && isWasmMultiThreadingSupported()) {
    return {
      maxPairs: 2,
      maxChars: 1400,
      maxItemChars: 600,
      maxContextItems: 2,
      maxContextChars: 550,
      defaultMaxNewTokens: 256,
      doSample: true,
      topK: 20,
    };
  }
  // Khi WASM chạy đơn luồng (!crossOriginIsolated hoặc sau phục hồi bộ nhớ), thu gọn ngữ cảnh và dùng greedy decoding để tránh tăng heap và giảm độ trễ.
  return {
    maxPairs: 1,
    maxChars: 900,
    maxItemChars: 450,
    maxContextItems: 2,
    maxContextChars: 500,
    defaultMaxNewTokens: 256,
    doSample: false,
    topK: 0,
  };
}

function buildGenerationOptions(
  payload: UnknownRecord,
  streamer: unknown,
  criteria: StoppingCriteriaItem,
  StoppingCriteriaList: StoppingCriteriaListConstructor,
  runtimeProfile: RuntimeProfile,
) {
  const modelDefault =
    LLM_MODEL_CATALOG.find((item) => item.id === activeModelId)?.maxNewTokens || 384;
  const requestedTokens = Number(payload.maxNewTokens);
  const capTokens = runtimeProfile?.defaultMaxNewTokens ?? modelDefault;
  const rawMaxTokens = Number.isFinite(requestedTokens) && requestedTokens > 0
    ? (runtimeProfile?.doSample === false ? Math.min(requestedTokens, capTokens) : requestedTokens)
    : Math.min(modelDefault, capTokens);
  const doSample = runtimeProfile?.doSample ?? true;

  const stoppingCriteriaList = new StoppingCriteriaList();
  stoppingCriteriaList.push(criteria);

  return {
    max_length: 1024,
    max_new_tokens: Math.max(32, Math.min(rawMaxTokens, 384)),
    do_sample: doSample,
    ...(doSample
      ? {
          temperature: Math.max(0.1, Math.min(Number(payload.temperature) || 0.65, 1.2)),
          ...(runtimeProfile?.topK ? { top_k: runtimeProfile.topK } : {}),
        }
      : {}),
    repetition_penalty: 1.08,
    streamer,
    stopping_criteria: stoppingCriteriaList,
  };
}

async function generate(requestId: number, payload: UnknownRecord) {
  if (generating || lifecycleActiveCount > 0) {
    const error = new Error('Mô hình đang xử lý yêu cầu khác.') as Error & { code?: string };
    error.code = 'BUSY';
    throw error;
  }
  if (!generator) {
    const error = new Error('Chưa nạp mô hình AI.') as Error & { code?: string };
    error.code = 'NOT_READY';
    throw error;
  }

  generating = true;
  activeGenerationId = requestId;
  stopRequested = false;
  let webgpuFallbackAttempted = false;
  let wasmRecoveryAttempted = false;
  let wasmDtypeFallbackAttempted = false;

  try {
    // A model can only be generated after load(), which initializes this module.
    // The synchronous fast path keeps the existing generation protocol immediate.
    const transformers = transformersModule || await getTransformers();
    const {
      InterruptableStoppingCriteria,
      StoppingCriteriaList,
      TextStreamer,
    } = transformers;
    interruptCriteria = new InterruptableStoppingCriteria();
    const initialProfile = getInferenceRuntimeProfile(activeDevice, activeWasmThreads);
    let messages = buildAlternatingChatMessages(payload, initialProfile);
    let emittedAnyToken = false;

    const runManagedGeneration = async ({
      firstTokenTimeoutMs = null,
      runtimeProfile = initialProfile,
      currentMessages = messages,
    }: {
      firstTokenTimeoutMs?: number | null;
      runtimeProfile?: RuntimeProfile;
      currentMessages?: ReturnType<typeof buildAlternatingChatMessages>;
    } = {}) => {
      let generatedText = '';
      let firstTokenTimer: ReturnType<typeof setTimeout> | null = null;
      let timedOut = false;
      const clearFirstTokenTimer = () => {
        if (firstTokenTimer !== null) {
          clearTimeout(firstTokenTimer);
          firstTokenTimer = null;
        }
      };

      let gen: TextGenerationGenerator | null = generator;
      if (!gen) throw new Error('LLM generator is not loaded.');
      let streamer: InstanceType<TransformersModule['TextStreamer']> | null = new TextStreamer(
        gen.tokenizer as TextStreamerTokenizer,
        {
          skip_prompt: true,
          skip_special_tokens: true,
          callback_function: (chunk) => {
            if (stopRequested || timedOut || !chunk) return;
            clearFirstTokenTimer();
            if (activeDevice === 'webgpu') {
              hasCompiledWebGpuShader = true;
            }
            generatedText += chunk;
            emittedAnyToken = true;
            send(requestId, { type: 'token', token: chunk });
          },
        },
      );

      const activeCriteria = interruptCriteria ?? new InterruptableStoppingCriteria();
      interruptCriteria = activeCriteria;
      const rawPromise = Promise.resolve(gen(
        currentMessages,
        buildGenerationOptions(
          payload,
          streamer,
          activeCriteria,
          StoppingCriteriaList,
          runtimeProfile,
        )
      ));
      // Drop local wrapper references immediately after dispatching so GC can reclaim
      // old model/tokenizer objects once dispose() runs on downgrade.
      gen = null;
      streamer = null;
      const trackedPromise = rawPromise.finally(() => {
        if (inFlightGeneration === trackedPromise) {
          inFlightGeneration = null;
        }
      });
      // Prevent unhandled rejections if a timed-out WebGPU run rejects after fallback begins.
      trackedPromise.catch(() => {});
      inFlightGeneration = trackedPromise;

      if (firstTokenTimeoutMs && firstTokenTimeoutMs > 0) {
        let rejectTimeout: ((reason: Error) => void) | null = null;
        const timeoutPromise = new Promise<never>((_, reject) => {
          rejectTimeout = reject;
          firstTokenTimer = setTimeout(() => {
            if (!stopRequested && !emittedAnyToken) {
              timedOut = true;
              activeCriteria.interrupt();
              rejectTimeout?.(new Error('WebGPU không phản hồi token đầu tiên kịp thời.'));
            }
          }, firstTokenTimeoutMs);
        });
        try {
          await Promise.race([trackedPromise, timeoutPromise]);
          if (activeDevice === 'webgpu' && !timedOut) {
            hasCompiledWebGpuShader = true;
          }
        } catch (error) {
          if (timedOut) {
            await waitForInFlightDrain(trackedPromise);
          }
          throw error;
        } finally {
          rejectTimeout = null;
          clearFirstTokenTimer();
        }
      } else {
        await trackedPromise;
        if (activeDevice === 'webgpu') {
          hasCompiledWebGpuShader = true;
        }
      }
      return generatedText;
    };

    const runWithWasmRecovery = async (
      runtimeProfile: RuntimeProfile,
      firstTokenTimeoutMs: number | null = null,
    ): Promise<string> => {
      try {
        return await runManagedGeneration({
          runtimeProfile,
          firstTokenTimeoutMs,
          currentMessages: messages,
        });
      } catch (error) {
        const errorKind = classifyWasmRuntimeError(error);
        if (
          activeDevice !== 'wasm' ||
          stopRequested ||
          (errorKind !== 'oom' && errorKind !== 'memory-bounds')
        ) {
          throw error;
        }

        const model = resolveModelDescriptor(activeModelId);
        const currentDtype = activeDtype;
        if (!currentDtype) throw error;

        // Step 1: Downgrade multi-threaded WASM to single-threaded compact mode
        // to eliminate shared-heap/KV-cache races during dynamic decode.
        if (!wasmRecoveryAttempted && activeWasmThreads > 1) {
          wasmRecoveryAttempted = true;
          if (emittedAnyToken) {
            emittedAnyToken = false;
            send(requestId, { type: 'reset' });
          }

          await disposeCurrentGenerator('không thể giải phóng pipeline WASM trước khi giảm số luồng.');

          generator = await createPipeline(
            model,
            { device: 'wasm', dtype: currentDtype, reason: 'wasm-out-of-memory-retry' },
            requestId,
            1,
          );
          activeDevice = 'wasm';
          activeDtype = currentDtype;
          interruptCriteria = new InterruptableStoppingCriteria();
          const compactProfile = getInferenceRuntimeProfile('wasm', 1);
          messages = buildAlternatingChatMessages(payload, compactProfile);
          send(requestId, {
            type: 'runtime-changed',
            device: 'wasm',
            dtype: currentDtype,
            reason: errorKind === 'memory-bounds' ? 'wasm-memory-recovery' : 'wasm-out-of-memory-retry',
          });
          return runWithWasmRecovery(compactProfile);
        }

        // Step 2: For memory-bounds traps (e.g. 4-bit block-quantized kernels on WASM),
        // promote to the next safe quantized dtype (e.g. q4 -> int8) on one thread.
        if (errorKind === 'memory-bounds' && !wasmDtypeFallbackAttempted) {
          failedWasmDtypes.add(currentDtype);
          let fallbackChoice: RuntimeChoice | null = null;
          try {
            fallbackChoice = await chooseWasmRuntime(model, failedWasmDtypes);
          } catch {
            fallbackChoice = null;
          }
          if (fallbackChoice && fallbackChoice.dtype !== currentDtype) {
            wasmDtypeFallbackAttempted = true;
            if (emittedAnyToken) {
              emittedAnyToken = false;
              send(requestId, { type: 'reset' });
            }

            await disposeCurrentGenerator('không thể giải phóng pipeline WASM trước khi đổi định dạng an toàn.');

            generator = await createPipeline(
              model,
              { device: 'wasm', dtype: fallbackChoice.dtype, reason: 'wasm-dtype-fallback' },
              requestId,
              1,
            );
            activeDevice = 'wasm';
            activeDtype = fallbackChoice.dtype;
            interruptCriteria = new InterruptableStoppingCriteria();
            const compactProfile = getInferenceRuntimeProfile('wasm', 1);
            messages = buildAlternatingChatMessages(payload, compactProfile);
            send(requestId, {
              type: 'runtime-changed',
              device: 'wasm',
              dtype: fallbackChoice.dtype,
              reason: 'wasm-dtype-fallback',
            });
            return runManagedGeneration({
              runtimeProfile: compactProfile,
              currentMessages: messages,
            });
          }
        }

        throw error;
      }
    };

    let text: string;
    try {
      const webGpuTimeoutMs = activeDevice === 'webgpu'
        ? (hasCompiledWebGpuShader ? WEBGPU_WARM_FIRST_TOKEN_TIMEOUT_MS : WEBGPU_COLD_FIRST_TOKEN_TIMEOUT_MS)
        : null;
      text = await runWithWasmRecovery(initialProfile, webGpuTimeoutMs);
    } catch (gpuError) {
      if (stopRequested) {
        emitCancelled(requestId, activeDevice, activeDtype);
        return;
      }
      if (isAbortError(gpuError)) throw gpuError;
      if (isInputOrTemplateError(gpuError) || activeDevice !== 'webgpu') {
        throw gpuError;
      }

      markWebGpuUnavailable(gpuError, 'suy luận');
      webgpuFallbackAttempted = true;

      if (emittedAnyToken) {
        emittedAnyToken = false;
        send(requestId, { type: 'reset' });
      }

      emitStatusProgress(requestId, 'gpu-runtime-fallback', null);

      await disposeCurrentGenerator('không thể giải phóng hoàn toàn pipeline WebGPU sau lỗi runtime.');
      activeDevice = null;
      activeDtype = null;

      const model = LLM_MODEL_CATALOG.find((item) => item.id === activeModelId) as CatalogModel;
      const { options: fallback } = await prepareWasmFallback(
        model,
        gpuError,
        'GPU inference thất bại và không đủ dung lượng để chuyển sang WASM'
      );

      // Người dùng có thể bấm dừng trong lúc kiểm tra dtype/dung lượng.
      if (stopRequested) {
        resetLoadedModelState();
        emitCancelled(requestId);
        return;
      }

      if (payload.supportsWasmWorkerRestart && initializedWasmDevice === 'webgpu') {
        resetLoadedModelState();
        throw createWasmRestartError();
      }

      try {
        generator = await createPipeline(model, fallback, requestId);
      } catch (fallbackError) {
        generator = null;
        resetLoadedModelState();
        throw new Error(
          'WebGPU inference thất bại; WASM fallback cũng không tải được: ' +
          formatErrorMessage(fallbackError, String(fallbackError)),
          { cause: fallbackError }
        );
      }

      // Không chạy lại nếu stop được gửi trong lúc pipeline WASM đang tải.
      if (stopRequested) {
        await disposeCurrentGenerator('không thể giải phóng pipeline WASM khi hủy yêu cầu.');
        resetLoadedModelState();
        emitCancelled(requestId);
        return;
      }

      activeDevice = fallback.device;
      activeDtype = fallback.dtype;
      interruptCriteria = new InterruptableStoppingCriteria();
      send(requestId, {
        type: 'runtime-changed',
        device: activeDevice,
        dtype: activeDtype,
        reason: 'webgpu-inference-failed',
      });
      const fallbackProfile = getInferenceRuntimeProfile(activeDevice, activeWasmThreads);
      messages = buildAlternatingChatMessages(payload, fallbackProfile);
      text = await runWithWasmRecovery(fallbackProfile);
    }

    send(requestId, {
      type: stopRequested ? 'cancelled' : 'complete',
      text,
      stopped: stopRequested,
      device: activeDevice,
      dtype: activeDtype,
    });
  } catch (error) {
    if (stopRequested) {
      emitCancelled(requestId, activeDevice, activeDtype);
      return;
    }
    const errorKind = classifyWasmRuntimeError(error);
    if (errorKind === 'oom' || errorKind === 'memory-bounds') {
      await disposeCurrentGenerator('không thể giải phóng pipeline sau lỗi bộ nhớ.');
      resetLoadedModelState();
      throw createMemoryExhaustedError(error, errorKind);
    }
    if (errorKind === 'unaligned') {
      await disposeCurrentGenerator('không thể giải phóng pipeline sau lỗi truy cập WASM không căn chỉnh.');
      resetLoadedModelState();
      const runtimeError = new Error(
        'ONNX/WASM gặp lỗi truy cập bộ nhớ không căn chỉnh; pipeline đã được giải phóng. Hãy tải lại mô hình rồi thử lại.',
        { cause: error },
      ) as Error & { code?: string };
      runtimeError.code = 'WASM_UNALIGNED_ACCESS';
      throw runtimeError;
    }
    if (webgpuFallbackAttempted || wasmRecoveryAttempted || wasmDtypeFallbackAttempted) {
      await disposeCurrentGenerator('không thể giải phóng pipeline WASM sau lỗi runtime.');
      resetLoadedModelState();
    }
    const generationError = error as Error & { code?: string };
    if (isInputOrTemplateError(generationError)) {
      generationError.code = generationError.code || 'CHAT_TEMPLATE_ERROR';
    } else {
      generationError.code = generationError.code || 'GENERATION_FAILED';
    }
    throw generationError;
  } finally {
    generating = false;
    activeGenerationId = null;
    interruptCriteria = null;
  }
}

function cancelGeneration(requestId: number) {
  if (!generating || activeGenerationId !== requestId) return;
  stopRequested = true;
  interruptCriteria?.interrupt();
}

self.addEventListener('message', async (event) => {
  const { requestId, type, ...payload } = event.data || {};
  if (!requestId || !type) return;

  try {
    if (type === 'load') {
      await runSerializedLifecycle(() => load(requestId, payload.model || payload.modelId, {
        forceWasm: payload.forceWasm,
        supportsWasmWorkerRestart: payload.supportsWasmWorkerRestart,
      }));
    } else if (type === 'generate') {
      await generate(requestId, payload);
    } else if (type === 'cancel' || type === 'stop') {
      cancelGeneration(requestId);
    } else if (type === 'unload') {
      await runSerializedLifecycle(async () => {
        await unload();
        send(requestId, { type: 'unloaded' });
      });
    } else if (type === 'remove-cache') {
      await runSerializedLifecycle(async () => {
        const { ModelRegistry } = await getTransformers();
        const model = resolveModelDescriptor(payload.model || DEFAULT_LLM_MODEL);
        const modelId = model.id;
        if (activeModelId === modelId && activeModelRevision === model.revision) {
          await unload();
        }
        failedWasmDtypes.clear();

        const dtypes = await getAvailableDtypes(modelId, {
          revision: model.revision,
        }).catch(() => ['q4', 'q4f16', 'int8']);
        const variants = dtypes?.length ? dtypes : [null];
        const results: { modelId: string; result: { filesDeleted?: number } }[] = [];
        for (const dtype of variants) {
          const clearOptions: ClearPipelineCacheOptions = {
            ...(dtype ? { dtype: dtype as ClearPipelineCacheOptions['dtype'] } : {}),
            revision: model.revision,
          };
          results.push({
            modelId,
            result: (await ModelRegistry.clear_pipeline_cache(
              'text-generation',
              modelId,
              clearOptions
            )) as { filesDeleted?: number },
          });
        }
        const legacyPurged = await purgeLegacyModelCaches();

        send(requestId, {
          type: 'cache-removed',
          result: {
            modelsProcessed: 1,
            variants: results.length,
            filesDeleted: results.reduce(
              (sum, item) => sum + (item.result.filesDeleted || 0),
              0
            ),
            legacyCacheEntriesDeleted: legacyPurged.cacheEntriesDeleted,
            legacyOpfsEntriesDeleted: legacyPurged.opfsEntriesDeleted,
            details: results,
          },
        });
      });
    }
  } catch (error) {
    send(requestId, {
      type: 'error',
      code: (error as { code?: string } | null)?.code || 'WORKER_REQUEST_FAILED',
      error: formatErrorMessage(error, 'LLM Worker gặp lỗi.'),
    });
  }
});
