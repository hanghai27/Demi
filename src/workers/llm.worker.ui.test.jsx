import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { DEFAULT_LLM_MODEL } from '../llm/modelCatalog.js';

const transformerMocks = vi.hoisted(() => ({
  getAvailableDtypes: vi.fn(),
  isPipelineCached: vi.fn(),
  pipeline: vi.fn(),
  interrupts: [],
  streamers: [],
}));

vi.mock('@huggingface/transformers', () => ({
  InterruptableStoppingCriteria: class {
    interrupt() {
      transformerMocks.interrupts.push(this);
    }
  },
  ModelRegistry: {
    get_available_dtypes: transformerMocks.getAvailableDtypes,
    is_pipeline_cached: transformerMocks.isPipelineCached,
  },
  StoppingCriteriaList: class {
    constructor(items) {
      this.items = items;
    }
  },
  TextStreamer: class {
    constructor(tokenizer, options) {
      this.tokenizer = tokenizer;
      this.callback_function = options.callback_function;
      transformerMocks.streamers.push(this);
    }
  },
  env: {},
  pipeline: transformerMocks.pipeline,
}));

const TERMINAL_TYPES = new Set(['complete', 'cancelled', 'error']);
function createWorkerHarness() {
  const listeners = new Map();
  return {
    messages: [],
    addEventListener(type, callback) {
      listeners.set(type, callback);
    },
    postMessage(message) {
      this.messages.push(message);
    },
    dispatch(data) {
      return listeners.get('message')({ data });
    },
  };
}

describe('LLM worker generation protocol', () => {
  let scope;
  let resolveGeneration;
  let rejectGeneration;
  let model;

  beforeEach(async () => {
    vi.resetModules();
    vi.clearAllMocks();
    transformerMocks.interrupts.length = 0;
    transformerMocks.streamers.length = 0;
    transformerMocks.getAvailableDtypes.mockResolvedValue(['q4']);
    transformerMocks.isPipelineCached.mockResolvedValue(true);

    model = vi.fn(() => new Promise((resolve, reject) => {
      resolveGeneration = resolve;
      rejectGeneration = reject;
    }));
    transformerMocks.pipeline.mockResolvedValue(model);
    scope = createWorkerHarness();
    vi.stubGlobal('self', scope);
    await import('./llm.worker.js');
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  async function loadModel() {
    await scope.dispatch({ requestId: 1, type: 'load', model: DEFAULT_LLM_MODEL });
  }

  function terminals(requestId) {
    return scope.messages.filter((message) =>
      message.requestId === requestId && TERMINAL_TYPES.has(message.type)
    );
  }

  it('streams tokens and completes exactly once', async () => {
    await loadModel();
    expect(transformerMocks.pipeline).toHaveBeenCalledWith(
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({ revision: DEFAULT_LLM_MODEL.revision })
    );
    const running = scope.dispatch({ requestId: 2, type: 'generate', prompt: 'hello' });
    transformerMocks.streamers[0].callback_function('hello');
    resolveGeneration();
    await running;

    expect(scope.messages).toContainEqual({ requestId: 2, type: 'token', token: 'hello' });
    expect(terminals(2)).toEqual([
      { requestId: 2, type: 'complete', text: 'hello' },
    ]);
  });

  it('cancels the generation during startup and ignores late tokens', async () => {
    await loadModel();
    const running = scope.dispatch({ requestId: 2, type: 'generate', prompt: 'hello' });

    await scope.dispatch({ requestId: 2, type: 'cancel' });
    transformerMocks.streamers[0].callback_function('late');
    resolveGeneration();
    await running;

    expect(transformerMocks.interrupts).toHaveLength(1);
    expect(scope.messages.filter((message) => message.type === 'token')).toHaveLength(0);
    expect(terminals(2)).toEqual([
      { requestId: 2, type: 'cancelled', text: '' },
    ]);
  });

  it('makes repeated and unknown cancellations harmless', async () => {
    await loadModel();
    const running = scope.dispatch({ requestId: 2, type: 'generate', prompt: 'hello' });

    await scope.dispatch({ requestId: 2, type: 'cancel' });
    await scope.dispatch({ requestId: 2, type: 'cancel' });
    await scope.dispatch({ requestId: 999, type: 'cancel' });
    resolveGeneration();
    await running;

    expect(terminals(2)).toHaveLength(1);
    expect(scope.messages.some((message) => message.requestId === 999)).toBe(false);
  });

  it('returns a BUSY error for a second concurrent generation', async () => {
    await loadModel();
    const first = scope.dispatch({ requestId: 2, type: 'generate', prompt: 'first' });
    await scope.dispatch({ requestId: 3, type: 'generate', prompt: 'second' });

    expect(scope.messages).toContainEqual({
      requestId: 3,
      type: 'error',
      code: 'BUSY',
      error: 'Mô hình đang xử lý yêu cầu khác.',
    });

    resolveGeneration();
    await first;
    expect(terminals(2)).toHaveLength(1);
  });

  it('ends a generation with one error when inference rejects', async () => {
    await loadModel();
    const running = scope.dispatch({ requestId: 2, type: 'generate', prompt: 'hello' });
    rejectGeneration(new Error('inference failed'));
    await running;

    expect(terminals(2)).toEqual([
      {
        requestId: 2,
        type: 'error',
        code: 'GENERATION_FAILED',
        error: 'inference failed',
      },
    ]);
  });
});
