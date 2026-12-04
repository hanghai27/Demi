import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { ChatInput, MessageBubble } from './features/chat/ChatComponents.jsx';
import LearningManager from './features/learning/learningFeature.jsx';
import App from './app/App.jsx';
import { DEFAULT_LLM_MODEL } from './engines/llm/modelCatalog.js';
import { createLLMClient } from './infrastructure/workers/workerClients.js';

describe("learningFlows.ui.test.jsx", () => {
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe('chat learning interactions', () => {
  it('prefills /learn and sends only after the user submits the completed command', () => {
    const onSendMessage = vi.fn();
    const onDraftChange = vi.fn();
    render(
      <ChatInput
        onSendMessage={onSendMessage}
        onDraftChange={onDraftChange}
        draft="/learn Câu hỏi về ngôn ngữ? |"
        onStopGenerating={vi.fn()}
        isStreaming={false}
        disabled={false}
      />
    );

    const input = screen.getByLabelText('Nhập câu hỏi cho trợ lý AI Demi');
    expect(input.value).toBe('/learn Câu hỏi về ngôn ngữ? |');
    expect(onSendMessage).not.toHaveBeenCalled();

    fireEvent.change(input, {
      target: { value: '/learn Câu hỏi về ngôn ngữ? | Câu trả lời đã nhập' },
    });
    fireEvent.submit(input.closest('form'));

    expect(onSendMessage).toHaveBeenCalledWith(
      '/learn Câu hỏi về ngôn ngữ? | Câu trả lời đã nhập'
    );
    expect(onDraftChange).toHaveBeenLastCalledWith('');
  });

  it('passes the original unknown question metadata to the teach action', () => {
    const onTeachQuestion = vi.fn();
    const original = 'Hãy giải thích một khái niệm mới?';
    render(
      <MessageBubble
        message={{
          id: 'unknown-1',
          sender: 'bot',
          text: 'Xin lỗi, mình chưa có thông tin.',
          time: '08:30',
          unknownQuestion: original,
          isStreaming: false,
        }}
        onTeachQuestion={onTeachQuestion}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: 'Dạy bot câu này' }));
    expect(onTeachQuestion).toHaveBeenCalledWith(original);
  });
});


describe('mobile navigation accessibility', () => {
  it('opens the topic drawer and closes it with Escape', () => {
    Object.defineProperty(HTMLElement.prototype, 'scrollTo', {
      configurable: true,
      value: vi.fn(),
    });

    render(<App />);
    fireEvent.click(screen.getByRole('button', { name: 'Mở danh sách chủ đề gợi ý' }));

    const dialog = screen.getByRole('dialog', { name: 'Menu gợi ý câu hỏi' });
    expect(dialog).toBeTruthy();
    expect(within(dialog).getByRole('button', { name: 'Đóng thanh bên' })).toBeTruthy();

    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('dialog', { name: 'Menu gợi ý câu hỏi' })).toBeNull();
  });
});

describe('application appearance', () => {
  it('starts in dark mode and persists the selected light mode', () => {
    window.localStorage.removeItem('demi_theme');
    Object.defineProperty(HTMLElement.prototype, 'scrollTo', {
      configurable: true,
      value: vi.fn(),
    });

    const { container } = render(<App />);
    const appRoot = container.querySelector('[data-theme]');
    expect(appRoot?.getAttribute('data-theme')).toBe('dark');

    fireEvent.click(screen.getByRole('button', { name: 'Chuyển sang chế độ sáng' }));
    expect(appRoot?.getAttribute('data-theme')).toBe('light');
    expect(window.localStorage.getItem('demi_theme')).toBe('light');

    fireEvent.click(screen.getByRole('button', { name: 'Chuyển sang chế độ tối' }));
    expect(appRoot?.getAttribute('data-theme')).toBe('dark');
    expect(window.localStorage.getItem('demi_theme')).toBe('dark');
  });
});

describe('offline application startup', () => {
  it('uses general bundled knowledge without making a network request', () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    Object.defineProperty(HTMLElement.prototype, 'scrollTo', {
      configurable: true,
      value: vi.fn(),
    });
    window.matchMedia = vi.fn().mockReturnValue({ matches: true });

    render(<App />);

    expect(screen.getByText('Trợ lý AI đa lĩnh vực - Demi')).toBeTruthy();
    const welcome = within(screen.getByTestId('chat-messages-area'));
    expect(welcome.getByRole('heading', { name: 'Bạn muốn bắt đầu từ đâu?' })).toBeTruthy();
    expect(welcome.getByText('Giúp tôi phân tích một ý tưởng và tìm các hướng tiếp cận.')).toBeTruthy();
    expect(welcome.queryByText('Bảng chữ cái tiếng Anh gồm những chữ nào?')).toBeNull();
    expect(screen.getByText('Giúp tôi tóm tắt một chủ đề và nêu những điểm cần kiểm chứng.')).toBeTruthy();
    expect(fetchMock).not.toHaveBeenCalled();
  });
});


describe('learning manager interactions', () => {
  const learned = [{
    id: 'learn-1',
    question: 'Câu hỏi về ngôn ngữ',
    answer: 'Câu trả lời cũ',
    keywords: ['ngôn ngữ', 'học tập'],
    status: 'approved',
  }];

  it('shows a loading state immediately and renders the requested knowledge page', async () => {
    const onLoadPage = vi.fn().mockResolvedValue({
      records: [{
        id: 'page-record-1',
        question: 'Kiến thức được tải theo trang?',
        answer: 'Đây là kết quả từ IndexedDB.',
        keywords: ['phân trang'],
        status: 'approved',
      }],
      nextCursor: null,
      hasMore: false,
    });

    render(
      <LearningManager
        learned={[]}
        unknown={[]}
        history={[]}
        onLoadPage={onLoadPage}
        onEdit={vi.fn()}
        onDelete={vi.fn()}
        onClearAll={vi.fn()}
        onExport={vi.fn()}
        onResolveExport={vi.fn()}
        onCancelExport={vi.fn()}
        onRestore={vi.fn()}
      />
    );

    expect(screen.getByText('Đang tải kiến thức...')).toBeTruthy();
    expect(await screen.findByText('Kiến thức được tải theo trang?')).toBeTruthy();
    expect(onLoadPage).toHaveBeenCalledWith({
      query: '',
      limit: 50,
      afterId: null,
    });
  });

  it('shows a recoverable error when a knowledge page cannot be loaded', async () => {
    const onLoadPage = vi.fn().mockRejectedValue(new Error('IndexedDB tạm thời không khả dụng.'));
    render(
      <LearningManager
        learned={[]}
        unknown={[]}
        history={[]}
        onLoadPage={onLoadPage}
        onEdit={vi.fn()}
        onDelete={vi.fn()}
        onClearAll={vi.fn()}
        onExport={vi.fn()}
        onResolveExport={vi.fn()}
        onCancelExport={vi.fn()}
        onRestore={vi.fn()}
      />
    );

    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain('IndexedDB tạm thời không khả dụng.');
  });

  it('removes the embedding model only after confirmation', () => {
    const onRemoveEmbeddingModel = vi.fn();
    vi.spyOn(window, 'confirm')
      .mockReturnValueOnce(false)
      .mockReturnValueOnce(true);
    render(
      <LearningManager
        learned={learned}
        unknown={[]}
        history={[]}
        onEdit={vi.fn()}
        onDelete={vi.fn()}
        onClearAll={vi.fn()}
        onExport={vi.fn()}
        onResolveExport={vi.fn()}
        onCancelExport={vi.fn()}
        onRestore={vi.fn()}
        onInstallEmbeddingModel={vi.fn()}
        onRemoveEmbeddingModel={onRemoveEmbeddingModel}
        embeddingState={{ status: 'ready', progress: null, error: '' }}
      />
    );

    const removeButton = screen.getByRole('button', { name: 'Gỡ mô hình' });
    fireEvent.click(removeButton);
    expect(onRemoveEmbeddingModel).not.toHaveBeenCalled();

    fireEvent.click(removeButton);
    expect(onRemoveEmbeddingModel).toHaveBeenCalledOnce();
  });

  it('searches and edits a learned question and answer', () => {
    const onEdit = vi.fn();
    render(
      <LearningManager
        learned={learned}
        unknown={[]}
        history={[]}
        originalCount={20}
        onEdit={onEdit}
        onDelete={vi.fn()}
        onClearAll={vi.fn()}
        onExport={vi.fn()}
        onResolveExport={vi.fn()}
        onCancelExport={vi.fn()}
        onRestore={vi.fn()}
      />
    );

    fireEvent.change(screen.getByPlaceholderText('Tìm câu hỏi, câu trả lời, từ khóa...'), {
      target: { value: 'cau hoi ve ngon ngu' },
    });
    expect(screen.getByText('Câu hỏi về ngôn ngữ')).toBeTruthy();

    fireEvent.click(screen.getByTitle('Sửa'));
    fireEvent.change(screen.getByLabelText('Câu hỏi'), {
      target: { value: 'Câu hỏi về thuật toán?' },
    });
    fireEvent.change(screen.getByLabelText('Câu trả lời'), {
      target: { value: 'Câu trả lời về thuật toán.' },
    });
    fireEvent.click(screen.getByText('Lưu thay đổi'));

    expect(onEdit).toHaveBeenCalledWith('learn-1', {
      question: 'Câu hỏi về thuật toán?',
      answer: 'Câu trả lời về thuật toán.',
    });
  });

  it('shows unknown questions and restores a learning-history snapshot', () => {
    const onRestore = vi.fn();
    const snapshot = { learned, unknown: [], history: [] };
    render(
      <LearningManager
        learned={[]}
        unknown={[{ question: 'Câu hỏi chưa biết?', createdAt: '2026-12-01T00:00:00.000Z' }]}
        history={[{ action: 'delete', question: 'Đã xóa một mục', at: '2026-12-01T00:00:00.000Z', before: snapshot }]}
        originalCount={20}
        onEdit={vi.fn()}
        onDelete={vi.fn()}
        onClearAll={vi.fn()}
        onExport={vi.fn()}
        onResolveExport={vi.fn()}
        onCancelExport={vi.fn()}
        onRestore={onRestore}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: /Chưa biết/ }));
    expect(screen.getByText('Câu hỏi chưa biết?')).toBeTruthy();

    fireEvent.click(within(screen.getByRole('navigation', { name: 'Các mục quản lý học tập' }))
      .getByRole('button', { name: /^Lịch sử\s+\d+$/ }));
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    fireEvent.click(screen.getByText('Khôi phục trước thay đổi'));
    expect(onRestore).toHaveBeenCalledWith(snapshot);
  });

  it('lets the user choose which answer to keep during export conflict review', () => {
    const onResolveExport = vi.fn();
    render(
      <LearningManager
        learned={learned}
        unknown={[]}
        history={[]}
        originalCount={20}
        exportReview={{
          conflicts: [{
            entry: learned[0],
            existing: { id: 'alphabet', answer: 'Câu trả lời trong dữ liệu gốc' },
            reason: 'Câu hỏi có ngữ nghĩa gần giống nhưng câu trả lời khác',
          }],
          stats: { original: 20, learned: 1, added: 0, duplicates: 0, conflicts: 1, total: 20 },
        }}
        onEdit={vi.fn()}
        onDelete={vi.fn()}
        onClearAll={vi.fn()}
        onExport={vi.fn()}
        onResolveExport={onResolveExport}
        onCancelExport={vi.fn()}
        onRestore={vi.fn()}
      />
    );

    const choice = document.querySelector('[data-conflict-index="0"]');
    fireEvent.change(choice, { target: { value: 'keep_learned' } });
    fireEvent.click(screen.getByText('Áp dụng và tải JSON'));
    expect(onResolveExport).toHaveBeenCalledWith(['keep_learned']);
  });
  it('confirms individual deletion and clear-all actions', () => {
    const onDelete = vi.fn();
    const onClearAll = vi.fn();
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    render(
      <LearningManager
        learned={learned}
        unknown={[]}
        history={[]}
        originalCount={20}
        onEdit={vi.fn()}
        onDelete={onDelete}
        onClearAll={onClearAll}
        onExport={vi.fn()}
        onResolveExport={vi.fn()}
        onCancelExport={vi.fn()}
        onRestore={vi.fn()}
      />
    );

    fireEvent.click(screen.getByTitle('Xóa'));
    expect(onDelete).toHaveBeenCalledWith('learn-1');
    fireEvent.click(screen.getByText('Xóa toàn bộ'));
    expect(onClearAll).toHaveBeenCalledOnce();
  });

  it('keeps the editor open when the parent rejects a duplicate or invalid edit', () => {
    render(
      <LearningManager
        learned={learned}
        unknown={[]}
        history={[]}
        originalCount={20}
        onEdit={vi.fn(() => false)}
        onDelete={vi.fn()}
        onClearAll={vi.fn()}
        onExport={vi.fn()}
        onResolveExport={vi.fn()}
        onCancelExport={vi.fn()}
        onRestore={vi.fn()}
      />
    );
    fireEvent.click(screen.getByTitle('Sửa'));
    fireEvent.change(screen.getByLabelText('Câu trả lời'), {
      target: { value: 'Câu trả lời đã chỉnh sửa' },
    });
    fireEvent.click(screen.getByText('Lưu thay đổi'));
    expect(screen.getByLabelText('Câu hỏi')).toBeTruthy();
    expect(screen.getByLabelText('Câu trả lời').value).toBe('Câu trả lời đã chỉnh sửa');
  });

  it('displays the persisted lifetime learning count', () => {
    render(
      <LearningManager
        learned={learned}
        unknown={[]}
        history={[]}
        learningCount={42}
        originalCount={20}
        onEdit={vi.fn()}
        onDelete={vi.fn()}
        onClearAll={vi.fn()}
        onExport={vi.fn()}
        onResolveExport={vi.fn()}
        onCancelExport={vi.fn()}
        onRestore={vi.fn()}
      />
    );
    expect(screen.getByText('Tổng lượt học')).toBeTruthy();
    expect(screen.getByText('42')).toBeTruthy();
  });


  it('shows both sides of duplicate proposals and requires an explicit decision', () => {
    const onResolveReview = vi.fn();
    render(
      <LearningManager
        learned={learned}
        unknown={[]}
        history={[]}
        reviewProposals={[{
          proposalId: 'review-1',
          recordId: 'learn-1',
          createdAt: '2026-12-01T00:00:00.000Z',
          originalRecord: { question: 'Câu hỏi gốc?', answer: 'Câu trả lời cũ.' },
          proposedRecord: { question: 'Câu hỏi gốc?', answer: 'Câu trả lời đề xuất.' },
          similarity: 0.9,
        }]}
        onResolveReview={onResolveReview}
        onEdit={vi.fn()}
        onDelete={vi.fn()}
        onClearAll={vi.fn()}
        onExport={vi.fn()}
        onResolveExport={vi.fn()}
        onCancelExport={vi.fn()}
        onRestore={vi.fn()}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: /Rà soát/ }));
    expect(screen.getByText('Câu trả lời cũ.')).toBeTruthy();
    expect(screen.getByText('Câu trả lời đề xuất.')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Từ chối' }));
    expect(onResolveReview).toHaveBeenCalledWith('review-1', 'reject');
    fireEvent.click(screen.getByRole('button', { name: 'Chấp thuận phiên bản mới' }));
    expect(onResolveReview).toHaveBeenCalledWith('review-1', 'accept');
  });

  it('allows restoring an older version only as a new version', async () => {
    const onRestoreVersion = vi.fn().mockResolvedValue(true);
    const oldVersion = {
      versionId: 'version-old',
      status: 'superseded',
      createdAt: '2026-12-01T00:00:00.000Z',
      content: { question: learned[0].question, answer: 'Câu trả lời phiên bản cũ.' },
    };
    const onLoadVersions = vi.fn().mockResolvedValue([oldVersion]);
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    render(
      <LearningManager
        learned={learned}
        unknown={[]}
        history={[]}
        onLoadVersions={onLoadVersions}
        onRestoreVersion={onRestoreVersion}
        onEdit={vi.fn()}
        onDelete={vi.fn()}
        onClearAll={vi.fn()}
        onExport={vi.fn()}
        onResolveExport={vi.fn()}
        onCancelExport={vi.fn()}
        onRestore={vi.fn()}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: 'Lịch sử phiên bản' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Khôi phục phiên bản này' }));
    expect(onRestoreVersion).toHaveBeenCalledWith(oldVersion);
  });

  it('deletes one history item only after confirmation', () => {
    const onDeleteHistoryEntry = vi.fn();
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    render(
      <LearningManager
        learned={learned}
        unknown={[]}
        history={[
          { action: 'learn', question: 'Lịch sử cần xóa', at: '2026-12-01T00:00:00.000Z' },
          { action: 'edit', question: 'Lịch sử cần giữ', at: '2026-12-01T00:01:00.000Z' },
        ]}
        onEdit={vi.fn()}
        onDelete={vi.fn()}
        onClearAll={vi.fn()}
        onExport={vi.fn()}
        onResolveExport={vi.fn()}
        onCancelExport={vi.fn()}
        onRestore={vi.fn()}
        onDeleteHistoryEntry={onDeleteHistoryEntry}
        onClearHistory={vi.fn()}
      />
    );

    fireEvent.click(within(screen.getByRole('navigation', { name: 'Các mục quản lý học tập' }))
      .getByRole('button', { name: /^Lịch sử\s+\d+$/ }));
    fireEvent.click(screen.getByRole('button', { name: 'Xóa lịch sử: Lịch sử cần xóa' }));
    expect(onDeleteHistoryEntry).toHaveBeenCalledWith(0);
  });

  it('clears all history only after confirmation', () => {
    const onClearHistory = vi.fn();
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    render(
      <LearningManager
        learned={learned}
        unknown={[]}
        history={[{ action: 'learn', question: 'Một mục lịch sử' }]}
        onEdit={vi.fn()}
        onDelete={vi.fn()}
        onClearAll={vi.fn()}
        onExport={vi.fn()}
        onResolveExport={vi.fn()}
        onCancelExport={vi.fn()}
        onRestore={vi.fn()}
        onDeleteHistoryEntry={vi.fn()}
        onClearHistory={onClearHistory}
      />
    );

    fireEvent.click(within(screen.getByRole('navigation', { name: 'Các mục quản lý học tập' }))
      .getByRole('button', { name: /^Lịch sử\s+\d+$/ }));
    fireEvent.click(screen.getByRole('button', { name: 'Xóa toàn bộ lịch sử' }));
    expect(onClearHistory).toHaveBeenCalledOnce();
  });

});
});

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
    vi.stubGlobal('navigator', {
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue({
          features: new Set(['shader-f16']),
        }),
      },
    });

    model = vi.fn(() => new Promise((resolve, reject) => {
      resolveGeneration = resolve;
      rejectGeneration = reject;
    }));
    transformerMocks.pipeline.mockResolvedValue(model);
    scope = createWorkerHarness();
    vi.stubGlobal('self', scope);
    await import('./infrastructure/workers/llm.worker.js');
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
      {
        requestId: 2,
        type: 'complete',
        text: 'hello',
        stopped: false,
        device: 'wasm',
        dtype: 'q4',
      },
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
      {
        requestId: 2,
        type: 'cancelled',
        text: '',
        stopped: true,
        device: 'wasm',
        dtype: 'q4',
      },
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

  it('prefers q4f16 for auto quantization when WebGPU supports it', async () => {
    transformerMocks.getAvailableDtypes.mockResolvedValue(['q4', 'q4f16']);

    await loadModel();

    expect(transformerMocks.pipeline).toHaveBeenCalledWith(
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({ device: 'webgpu', dtype: 'q4f16' })
    );
  });

  it('rejects an untrusted model descriptor before touching the cache', async () => {
    await scope.dispatch({
      requestId: 9,
      type: 'remove-cache',
      model: { id: 'attacker/unknown-model', revision: 'main' },
    });

    expect(scope.messages).toContainEqual({
      requestId: 9,
      type: 'error',
      code: 'INVALID_MODEL',
      error: 'Model descriptor chưa được xác minh trong danh mục.',
    });
  });

  it('uses WASM when WebGPU is unavailable', async () => {
    vi.stubGlobal('navigator', {
      gpu: { requestAdapter: vi.fn().mockResolvedValue(null) },
    });

    await loadModel();

    expect(transformerMocks.pipeline).toHaveBeenCalledWith(
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({ device: 'wasm', dtype: 'q4' })
    );
    expect(scope.messages).toContainEqual(expect.objectContaining({
      requestId: 1,
      type: 'loaded',
      device: 'wasm',
      dtype: 'q4',
    }));
  });

  it('falls back to WASM when WebGPU model loading fails', async () => {
    transformerMocks.getAvailableDtypes.mockResolvedValue(['q4f16', 'q4']);
    transformerMocks.pipeline
      .mockRejectedValueOnce(new Error('WebGPU allocation failed'))
      .mockResolvedValueOnce(model);

    await loadModel();

    expect(transformerMocks.pipeline).toHaveBeenCalledTimes(2);
    expect(transformerMocks.pipeline).toHaveBeenNthCalledWith(
      1,
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({ device: 'webgpu', dtype: 'q4f16' })
    );
    expect(transformerMocks.pipeline).toHaveBeenNthCalledWith(
      2,
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({ device: 'wasm', dtype: 'q4' })
    );
    expect(scope.messages).toContainEqual(expect.objectContaining({
      requestId: 1,
      type: 'loaded',
      device: 'wasm',
      dtype: 'q4',
    }));
  });
});

describe("llmClient.ui.test.jsx", () => {
class MockWorker {
  static instances = [];

  constructor(url, options) {
    this.url = url;
    this.options = options;
    this.listeners = new Map();
    this.messages = [];
    this.terminated = false;
    MockWorker.instances.push(this);
  }

  addEventListener(type, callback) {
    const callbacks = this.listeners.get(type) || [];
    callbacks.push(callback);
    this.listeners.set(type, callbacks);
  }

  postMessage(message) {
    this.messages.push(message);
  }

  emit(type, data) {
    for (const callback of this.listeners.get(type) || []) {
      callback({ data, message: data?.message });
    }
  }

  terminate() {
    this.terminated = true;
  }
}

describe('LLM client worker bridge', () => {
  beforeEach(() => {
    MockWorker.instances = [];
    vi.stubGlobal('Worker', MockWorker);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('correlates model loading responses with the request', async () => {
    const client = createLLMClient();
    const promise = client.load(DEFAULT_LLM_MODEL);
    const worker = MockWorker.instances[0];
    const request = worker.messages[0];

    expect(request.model).toBe(DEFAULT_LLM_MODEL);
    worker.emit('message', {
      requestId: request.requestId,
      type: 'loaded',
      modelId: DEFAULT_LLM_MODEL.id,
      device: 'wasm',
      dtype: 'q4',
    });

    await expect(promise).resolves.toMatchObject({
      type: 'loaded',
      modelId: DEFAULT_LLM_MODEL.id,
      device: 'wasm',
    });
    client.dispose();
  });

  it('forwards streamed tokens and resolves after completion', async () => {
    const onToken = vi.fn();
    const client = createLLMClient();
    const promise = client.generate({ prompt: 'Xin chào' }, { onToken });
    const worker = MockWorker.instances[0];
    const request = worker.messages[0];

    worker.emit('message', {
      requestId: request.requestId,
      type: 'token',
      token: 'Demi',
    });
    worker.emit('message', {
      requestId: request.requestId,
      type: 'complete',
      text: 'Demi',
    });

    expect(onToken).toHaveBeenCalledWith('Demi');
    await expect(promise).resolves.toMatchObject({
      type: 'complete',
      text: 'Demi',
    });
    client.dispose();
  });

  it('forwards runtime fallback events without settling generation early', async () => {
    const onRuntimeChanged = vi.fn();
    const client = createLLMClient();
    const generation = client.generate(
      { prompt: 'test' },
      { onRuntimeChanged }
    );
    const worker = MockWorker.instances[0];
    const requestId = worker.messages[0].requestId;

    worker.emit('message', {
      requestId,
      type: 'runtime-changed',
      device: 'wasm',
      dtype: 'q4',
      reason: 'webgpu-inference-failed',
    });

    expect(onRuntimeChanged).toHaveBeenCalledWith({
      requestId,
      type: 'runtime-changed',
      device: 'wasm',
      dtype: 'q4',
      reason: 'webgpu-inference-failed',
    });

    worker.emit('message', {
      requestId,
      type: 'complete',
      text: 'done',
      device: 'wasm',
      dtype: 'q4',
    });

    await expect(generation).resolves.toMatchObject({
      type: 'complete',
      device: 'wasm',
      dtype: 'q4',
    });
    client.dispose();
  });

  it('terminates the worker after unloading the in-memory model', async () => {
    const client = createLLMClient();
    const promise = client.unload();
    const worker = MockWorker.instances[0];
    const request = worker.messages[0];

    worker.emit('message', {
      requestId: request.requestId,
      type: 'unloaded',
    });

    await expect(promise).resolves.toMatchObject({ type: 'unloaded' });
    expect(worker.terminated).toBe(true);
  });

  it('rejects a request when the worker reports an error', async () => {
    const client = createLLMClient();
    const promise = client.generate({ prompt: 'test' });
    const worker = MockWorker.instances[0];
    const request = worker.messages[0];

    worker.emit('message', {
      requestId: request.requestId,
      type: 'error',
      error: 'Model load failed',
    });

    await expect(promise).rejects.toThrow('Model load failed');
    client.dispose();
  });

  it('cancels the active generation using its original request id', async () => {
    const client = createLLMClient();
    const generation = client.generate({ prompt: 'test' });
    const worker = MockWorker.instances[0];
    const request = worker.messages[0];

    const cancellation = client.stop();

    expect(worker.messages[1]).toEqual({
      requestId: request.requestId,
      type: 'cancel',
    });
    worker.emit('message', {
      requestId: request.requestId,
      type: 'cancelled',
      text: 'partial',
    });

    await expect(generation).resolves.toMatchObject({ type: 'cancelled', text: 'partial' });
    await expect(cancellation).resolves.toMatchObject({ type: 'cancelled' });
  });

  it('sends only one cancellation when stop is called repeatedly', async () => {
    const client = createLLMClient();
    const generation = client.generate({ prompt: 'test' });
    const worker = MockWorker.instances[0];

    const firstStop = client.stop();
    const secondStop = client.stop();

    expect(worker.messages.filter((message) => message.type === 'cancel')).toHaveLength(1);
    worker.emit('message', {
      requestId: worker.messages[0].requestId,
      type: 'cancelled',
      text: '',
    });
    await Promise.all([generation, firstStop, secondStop]);
  });

  it('ignores a token that arrives after the generation terminal event', async () => {
    const onToken = vi.fn();
    const client = createLLMClient();
    const generation = client.generate({ prompt: 'test' }, { onToken });
    const worker = MockWorker.instances[0];
    const requestId = worker.messages[0].requestId;

    worker.emit('message', { requestId, type: 'cancelled', text: '' });
    worker.emit('message', { requestId, type: 'token', token: 'late' });

    await expect(generation).resolves.toMatchObject({ type: 'cancelled' });
    expect(onToken).not.toHaveBeenCalled();
  });

  it('does not send a cancellation for an unknown generation id', async () => {
    const client = createLLMClient();

    await expect(client.cancel(999)).resolves.toBeUndefined();
    expect(MockWorker.instances).toHaveLength(0);
  });

  it('settles an active generation as cancelled when disposed', async () => {
    const client = createLLMClient();
    const generation = client.generate({ prompt: 'test' });
    const worker = MockWorker.instances[0];
    const requestId = worker.messages[0].requestId;

    client.dispose();

    await expect(generation).resolves.toMatchObject({ requestId, type: 'cancelled' });
    expect(worker.terminated).toBe(true);
  });

  it('rejects a generation on worker failure and accepts requests after recreation', async () => {
    const client = createLLMClient();
    const firstGeneration = client.generate({ prompt: 'first' });
    const firstWorker = MockWorker.instances[0];

    firstWorker.emit('error', { message: 'worker crashed' });
    await expect(firstGeneration).rejects.toThrow('worker crashed');

    const nextGeneration = client.generate({ prompt: 'next' });
    const nextWorker = MockWorker.instances[1];
    expect(nextWorker).not.toBe(firstWorker);
    nextWorker.emit('message', {
      requestId: nextWorker.messages[0].requestId,
      type: 'complete',
      text: 'recovered',
    });
    await expect(nextGeneration).resolves.toMatchObject({ text: 'recovered' });
    client.dispose();
  });
});
});
