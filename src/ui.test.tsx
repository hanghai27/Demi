import { useRef, type ComponentType } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi, type Mock } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import {
  ChatInput as UntypedChatInput,
  ChatSidebar as UntypedChatSidebar,
  MessageBubble as UntypedMessageBubble,
  LearningManager as UntypedLearningManager,
  useLearningManagement,
} from './features/chat/ChatComponents.tsx';

type UntypedComponent = ComponentType<Record<string, unknown>>;
type WorkerMessage = { type?: string; requestId?: unknown; payload?: Record<string, unknown>; message?: unknown; [key: string]: unknown };
type WorkerEvent = { data?: WorkerMessage; message?: unknown; [key: string]: unknown };
type MockEnv = { backends: { onnx: { versions: { web: string }; wasm: { wasmPaths: { mjs: string; wasm: string }; numThreads?: number; simd?: boolean; proxy?: boolean; [key: string]: unknown }; webgpu: Record<string, unknown> } } } & Record<string, unknown>;
type FakeEnv = { env: { backends: { onnx: { versions: { web: string }; wasm: { wasmPaths: string | { mjs: string; wasm: string }; numThreads?: number; simd?: boolean; proxy?: boolean; [key: string]: unknown } } } } };
type WorkerEventListener = (event: WorkerEvent) => void;
type StubLLMClient = Awaited<ReturnType<typeof createLLMClient>>;
type StubSearchClient = Awaited<ReturnType<typeof createKnowledgeSearchClient>>;

const ChatInput = UntypedChatInput as unknown as UntypedComponent;
const ChatSidebar = UntypedChatSidebar as unknown as UntypedComponent;
const MessageBubble = UntypedMessageBubble as unknown as UntypedComponent;
const LearningManager = UntypedLearningManager as unknown as UntypedComponent;
import App from './app/App.tsx';
import {
  DEFAULT_LLM_MODEL,
  LLM_ERROR_PREFIX,
  LLM_MEMORY_EXHAUSTED_CODE,
  LLM_MEMORY_EXHAUSTED_NOTE,
  LLM_MODEL_CATALOG,
  LLM_SYSTEM_PROMPT,
  normalizeConversationHistory,
} from './engines/engines.ts';
import { createKnowledgeSearchClient, createLLMClient } from './infrastructure/workers/workerClients.ts';
import {
  createLearnedKnowledgeReviewProposal,
  deleteKnowledgeDatabase,
  saveLearnedKnowledgeRecord,
} from './infrastructure/knowledgeStore.ts';
import {
  CHAT_STORAGE_KEY,
  UNKNOWN_QUESTIONS_KEY,
  loadLearningSettings,
  saveLearningSettings,
} from './utils/coreUtils.ts';
import { createBackupManagement } from './infrastructure/knowledgeStore.ts';
import demiKnowledgeData from './data/demi-knowledge.json';
import { buildLLMContext, createChatController, useModelRuntime, type ChatMessage } from './features/chat/chatRuntime.ts';
import { configureOnnxWasmPaths, getOnnxSessionOptions, resolveOptimalWasmThreads, shouldUseOfflineEmbeddingOnly, installWasmTextNormalizer, normalizeSearchText, normalizeText, rankLexicalCandidates } from './utils/coreUtils.ts';
import { assertDemiWasmModule } from './bindings/demiWasm.ts';

function mockElementScrollTo() {
  Object.defineProperty(HTMLElement.prototype, 'scrollTo', {
    configurable: true,
    value: vi.fn(),
  });
}

function learningManagerProps(overrides = {}) {
  return {
    learned: [],
    unknown: [],
    history: [],
    onEdit: vi.fn(),
    onDelete: vi.fn(),
    onClearAll: vi.fn(),
    onExport: vi.fn(),
    onResolveExport: vi.fn(),
    onCancelExport: vi.fn(),
    onRestore: vi.fn(),
    ...overrides,
  };
}

function renderLearningManager(overrides = {}) {
  const result = render(<LearningManager {...learningManagerProps(overrides)} />);
  return {
    ...result,
    rerenderWith: (nextOverrides = {}) =>
      result.rerender(<LearningManager {...learningManagerProps(nextOverrides)} />),
  };
}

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

    const input = screen.getByLabelText('Nhập câu hỏi cho trợ lý AI Demi') as HTMLInputElement;
    expect(input.value).toBe('/learn Câu hỏi về ngôn ngữ? |');
    expect(onSendMessage).not.toHaveBeenCalled();

    fireEvent.change(input, {
      target: { value: '/learn Câu hỏi về ngôn ngữ? | Câu trả lời đã nhập' },
    });
    fireEvent.submit(input.closest('form')!);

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
    mockElementScrollTo();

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
    mockElementScrollTo();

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
    mockElementScrollTo();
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

    renderLearningManager({ onLoadPage });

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
    renderLearningManager({ onLoadPage });

    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain('IndexedDB tạm thời không khả dụng.');
  });

  it('removes the embedding model only after confirmation', () => {
    const onRemoveEmbeddingModel = vi.fn();
    vi.spyOn(window, 'confirm')
      .mockReturnValueOnce(false)
      .mockReturnValueOnce(true);
    renderLearningManager({
      learned,
      onInstallEmbeddingModel: vi.fn(),
      onRemoveEmbeddingModel,
      embeddingState: { status: 'ready', progress: null, error: '' },
    });

    const removeButton = screen.getByRole('button', { name: 'Gỡ mô hình' });
    fireEvent.click(removeButton);
    expect(onRemoveEmbeddingModel).not.toHaveBeenCalled();

    fireEvent.click(removeButton);
    expect(onRemoveEmbeddingModel).toHaveBeenCalledOnce();
  });

  it('searches and edits a learned question and answer', () => {
    const onEdit = vi.fn();
    renderLearningManager({ learned, originalCount: 20, onEdit });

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
    renderLearningManager({
      unknown: [{ question: 'Câu hỏi chưa biết?', createdAt: '2026-12-01T00:00:00.000Z' }],
      history: [{ action: 'delete', question: 'Đã xóa một mục', at: '2026-12-01T00:00:00.000Z', before: snapshot }],
      originalCount: 20,
      onRestore,
    });

    fireEvent.click(screen.getByRole('button', { name: /Chưa biết/ }));
    expect(screen.getByText('Câu hỏi chưa biết?')).toBeTruthy();

    fireEvent.click(within(screen.getByRole('navigation', { name: 'Các mục quản lý học tập' }))
      .getByRole('button', { name: /^Lịch sử\s+\d+$/ }));
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    fireEvent.click(screen.getByText('Khôi phục trước thay đổi'));
    expect(onRestore).toHaveBeenCalledWith(snapshot);
  });

  it('lets the user choose from 4 resolution actions and optional old-record deletion during export conflict review', () => {
    const onResolveExport = vi.fn();
    renderLearningManager({
      learned,
      originalCount: 20,
      exportReview: {
        conflicts: [{
          learnedIndex: 0,
          entry: learned[0],
          existing: { id: 'alphabet', question: 'Bảng chữ cái tiếng Anh?', answer: 'Câu trả lời trong dữ liệu gốc' },
          reason: 'Câu hỏi có ngữ nghĩa gần giống nhưng câu trả lời khác',
        }],
        stats: { original: 20, learned: 1, added: 0, duplicates: 0, conflicts: 1, total: 20 },
        validationError: 'Vui lòng chọn cách xử lý cho tất cả các mục xung đột trước khi tiếp tục.',
      },
      onResolveExport,
    });

    expect(screen.getByRole('alert').textContent).toContain('Vui lòng chọn cách xử lý');
    const choice = document.querySelector('[data-conflict-index="0"]') as HTMLSelectElement;
    const deleteOldBox = document.querySelector('[data-conflict-delete-old="0"]') as HTMLInputElement;
    expect(deleteOldBox.disabled).toBe(true);

    fireEvent.change(choice, { target: { value: 'skip' } });
    expect(deleteOldBox.disabled).toBe(true);

    fireEvent.change(choice, { target: { value: 'keep_separate' } });
    expect(deleteOldBox.disabled).toBe(false);
    fireEvent.click(deleteOldBox);
    fireEvent.click(screen.getByText('Áp dụng và tải JSON'));
    expect(onResolveExport).toHaveBeenCalledWith([{ action: 'keep_separate', deleteOld: true }]);

    fireEvent.click(deleteOldBox);
    fireEvent.change(choice, { target: { value: 'replace' } });
    fireEvent.click(screen.getByText('Áp dụng và tải JSON'));
    expect(onResolveExport).toHaveBeenLastCalledWith(['replace']);
  });

  it('updates the export notice dynamically per selection and avoids repeating keywords in conflict titles', () => {
    const conflicts = [
      {
        learnedIndex: 0,
        entry: {
          id: 'learn-1',
          question: 'Quy trình kiểm tra?',
          keywords: ['quy', 'trình', 'kiểm', 'tra'],
          answer: 'Câu trả lời mới 1',
        },
        existing: {
          id: 'orig-1',
          question: 'Quy trình kiểm tra?',
          keywords: ['Quy trình kiểm tra?', 'quy', 'trình', 'kiểm', 'tra'],
          answer: 'Câu trả lời cũ 1',
        },
        reason: 'Câu hỏi gần nghĩa nhưng câu trả lời khác; cần chọn bản ghi giữ lại.',
      },
      {
        learnedIndex: 1,
        entry: {
          id: 'learn-2',
          question: 'Mức phạt đèn đỏ? mức phạt đèn đỏ',
          keywords: ['Mức phạt đèn đỏ?', 'mức', 'phạt', 'đèn', 'đỏ'],
          answer: 'Câu trả lời mới 2',
        },
        existing: {
          id: 'orig-2',
          question: 'Mức phạt đèn đỏ?',
          keywords: ['Mức phạt đèn đỏ?'],
          answer: 'Câu trả lời cũ 2',
        },
        reason: 'Câu hỏi gần nghĩa nhưng câu trả lời khác; cần chọn bản ghi giữ lại.',
      },
    ];

    renderLearningManager({
      learned,
      originalCount: 20,
      exportReview: {
        conflicts,
        stats: { original: 20, learned: 2, added: 0, duplicates: 0, conflicts: 2, total: 20 },
      },
    });

    // Neither conflict repeats "Câu hỏi đang lưu" or lowercase keyword concatenation
    expect(screen.queryByText(/Câu hỏi đang lưu:/)).toBeNull();
    expect(screen.getByText('Mức phạt đèn đỏ?')).toBeTruthy();

    // Initially no selection -> no notice banner
    expect(screen.queryByRole('note')).toBeNull();

    const choice0 = document.querySelector('[data-conflict-index="0"]') as HTMLSelectElement;
    const delete0 = document.querySelector('[data-conflict-delete-old="0"]') as HTMLInputElement;
    const choice1 = document.querySelector('[data-conflict-index="1"]') as HTMLSelectElement;

    // Replace + deleteOld shows the exact required red warning text
    fireEvent.change(choice0, { target: { value: 'replace' } });
    fireEvent.click(delete0);
    expect(screen.getByRole('note').textContent).toBe(
      'Lưu ý: Khi xuất tệp, dữ liệu sẽ được ghi đè trực tiếp bằng câu trả lời mới và loại bỏ hoàn toàn bản ghi cũ khỏi cả tệp JSON xuất ra lẫn kho lưu trữ cục bộ.'
    );

    // Unchecking deleteOld switches to non-destructive replace notice (no misleading "xóa cũ")
    fireEvent.click(delete0);
    expect(screen.getByRole('note').textContent).not.toContain('xóa');

    // Keep separate without deleteOld shows accurate non-delete message
    fireEvent.change(choice0, { target: { value: 'keep_separate' } });
    expect(screen.getByRole('note').textContent).toContain('thêm thành bản ghi mới');
    expect(screen.getByRole('note').textContent).not.toContain('xóa');

    // Skip shows accurate skip message
    fireEvent.change(choice0, { target: { value: 'skip' } });
    expect(screen.getByRole('note').textContent).toContain('bỏ qua');
    expect(screen.getByRole('note').textContent).not.toContain('xóa');

    // Mixed selections across multiple conflicts summarize by group
    fireEvent.change(choice0, { target: { value: 'replace' } });
    fireEvent.click(delete0);
    fireEvent.change(choice1, { target: { value: 'keep_existing' } });
    const summaryNote = screen.getByRole('note').textContent;
    expect(summaryNote).toContain('Lưu ý tổng hợp theo các lựa chọn hiện tại:');
    expect(summaryNote).toContain('1 mục Thay thế + xóa bản ghi cũ');
    expect(summaryNote).toContain('1 mục Giữ bản ghi cũ');
  });

  it('paginates large conflict lists, applies bulk decisions across pages, and renders progress and in-app confirmation', () => {
    const manyConflicts = Array.from({ length: 25 }, (_, index) => ({
      learnedIndex: index,
      entry: { id: `learn-${index}`, question: `Câu hỏi xung đột ${index + 1}?`, answer: `Mới ${index + 1}` },
      existing: { id: `orig-${index}`, question: `Câu hỏi gốc ${index + 1}?`, answer: `Cũ ${index + 1}` },
      reason: 'Câu hỏi gần nghĩa nhưng câu trả lời khác.',
    }));
    const onResolveExport = vi.fn();
    const onCancelExportJob = vi.fn();
    const onConfirmPendingExport = vi.fn();

    const { rerenderWith } = renderLearningManager({
      learned,
      originalCount: 25,
      exportReview: {
        conflicts: manyConflicts,
        stats: { original: 25, learned: 25, added: 0, duplicates: 0, conflicts: 25, total: 25 },
      },
      exportProgress: { active: true, stage: 'scan', processed: 200, total: 400, label: 'Đang kiểm tra trùng lặp (200/400 câu)...' },
      onResolveExport,
      onCancelExportJob,
    });

    // Progress banner renders and supports cancel
    expect(screen.getByRole('status').textContent).toContain('200/400');
    fireEvent.click(screen.getByRole('button', { name: 'Hủy' }));
    expect(onCancelExportJob).toHaveBeenCalledTimes(1);

    // Page 1 shows first 20 items (#1..#20), page 2 shows #21..#25
    expect(document.querySelectorAll('[data-conflict-index]').length).toBe(20);
    expect(screen.getByText(/Trang 1\/2/)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Trang sau' }));
    expect(document.querySelectorAll('[data-conflict-index]').length).toBe(5);
    expect(document.querySelector('[data-conflict-index="24"]')).toBeTruthy();

    // Bulk apply sets all 25 conflicts even across paginated pages
    rerenderWith({
      learned,
      originalCount: 25,
      exportReview: {
        conflicts: manyConflicts,
        stats: { original: 25, learned: 25, added: 0, duplicates: 0, conflicts: 25, total: 25 },
      },
      exportProgress: null,
      onResolveExport,
    });
    fireEvent.change(screen.getByLabelText('Chọn cách xử lý hàng loạt'), { target: { value: 'keep_existing' } });
    fireEvent.click(screen.getByRole('button', { name: 'Áp dụng cho tất cả' }));
    fireEvent.click(screen.getByText('Áp dụng và tải JSON'));
    expect(onResolveExport).toHaveBeenCalledWith(Array(25).fill('keep_existing'));

    // In-app export confirmation card works without window.confirm
    rerenderWith({
      learned,
      originalCount: 25,
      exportReview: null,
      pendingExportConfirm: {
        verifiedData: { suggestedQuestions: [], qaData: [] },
        stats: { original: 25, learned: 10, added: 10, duplicates: 0, conflicts: 0, total: 35 },
        deletedCount: 0,
      },
      onResolveExport,
      onConfirmPendingExport,
      onCancelPendingExport: vi.fn(),
    });
    expect(screen.getByRole('region', { name: 'Xác nhận tải JSON Export' })).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Tải demi-knowledge.json' }));
    expect(onConfirmPendingExport).toHaveBeenCalledTimes(1);
  });
  it('confirms individual deletion and clear-all actions', () => {
    const onDelete = vi.fn();
    const onClearAll = vi.fn();
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    renderLearningManager({ learned, originalCount: 20, onDelete, onClearAll });

    fireEvent.click(screen.getByTitle('Xóa'));
    expect(onDelete).toHaveBeenCalledWith('learn-1');
    fireEvent.click(screen.getByText('Xóa toàn bộ'));
    expect(onClearAll).toHaveBeenCalledOnce();
  });

  it('keeps the editor open when the parent rejects a duplicate or invalid edit', () => {
    renderLearningManager({ learned, originalCount: 20, onEdit: vi.fn(() => false) });
    fireEvent.click(screen.getByTitle('Sửa'));
    fireEvent.change(screen.getByLabelText('Câu trả lời'), {
      target: { value: 'Câu trả lời đã chỉnh sửa' },
    });
    fireEvent.click(screen.getByText('Lưu thay đổi'));
    expect(screen.getByLabelText('Câu hỏi')).toBeTruthy();
    expect((screen.getByLabelText('Câu trả lời') as HTMLInputElement).value).toBe('Câu trả lời đã chỉnh sửa');
  });

  it('displays the persisted lifetime learning count', () => {
    renderLearningManager({ learned, learningCount: 42, originalCount: 20 });
    expect(screen.getByText('Tổng lượt học')).toBeTruthy();
    expect(screen.getByText('42')).toBeTruthy();
  });


  it('shows both sides of duplicate proposals and requires an explicit decision', () => {
    const onResolveReview = vi.fn();
    renderLearningManager({
      learned,
      reviewProposals: [{
        proposalId: 'review-1',
        recordId: 'learn-1',
        createdAt: '2026-12-01T00:00:00.000Z',
        originalRecord: { question: 'Câu hỏi gốc?', answer: 'Câu trả lời cũ.' },
        proposedRecord: { question: 'Câu hỏi gốc?', answer: 'Câu trả lời đề xuất.' },
        similarity: 0.9,
      }],
      onResolveReview,
    });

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
    renderLearningManager({ learned, onLoadVersions, onRestoreVersion });

    fireEvent.click(screen.getByRole('button', { name: 'Lịch sử phiên bản' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Khôi phục phiên bản này' }));
    expect(onRestoreVersion).toHaveBeenCalledWith(oldVersion);
  });

  it('deletes one history item only after confirmation', () => {
    const onDeleteHistoryEntry = vi.fn();
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    renderLearningManager({
      learned,
      history: [
        { action: 'learn', question: 'Lịch sử cần xóa', at: '2026-12-01T00:00:00.000Z' },
        { action: 'edit', question: 'Lịch sử cần giữ', at: '2026-12-01T00:01:00.000Z' },
      ],
      onDeleteHistoryEntry,
      onClearHistory: vi.fn(),
    });

    fireEvent.click(within(screen.getByRole('navigation', { name: 'Các mục quản lý học tập' }))
      .getByRole('button', { name: /^Lịch sử\s+\d+$/ }));
    fireEvent.click(screen.getByRole('button', { name: 'Xóa lịch sử: Lịch sử cần xóa' }));
    expect(onDeleteHistoryEntry).toHaveBeenCalledWith(0);
  });

  it('clears all history only after confirmation', () => {
    const onClearHistory = vi.fn();
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    renderLearningManager({
      learned,
      history: [{ action: 'learn', question: 'Một mục lịch sử' }],
      onDeleteHistoryEntry: vi.fn(),
      onClearHistory,
    });

    fireEvent.click(within(screen.getByRole('navigation', { name: 'Các mục quản lý học tập' }))
      .getByRole('button', { name: /^Lịch sử\s+\d+$/ }));
    fireEvent.click(screen.getByRole('button', { name: 'Xóa toàn bộ lịch sử' }));
    expect(onClearHistory).toHaveBeenCalledOnce();
  });

  it('displays Gemma 3 270M model info and confirms deleting gemma-3-270m-it-ONNX', () => {
    const onRemoveLLM = vi.fn();
    const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValue(true);
    renderLearningManager({
      learned,
      llmState: { status: 'loaded', device: 'webgpu', dtype: 'q4', cached: true },
      onRemoveLLM,
    });

    expect(DEFAULT_LLM_MODEL.shortLabel).toBe('Gemma 3 270M');
    expect(screen.getByText(new RegExp(LLM_MODEL_CATALOG[0].label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')))).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Xóa mô hình gemma-3-270m-it-ONNX' }));
    expect(confirmSpy).toHaveBeenCalledWith(expect.stringContaining('gemma-3-270m-it-ONNX'));
    expect(onRemoveLLM).toHaveBeenCalledOnce();
  });

});
});

const transformerMocks = vi.hoisted(() => ({
  getAvailableDtypes: vi.fn(),
  isPipelineCached: vi.fn(),
  clearPipelineCache: vi.fn(),
  pipeline: vi.fn(),
  interrupts: [] as unknown[],
  streamers: [] as Array<{ callback_function: (text: string) => void; tokenizer: unknown }>,
  env: {} as MockEnv,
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
    clear_pipeline_cache: transformerMocks.clearPipelineCache,
  },
  StoppingCriteriaList: class {
    items: unknown[] = [];
    push(item: unknown) {
      this.items.push(item);
    }
  },
  TextStreamer: class {
    tokenizer: unknown;
    callback_function: (text: string) => void;
    constructor(tokenizer: unknown, options: Record<string, unknown>) {
      this.tokenizer = tokenizer;
      this.callback_function = options.callback_function as (text: string) => void;
      transformerMocks.streamers.push(this);
    }
  },
  env: transformerMocks.env,
  pipeline: transformerMocks.pipeline,
}));

const TERMINAL_TYPES = new Set(['complete', 'cancelled', 'error']);
function createWorkerHarness() {
  const listeners = new Map<string, WorkerEventListener>();
  const messages: WorkerMessage[] = [];
  return {
    messages,
    crossOriginIsolated: false,
    addEventListener(type: string, callback: WorkerEventListener) {
      listeners.set(type, callback);
    },
    postMessage(message: WorkerMessage) {
      messages.push(message);
    },
    dispatch(data: unknown) {
      return listeners.get('message')?.({ data: data as WorkerMessage });
    },
  };
}

describe('LLM worker generation protocol', () => {
  let scope: ReturnType<typeof createWorkerHarness>;
  let resolveGeneration!: (value?: unknown) => void;
  let rejectGeneration!: (value?: unknown) => void;
  let model!: Mock;

  beforeEach(async () => {
    vi.resetModules();
    vi.clearAllMocks();
    transformerMocks.interrupts.length = 0;
    transformerMocks.streamers.length = 0;
    transformerMocks.env.backends = {
      onnx: {
        versions: { web: '1.31.0-dev.20260914-8d85527a0' },
        wasm: {
          wasmPaths: {
            mjs: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/ort-wasm-simd-threaded.asyncify.mjs',
            wasm: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/ort-wasm-simd-threaded.asyncify.wasm',
          },
        },
        webgpu: {},
      },
    };
    transformerMocks.getAvailableDtypes.mockResolvedValue(['q4']);
    transformerMocks.isPipelineCached.mockResolvedValue(true);
    transformerMocks.clearPipelineCache.mockResolvedValue({ filesDeleted: 1 });
    vi.stubGlobal('navigator', {
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue({
          features: new Set(['shader-f16']),
        }),
      },
    });

    model = vi.fn(() => new Promise((resolve, reject) => {
      resolveGeneration = resolve as (value?: unknown) => void;
      rejectGeneration = reject as (value?: unknown) => void;
    }));
    transformerMocks.pipeline.mockResolvedValue(model);
    scope = createWorkerHarness();
    vi.stubGlobal('self', scope);
    await import('./infrastructure/workers/llm.worker.ts');
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  async function loadModel() {
    await scope.dispatch({ requestId: 1, type: 'load', model: DEFAULT_LLM_MODEL });
  }

  function terminals(requestId: unknown) {
    return scope.messages.filter((message) =>
      message.requestId === requestId && TERMINAL_TYPES.has(message.type ?? '')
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
    resolveGeneration?.();
    await running;

    expect(scope.messages).toContainEqual({ requestId: 2, type: 'token', token: 'hello' });
    expect(terminals(2)).toEqual([
      {
        requestId: 2,
        type: 'complete',
        text: 'hello',
        stopped: false,
        device: 'webgpu',
        dtype: 'q4',
      },
    ]);
  });

  it('cancels the generation during startup and ignores late tokens', async () => {
    await loadModel();
    const running = scope.dispatch({ requestId: 2, type: 'generate', prompt: 'hello' });

    await scope.dispatch({ requestId: 2, type: 'cancel' });
    transformerMocks.streamers[0].callback_function('late');
    const abortError = new Error('Generation was aborted');
    abortError.name = 'AbortError';
    rejectGeneration?.(abortError);
    await running;

    expect(transformerMocks.interrupts).toHaveLength(1);
    expect(transformerMocks.pipeline).toHaveBeenCalledTimes(1);
    expect(scope.messages.filter((message) => message.type === 'token')).toHaveLength(0);
    expect(terminals(2)).toEqual([
      {
        requestId: 2,
        type: 'cancelled',
        text: '',
        stopped: true,
        device: 'webgpu',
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
    resolveGeneration?.();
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

    resolveGeneration?.();
    await first;
    expect(terminals(2)).toHaveLength(1);
  });

  it('ends a generation with one error when inference rejects', async () => {
    await scope.dispatch({ requestId: 1, type: 'load', model: DEFAULT_LLM_MODEL, forceWasm: true });
    const running = scope.dispatch({ requestId: 2, type: 'generate', prompt: 'hello' });
    rejectGeneration?.(new Error('inference failed'));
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

  it('prefers q4 and never selects fp32 for WebGPU', async () => {
    transformerMocks.getAvailableDtypes.mockResolvedValue(['fp32', 'q4']);

    await loadModel();

    expect(transformerMocks.pipeline).toHaveBeenCalledWith(
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({ device: 'webgpu', dtype: 'q4' })
    );
  });

  it('uses q4f16 when q4 is unavailable and never falls back to fp32', async () => {
    transformerMocks.getAvailableDtypes.mockResolvedValue(['fp32', 'q4f16']);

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
      expect.objectContaining({
        device: 'wasm',
        dtype: 'q4',
        session_options: { enableCpuMemArena: false, enableMemPattern: false },
      })
    );
    expect(scope.messages).toContainEqual(expect.objectContaining({
      requestId: 1,
      type: 'loaded',
      device: 'wasm',
      dtype: 'q4',
    }));
  });

  it('falls back to WASM when WebGPU model loading fails', async () => {
    transformerMocks.getAvailableDtypes.mockResolvedValue(['q4f16', 'q4', 'int8']);
    transformerMocks.pipeline
      .mockRejectedValueOnce(new Error('WebGPU allocation failed'))
      .mockResolvedValueOnce(model);

    await loadModel();

    expect(transformerMocks.pipeline).toHaveBeenCalledTimes(2);
    expect(transformerMocks.pipeline).toHaveBeenNthCalledWith(
      1,
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({ device: 'webgpu', dtype: 'q4' })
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

  it('removes gemma-3-270m-it-ONNX cache', async () => {
    await scope.dispatch({
      requestId: 10,
      type: 'remove-cache',
      model: DEFAULT_LLM_MODEL,
    });

    const clearedModels = transformerMocks.clearPipelineCache.mock.calls.map(([, id]) => id);
    expect(new Set(clearedModels)).toEqual(new Set([DEFAULT_LLM_MODEL.id]));
    expect(scope.messages).toContainEqual(expect.objectContaining({
      requestId: 10,
      type: 'cache-removed',
      result: expect.objectContaining({
        modelsProcessed: 1,
      }),
    }));
  });

  it('switches wasmPaths away from .asyncify before creating a WASM pipeline', async () => {
    let observedWasmPaths: Record<string, string> | null = null;
    transformerMocks.pipeline.mockImplementation(async () => {
      observedWasmPaths = { ...transformerMocks.env.backends.onnx.wasm.wasmPaths };
      return model;
    });
    vi.stubGlobal('navigator', {
      gpu: { requestAdapter: vi.fn().mockResolvedValue(null) },
    });

    await loadModel();

    expect(observedWasmPaths).toEqual({
      mjs: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/ort-wasm-simd-threaded.mjs',
      wasm: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/ort-wasm-simd-threaded.wasm',
    });
  });

  it('requests a WASM worker restart when WebGPU fails and restart is supported', async () => {
    transformerMocks.getAvailableDtypes.mockResolvedValue(['q4f16', 'q4']);
    transformerMocks.pipeline.mockRejectedValueOnce(
      new Error("Can't create a session. ERROR_CODE: 9, ERROR_MESSAGE: Could not find an implementation for GatherBlockQuantized(1)")
    );

    await scope.dispatch({
      requestId: 11,
      type: 'load',
      model: DEFAULT_LLM_MODEL,
      supportsWasmWorkerRestart: true,
    });

    expect(transformerMocks.pipeline).toHaveBeenCalledTimes(1);
    expect(terminals(11)).toEqual([
      expect.objectContaining({
        requestId: 11,
        type: 'error',
        code: 'WASM_WORKER_RESTART_REQUIRED',
      }),
    ]);
  });

  it('merges system instructions into first user turn and excludes errors/commands so roles strictly alternate user/assistant', async () => {
    await loadModel();
    const running = scope.dispatch({
      requestId: 12,
      type: 'generate',
      prompt: 'Câu hỏi hiện tại',
      history: [
        { role: 'assistant', content: 'Lời chào đầu' },
        { role: 'user', content: '/help' },
        { role: 'assistant', content: 'Lệnh hỗ trợ...' },
        { role: 'user', content: 'Câu hỏi bị ngắt' },
        { role: 'user', content: 'Câu hỏi 1' },
        { role: 'assistant', content: 'Trả lời 1' },
        { role: 'assistant', content: 'Trả lời bổ sung' },
        { role: 'user', content: 'Câu hỏi lỗi' },
        { role: 'assistant', content: `${LLM_ERROR_PREFIX} Lỗi mạng.` },
        { role: 'user', content: 'Câu hỏi hiện tại' },
      ],
    });
    resolveGeneration?.();
    await running;

    const [messages] = model.mock.calls[0];
    expect(messages.map((item: { role?: unknown }) => item.role)).toEqual([
      'user',
      'assistant',
      'user',
    ]);
    expect(messages[0].content).toContain(LLM_SYSTEM_PROMPT);
    expect(messages[0].content).toContain('Câu hỏi 1');
    expect(messages[0].content).not.toContain('Lời chào đầu');
    expect(messages[0].content).not.toContain('Lệnh hỗ trợ...');
    expect(messages.slice(1)).toEqual([
      { role: 'assistant', content: 'Trả lời bổ sung' },
      { role: 'user', content: 'Câu hỏi hiện tại' },
    ]);
  });

  it('fails fast on chat template errors without triggering WebGPU-to-WASM fallback', async () => {
    transformerMocks.getAvailableDtypes.mockResolvedValue(['q4f16', 'q4']);
    await loadModel();
    const running = scope.dispatch({
      requestId: 13,
      type: 'generate',
      prompt: 'Thử nghiệm WebGPU',
      supportsWasmWorkerRestart: true,
    });
    rejectGeneration?.(new Error('Conversation roles must alternate user/assistant/user/assistant/...'));
    await running;

    expect(transformerMocks.pipeline).toHaveBeenCalledTimes(1);
    expect(terminals(13)).toEqual([
      {
        requestId: 13,
        type: 'error',
        code: 'CHAT_TEMPLATE_ERROR',
        error: 'Conversation roles must alternate user/assistant/user/assistant/...',
      },
    ]);
  });

  it('configures multi-threaded WASM and adaptive sampling when crossOriginIsolated is enabled vs greedy compact mode when isolated is false', async () => {
    vi.stubGlobal('navigator', {
      hardwareConcurrency: 8,
      gpu: { requestAdapter: vi.fn().mockResolvedValue(null) },
    });

    // Single-threaded fallback (!crossOriginIsolated)
    scope.crossOriginIsolated = false;
    await loadModel();
    expect(transformerMocks.env.backends.onnx.wasm.numThreads).toBe(1);
    expect(transformerMocks.env.backends.onnx.wasm.simd).toBe(true);
    expect(transformerMocks.env.backends.onnx.wasm.proxy).toBe(false);

    const singleRun = scope.dispatch({
      requestId: 14,
      type: 'generate',
      prompt: 'Xin chào',
      maxNewTokens: 256,
    });
    resolveGeneration?.();
    await singleRun;
    expect(model).toHaveBeenLastCalledWith(
      expect.arrayContaining([]),
      expect.objectContaining({
        do_sample: false,
        max_length: 1024,
        max_new_tokens: 256,
      })
    );

    // Multi-threaded mode (crossOriginIsolated + SharedArrayBuffer)
    vi.resetModules();
    vi.stubGlobal('SharedArrayBuffer', globalThis.SharedArrayBuffer || ArrayBuffer);
    const mtScope = createWorkerHarness();
    mtScope.crossOriginIsolated = true;
    vi.stubGlobal('self', mtScope);
    await import('./infrastructure/workers/llm.worker.ts');
    await mtScope.dispatch({ requestId: 15, type: 'load', model: DEFAULT_LLM_MODEL });
    expect(transformerMocks.env.backends.onnx.wasm.numThreads).toBe(2);

    const mtRun = mtScope.dispatch({
      requestId: 16,
      type: 'generate',
      prompt: 'Xin chào đa luồng',
    });
    resolveGeneration?.();
    await mtRun;
    expect(model).toHaveBeenLastCalledWith(
      expect.arrayContaining([]),
      expect.objectContaining({
        do_sample: true,
        top_k: 20,
        max_length: 1024,
        max_new_tokens: 256,
      })
    );
  });

  it('retries WASM bad_alloc once with one thread and memory arenas disabled', async () => {
    vi.stubGlobal('navigator', {
      hardwareConcurrency: 8,
      gpu: { requestAdapter: vi.fn().mockResolvedValue(null) },
    });
    vi.stubGlobal('SharedArrayBuffer', globalThis.SharedArrayBuffer || ArrayBuffer);
    scope.crossOriginIsolated = true;

    const failedDispose = vi.fn().mockResolvedValue(undefined);
    const failedGenerator = Object.assign(
      vi.fn()
        .mockRejectedValue(new Error('OrtRun ERROR_CODE: 6 std::bad_alloc')),
      { tokenizer: {}, dispose: failedDispose },
    );
    const retryDispose = vi.fn().mockResolvedValue(undefined);
    const retryGenerator = Object.assign(
      vi.fn().mockResolvedValue(undefined),
      { tokenizer: {}, dispose: retryDispose },
    );
    transformerMocks.pipeline
      .mockResolvedValueOnce(failedGenerator)
      .mockResolvedValueOnce(retryGenerator);

    await loadModel();
    expect(transformerMocks.env.backends.onnx.wasm.numThreads).toBe(2);
    const running = scope.dispatch({
      requestId: 25,
      type: 'generate',
      prompt: 'Câu hỏi có ngữ cảnh lớn',
    });
    await running;

    expect(failedDispose).toHaveBeenCalledOnce();
    expect(transformerMocks.pipeline).toHaveBeenCalledTimes(2);
    expect(transformerMocks.env.backends.onnx.wasm.numThreads).toBe(1);
    expect(transformerMocks.pipeline).toHaveBeenLastCalledWith(
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({
        device: 'wasm',
        dtype: 'q4',
        session_options: { enableCpuMemArena: false, enableMemPattern: false },
      }),
    );
    expect(terminals(25)).toContainEqual(expect.objectContaining({
      requestId: 25,
      type: 'complete',
      device: 'wasm',
    }));
  });

  it('resets a WASM session and reports memory exhaustion if the one-thread retry also fails', async () => {
    vi.stubGlobal('navigator', {
      hardwareConcurrency: 8,
      gpu: { requestAdapter: vi.fn().mockResolvedValue(null) },
    });
    vi.stubGlobal('SharedArrayBuffer', globalThis.SharedArrayBuffer || ArrayBuffer);
    scope.crossOriginIsolated = true;

    const dispose = vi.fn().mockResolvedValue(undefined);
    const failedGenerator = Object.assign(
      vi.fn().mockRejectedValue(new Error('OrtRun ERROR_CODE: 6 std::bad_alloc')),
      { tokenizer: {}, dispose },
    );
    transformerMocks.pipeline
      .mockResolvedValueOnce(failedGenerator)
      .mockResolvedValueOnce(failedGenerator);

    await loadModel();
    const running = scope.dispatch({
      requestId: 26,
      type: 'generate',
      prompt: 'Câu hỏi quá nặng',
    });
    await running;

    expect(transformerMocks.pipeline).toHaveBeenCalledTimes(2);
    expect(transformerMocks.env.backends.onnx.wasm.numThreads).toBe(1);
    expect(dispose).toHaveBeenCalledTimes(2);
    expect(terminals(26)).toContainEqual(expect.objectContaining({
      requestId: 26,
      type: 'error',
      code: LLM_MEMORY_EXHAUSTED_CODE,
    }));
  });

  it.each([
    {
      scenario: 'unaligned access',
      error: 'RuntimeError: operation does not support unaligned accesses',
      availableDtypes: ['q4f16', 'int8'],
      webGpuDtype: 'q4f16',
      wasmDtype: 'int8',
    },
    {
      scenario: 'IO Binding output-count mismatch',
      error: 'failed to call OrtRun(). ERROR_CODE: 2, ERROR_MESSAGE: Output count is inconsistent with IO Binding output data',
      availableDtypes: ['q4', 'int8'],
      webGpuDtype: 'q4',
      wasmDtype: 'q4',
    },
  ])('falls back from WebGPU to multi-threaded WASM after $scenario', async ({
    error,
    availableDtypes,
    webGpuDtype,
    wasmDtype,
  }) => {
    vi.stubGlobal('navigator', {
      hardwareConcurrency: 8,
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue({ features: new Set(['shader-f16']) }),
      },
    });
    vi.stubGlobal('SharedArrayBuffer', globalThis.SharedArrayBuffer || ArrayBuffer);
    scope.crossOriginIsolated = true;
    transformerMocks.getAvailableDtypes.mockResolvedValue(availableDtypes);

    const webGpuDispose = vi.fn().mockResolvedValue(undefined);
    const webGpuGenerator = Object.assign(
      vi.fn().mockRejectedValue(new Error(error)),
      { tokenizer: {}, dispose: webGpuDispose },
    );
    const wasmGenerator = Object.assign(
      vi.fn().mockResolvedValue(undefined),
      { tokenizer: {}, dispose: vi.fn().mockResolvedValue(undefined) },
    );
    transformerMocks.pipeline
      .mockResolvedValueOnce(webGpuGenerator)
      .mockResolvedValueOnce(wasmGenerator);

    await loadModel();
    await scope.dispatch({
      requestId: 27,
      type: 'generate',
      prompt: 'Kiểm tra WebGPU fallback',
    });

    expect(webGpuDispose).toHaveBeenCalledOnce();
    expect(transformerMocks.pipeline).toHaveBeenCalledTimes(2);
    expect(transformerMocks.pipeline).toHaveBeenNthCalledWith(
      1,
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({ device: 'webgpu', dtype: webGpuDtype }),
    );
    expect(transformerMocks.pipeline).toHaveBeenNthCalledWith(
      2,
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({ device: 'wasm', dtype: wasmDtype }),
    );
    expect(transformerMocks.env.backends.onnx.wasm.numThreads).toBe(2);
    expect(scope.messages).toContainEqual(expect.objectContaining({
      requestId: 27,
      type: 'runtime-changed',
      device: 'wasm',
      dtype: wasmDtype,
      reason: 'webgpu-inference-failed',
    }));
    expect(terminals(27)).toContainEqual(expect.objectContaining({
      requestId: 27,
      type: 'complete',
      device: 'wasm',
      dtype: wasmDtype,
    }));
  });

  it('disposes and resets a failed WASM inference after WebGPU fallback', async () => {
    vi.stubGlobal('navigator', {
      hardwareConcurrency: 8,
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue({ features: new Set(['shader-f16']) }),
      },
    });
    vi.stubGlobal('SharedArrayBuffer', globalThis.SharedArrayBuffer || ArrayBuffer);
    scope.crossOriginIsolated = true;
    transformerMocks.getAvailableDtypes.mockResolvedValue(['q4', 'int8']);

    const webGpuDispose = vi.fn().mockResolvedValue(undefined);
    const wasmDispose = vi.fn().mockResolvedValue(undefined);
    const webGpuGenerator = Object.assign(
      vi.fn().mockRejectedValue(new Error('WebGPU shader execution failed')),
      { tokenizer: {}, dispose: webGpuDispose },
    );
    const failedWasmGenerator = Object.assign(
      vi.fn().mockRejectedValue(new Error('WASM inference failed')),
      { tokenizer: {}, dispose: wasmDispose },
    );
    transformerMocks.pipeline
      .mockResolvedValueOnce(webGpuGenerator)
      .mockResolvedValueOnce(failedWasmGenerator);

    await loadModel();
    await scope.dispatch({
      requestId: 29,
      type: 'generate',
      prompt: 'Kiểm tra reset sau lỗi WASM fallback',
    });

    expect(webGpuDispose).toHaveBeenCalledOnce();
    expect(wasmDispose).toHaveBeenCalledOnce();
    expect(transformerMocks.env.backends.onnx.wasm.numThreads).toBe(2);
    expect(terminals(29)).toEqual([
      expect.objectContaining({
        requestId: 29,
        type: 'error',
        code: 'GENERATION_FAILED',
        error: 'WASM inference failed',
      }),
    ]);

    await scope.dispatch({ requestId: 30, type: 'load', model: DEFAULT_LLM_MODEL });
    expect(transformerMocks.pipeline).toHaveBeenCalledTimes(3);
    expect(transformerMocks.pipeline).toHaveBeenNthCalledWith(
      3,
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({ device: 'wasm' }),
    );
  });

  it('disposes the WASM pipeline and reports an explicit error on WASM alignment failure', async () => {
    vi.stubGlobal('navigator', {
      hardwareConcurrency: 8,
      gpu: { requestAdapter: vi.fn().mockResolvedValue(null) },
    });
    vi.stubGlobal('SharedArrayBuffer', globalThis.SharedArrayBuffer || ArrayBuffer);
    scope.crossOriginIsolated = true;

    const failedDispose = vi.fn().mockResolvedValue(undefined);
    const failedGenerator = Object.assign(
      vi.fn().mockRejectedValue(new Error('RuntimeError: operation does not support unaligned accesses')),
      { tokenizer: {}, dispose: failedDispose },
    );
    transformerMocks.pipeline.mockResolvedValueOnce(failedGenerator);

    await loadModel();
    await scope.dispatch({
      requestId: 28,
      type: 'generate',
      prompt: 'Kiểm tra lỗi alignment dai dẳng',
    });

    expect(failedDispose).toHaveBeenCalledOnce();
    expect(transformerMocks.pipeline).toHaveBeenCalledTimes(1);
    expect(transformerMocks.env.backends.onnx.wasm.numThreads).toBe(2);
    expect(terminals(28)).toEqual([
      expect.objectContaining({
        requestId: 28,
        type: 'error',
        code: 'WASM_UNALIGNED_ACCESS',
        error: expect.stringContaining('bộ nhớ không căn chỉnh'),
      }),
    ]);
  });

  it('serializes load and remove-cache lifecycle commands and rejects concurrent generate with BUSY', async () => {
    let releaseLoad!: (value?: unknown) => void;
    const disposeMock = vi.fn().mockResolvedValue(undefined);
    const loadedModelFn = Object.assign(vi.fn(), { dispose: disposeMock });
    transformerMocks.pipeline.mockImplementationOnce(() => new Promise((resolve) => {
      releaseLoad = () => resolve(loadedModelFn);
    }));

    const loadPromise = scope.dispatch({ requestId: 20, type: 'load', model: DEFAULT_LLM_MODEL });
    const removePromise = scope.dispatch({ requestId: 21, type: 'remove-cache', model: DEFAULT_LLM_MODEL });

    await scope.dispatch({ requestId: 22, type: 'generate', prompt: 'blocked while loading' });
    expect(terminals(22)).toEqual([
      {
        requestId: 22,
        type: 'error',
        code: 'BUSY',
        error: expect.stringMatching(/đang xử lý/i),
      },
    ]);

    await vi.waitFor(() => {
      expect(releaseLoad).toBeTypeOf('function');
    });
    expect(transformerMocks.clearPipelineCache).not.toHaveBeenCalled();
    releaseLoad?.();
    await Promise.all([loadPromise, removePromise]);

    expect(terminals(20)).toEqual([]);
    expect(scope.messages).toContainEqual(expect.objectContaining({ requestId: 20, type: 'loaded' }));
    expect(disposeMock).toHaveBeenCalledTimes(1);
    expect(transformerMocks.clearPipelineCache).toHaveBeenCalledTimes(1);
    expect(scope.messages).toContainEqual(expect.objectContaining({ requestId: 21, type: 'cache-removed' }));
  });

  it('disposes a late-resolving WebGPU pipeline after stall timeout and switches to WASM', async () => {
    vi.useFakeTimers();
    try {
      transformerMocks.getAvailableDtypes.mockResolvedValue(['q4f16', 'q4']);
      let resolveLateWebGpu!: (value?: unknown) => void;
      const lateWebGpuDispose = vi.fn().mockResolvedValue(undefined);
      const lateWebGpuInstance = Object.assign(vi.fn(), { dispose: lateWebGpuDispose });

      transformerMocks.pipeline
        .mockImplementationOnce(() => new Promise((resolve) => {
          resolveLateWebGpu = () => resolve(lateWebGpuInstance);
        }))
        .mockResolvedValueOnce(model);

      const loadPromise = scope.dispatch({ requestId: 30, type: 'load', model: DEFAULT_LLM_MODEL });
      await vi.advanceTimersByTimeAsync(45_000);
      await loadPromise;

      expect(scope.messages).toContainEqual(expect.objectContaining({
        requestId: 30,
        type: 'loaded',
        device: 'wasm',
        dtype: 'q4',
      }));

      resolveLateWebGpu?.();
      await Promise.resolve();
      await Promise.resolve();
      expect(lateWebGpuDispose).toHaveBeenCalledTimes(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it('interrupts active generation on unload and emits cancelled with stopped metadata', async () => {
    await loadModel();
    const running = scope.dispatch({ requestId: 40, type: 'generate', prompt: 'long stream' });
    transformerMocks.streamers[0].callback_function('partial');

    const unloadPromise = scope.dispatch({ requestId: 41, type: 'unload' });
    await vi.waitFor(() => {
      expect(transformerMocks.interrupts).toHaveLength(1);
    });
    rejectGeneration?.(new Error('interrupted during unload'));
    await Promise.all([running, unloadPromise]);

    expect(terminals(40)).toEqual([
      expect.objectContaining({
        requestId: 40,
        type: 'cancelled',
        stopped: true,
      }),
    ]);
    expect(scope.messages).toContainEqual({ requestId: 41, type: 'unloaded' });
  });

  it('skips q4f16 on WebGPU adapters without shader-f16 support', async () => {
    vi.stubGlobal('navigator', {
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue({ features: new Set<string>() }),
      },
    });
    transformerMocks.getAvailableDtypes.mockResolvedValue(['q4f16', 'int8']);

    await loadModel();

    expect(transformerMocks.pipeline).toHaveBeenCalledWith(
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({ device: 'webgpu', dtype: 'int8' }),
    );
  });

  it('allows cold WebGPU first token compilation past 20s without premature fallback', async () => {
    vi.useFakeTimers();
    try {
      await loadModel();
      const running = scope.dispatch({ requestId: 50, type: 'generate', prompt: 'cold start' });

      await vi.advanceTimersByTimeAsync(30_000);
      transformerMocks.streamers[0].callback_function('ready');
      resolveGeneration?.();
      await running;

      expect(transformerMocks.pipeline).toHaveBeenCalledTimes(1);
      expect(transformerMocks.interrupts).toHaveLength(0);
      expect(terminals(50)).toEqual([
        expect.objectContaining({
          requestId: 50,
          type: 'complete',
          text: 'ready',
          device: 'webgpu',
          dtype: 'q4',
        }),
      ]);
    } finally {
      vi.useRealTimers();
    }
  });

  it('recovers from WASM memory access out of bounds by downgrading to one-thread compact mode and then int8', async () => {
    vi.stubGlobal('navigator', {
      hardwareConcurrency: 8,
      gpu: { requestAdapter: vi.fn().mockResolvedValue(null) },
    });
    vi.stubGlobal('SharedArrayBuffer', globalThis.SharedArrayBuffer || ArrayBuffer);
    scope.crossOriginIsolated = true;
    transformerMocks.getAvailableDtypes.mockResolvedValue(['q4', 'int8']);

    const mtDispose = vi.fn().mockResolvedValue(undefined);
    const mtGenerator = Object.assign(
      vi.fn().mockRejectedValue(new Error('RuntimeError: memory access out of bounds')),
      { tokenizer: {}, model: {}, processor: {}, dispose: mtDispose },
    );
    const stQ4Dispose = vi.fn().mockResolvedValue(undefined);
    const stQ4Generator = Object.assign(
      vi.fn().mockRejectedValue(new Error('RuntimeError: memory access out of bounds')),
      { tokenizer: {}, model: {}, processor: {}, dispose: stQ4Dispose },
    );
    const int8Generator = Object.assign(
      vi.fn().mockResolvedValue(undefined),
      { tokenizer: {}, model: {}, dispose: vi.fn().mockResolvedValue(undefined) },
    );

    transformerMocks.pipeline
      .mockResolvedValueOnce(mtGenerator)
      .mockResolvedValueOnce(stQ4Generator)
      .mockResolvedValueOnce(int8Generator);

    await loadModel();
    expect(transformerMocks.env.backends.onnx.wasm.numThreads).toBe(2);

    await scope.dispatch({
      requestId: 51,
      type: 'generate',
      prompt: 'Kiểm tra phục hồi memory access out of bounds',
    });

    expect(mtDispose).toHaveBeenCalledOnce();
    expect(stQ4Dispose).toHaveBeenCalledOnce();
    expect(mtGenerator.tokenizer).toBeNull();
    expect(mtGenerator.model).toBeNull();
    expect(mtGenerator.processor).toBeNull();
    expect(stQ4Generator.tokenizer).toBeNull();
    expect(stQ4Generator.model).toBeNull();
    expect(stQ4Generator.processor).toBeNull();
    expect(transformerMocks.pipeline).toHaveBeenCalledTimes(3);
    expect(transformerMocks.pipeline).toHaveBeenNthCalledWith(
      2,
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({ device: 'wasm', dtype: 'q4' }),
    );
    expect(transformerMocks.pipeline).toHaveBeenNthCalledWith(
      3,
      'text-generation',
      DEFAULT_LLM_MODEL.id,
      expect.objectContaining({ device: 'wasm', dtype: 'int8' }),
    );
    expect(transformerMocks.env.backends.onnx.wasm.numThreads).toBe(1);
    expect(int8Generator).toHaveBeenLastCalledWith(
      expect.arrayContaining([]),
      expect.objectContaining({ do_sample: false }),
    );
    expect(scope.messages).toContainEqual(expect.objectContaining({
      requestId: 51,
      type: 'runtime-changed',
      device: 'wasm',
      dtype: 'q4',
      reason: 'wasm-memory-recovery',
    }));
    expect(scope.messages).toContainEqual(expect.objectContaining({
      requestId: 51,
      type: 'runtime-changed',
      device: 'wasm',
      dtype: 'int8',
      reason: 'wasm-dtype-fallback',
    }));
    expect(terminals(51)).toContainEqual(expect.objectContaining({
      requestId: 51,
      type: 'complete',
      device: 'wasm',
      dtype: 'int8',
    }));
  });

  it('uses warm 25s WebGPU timeout after shader compilation and resets to cold 60s after unload', async () => {
    vi.useFakeTimers();
    try {
      await loadModel();

      // First turn compiles shader (cold 60s): still succeeds at 30s.
      const coldRun = scope.dispatch({ requestId: 60, type: 'generate', prompt: 'first turn' });
      await vi.advanceTimersByTimeAsync(30_000);
      transformerMocks.streamers[0].callback_function('warm');
      resolveGeneration?.();
      await coldRun;
      expect(terminals(60)).toEqual([
        expect.objectContaining({ requestId: 60, type: 'complete', device: 'webgpu' }),
      ]);

      // Unload resets hasCompiledWebGpuShader so reloading gets cold 60s again.
      await scope.dispatch({ requestId: 61, type: 'unload' });
      await scope.dispatch({ requestId: 62, type: 'load', model: DEFAULT_LLM_MODEL });
      const reloadedColdRun = scope.dispatch({ requestId: 63, type: 'generate', prompt: 'after reload' });
      await vi.advanceTimersByTimeAsync(30_000);
      transformerMocks.streamers[1].callback_function('reloaded');
      resolveGeneration?.();
      await reloadedColdRun;

      expect(terminals(63)).toEqual([
        expect.objectContaining({
          requestId: 63,
          type: 'complete',
          text: 'reloaded',
          device: 'webgpu',
        }),
      ]);
      expect(transformerMocks.interrupts).toHaveLength(0);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('WASM thread resolution and chat streaming optimization', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('resolves optimal WASM thread counts from crossOriginIsolated and hardwareConcurrency', () => {
    vi.stubGlobal('navigator', { hardwareConcurrency: 8 });
    vi.stubGlobal('self', { crossOriginIsolated: false });
    expect(resolveOptimalWasmThreads()).toBe(1);

    const fakeEnv: FakeEnv = {
      env: {
        backends: {
          onnx: {
            versions: { web: '1.31.0' },
            wasm: { wasmPaths: 'https://cdn.example/dist/' },
          },
        },
      },
    };
    configureOnnxWasmPaths(fakeEnv, 'wasm');
    expect(fakeEnv.env.backends.onnx.wasm.numThreads).toBe(1);

    vi.stubGlobal('self', { crossOriginIsolated: true });
    vi.stubGlobal('SharedArrayBuffer', ArrayBuffer);
    vi.stubGlobal('navigator', { hardwareConcurrency: 2 });
    expect(resolveOptimalWasmThreads()).toBe(1);
    expect(shouldUseOfflineEmbeddingOnly()).toBe(true);
    vi.stubGlobal('navigator', { hardwareConcurrency: 3 });
    expect(resolveOptimalWasmThreads()).toBe(1);
    expect(shouldUseOfflineEmbeddingOnly()).toBe(true);
    vi.stubGlobal('navigator', { hardwareConcurrency: 4 });
    expect(resolveOptimalWasmThreads()).toBe(2);
    expect(shouldUseOfflineEmbeddingOnly()).toBe(true);
    expect(resolveOptimalWasmThreads(1)).toBe(1);
    vi.stubGlobal('navigator', { hardwareConcurrency: 8 });
    expect(resolveOptimalWasmThreads()).toBe(2);
    expect(shouldUseOfflineEmbeddingOnly()).toBe(false);
    expect(configureOnnxWasmPaths(fakeEnv, 'wasm')).toBe(2);
    expect(fakeEnv.env.backends.onnx.wasm.numThreads).toBe(2);
    expect(fakeEnv.env.backends.onnx.wasm.simd).toBe(true);
    expect(fakeEnv.env.backends.onnx.wasm.proxy).toBe(false);
    expect(configureOnnxWasmPaths(fakeEnv, 'wasm', 1)).toBe(1);
    expect(fakeEnv.env.backends.onnx.wasm.numThreads).toBe(1);
    expect(configureOnnxWasmPaths(fakeEnv, 'webgpu')).toBe(1);
    expect(getOnnxSessionOptions('wasm')).toEqual({
      enableCpuMemArena: false,
      enableMemPattern: false,
    });
    expect(getOnnxSessionOptions('webgpu')).toEqual({
      enableMemPattern: false,
    });

    const unsetPathsEnv: {
      env: {
        backends: {
          onnx: {
            versions: { web: string };
            wasm: { wasmPaths?: unknown };
          };
        };
      };
    } = {
      env: {
        backends: {
          onnx: {
            versions: { web: '1.31.1' },
            wasm: {},
          },
        },
      },
    };
    configureOnnxWasmPaths(unsetPathsEnv, 'wasm');
    expect(unsetPathsEnv.env.backends.onnx.wasm.wasmPaths).toEqual({
      mjs: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.mjs',
      wasm: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.wasm',
    });
  });

  it('skips automatic 384D embedding loading on <=4-core devices and caps SQLite bulk cache at -2000 KiB', async () => {
    vi.stubGlobal('navigator', { hardwareConcurrency: 4 });
    const { embedTextsPretrained } = await import('./engines/engines.ts');
    expect(await embedTextsPretrained(['xin chào'], { allowDownload: false })).toBeNull();

    const { withHighSpeedBulkPragmas } = await import('./infrastructure/knowledgeStore.ts');
    const executedSql: string[] = [];
    const fakeDb = {
      exec(sql: string) {
        executedSql.push(sql);
      },
    } as unknown as Parameters<typeof withHighSpeedBulkPragmas>[0];
    await withHighSpeedBulkPragmas(fakeDb, async () => {});
    const combinedSql = executedSql.join('\n');
    expect(combinedSql).toContain('PRAGMA cache_size=-2000;');
    expect(combinedSql).not.toContain('-131072');
  });

  it('gates LLM worker creation and loadLLM behind sequential knowledge bootstrap completion', async () => {
    class GateMockWorker {
      static instances: GateMockWorker[] = [];
      url: string;
      messages: WorkerMessage[] = [];
      listeners = new Map<string, WorkerEventListener[]>();
      terminated = false;
      constructor(url: string) {
        this.url = String(url);
        GateMockWorker.instances.push(this);
      }
      addEventListener(type: string, cb: WorkerEventListener) {
        const list = this.listeners.get(type) || [];
        list.push(cb);
        this.listeners.set(type, list);
      }
      postMessage(msg: WorkerMessage) {
        this.messages.push(msg);
      }
      emit(type: string, data: WorkerMessage) {
        for (const cb of this.listeners.get(type) || []) {
          cb({ data, message: data?.message });
        }
      }
      terminate() {
        this.terminated = true;
      }
    }

    vi.stubGlobal('Worker', GateMockWorker);
    let resolveGate!: (ready: boolean) => void;
    const gatePromise = new Promise<boolean>((resolve) => {
      resolveGate = resolve;
    });
    const readyRef = { current: false };
    let runtimeRef: ReturnType<typeof useModelRuntime> | null = null;

    function GateHarness() {
      const searchClientRef = useRef<StubSearchClient | null>(null);
      const runtime = useModelRuntime({
        searchClientRef,
        isKnowledgeReadyRef: readyRef,
        waitForKnowledgeReady: () => gatePromise,
      });
      runtimeRef = runtime;
      return <div data-testid="gate-llm-status">{runtime.llmState.status}</div>;
    }

    const { unmount } = render(<GateHarness />);
    expect(GateMockWorker.instances.length).toBe(0);

    let loadPromise: Promise<unknown> | null = null;
    await act(async () => {
      loadPromise = runtimeRef!.loadLLM();
      await Promise.resolve();
    });
    // Still waiting for SQLite OPFS + DEMF v2 bootstrap: no LLM worker spawned yet.
    expect(GateMockWorker.instances.length).toBe(0);
    expect(screen.getByTestId('gate-llm-status').textContent).toBe('loading');

    await act(async () => {
      readyRef.current = true;
      resolveGate(true);
      await gatePromise;
      await Promise.resolve();
    });
    expect(GateMockWorker.instances.some((w) => w.url.includes('llm.worker'))).toBe(true);
    const llmWorker = GateMockWorker.instances.find((w) => w.url.includes('llm.worker'))!;
    await act(async () => {
      llmWorker.emit('message', {
        requestId: llmWorker.messages[0].requestId,
        type: 'loaded',
        modelId: DEFAULT_LLM_MODEL.id,
        device: 'wasm',
        dtype: 'q4',
        cached: true,
      });
      await loadPromise;
    });
    expect(screen.getByTestId('gate-llm-status').textContent).toBe('loaded');
    unmount();

    // If knowledge bootstrap fails (resolves false), loadLLM must fail fast without spawning LLM worker.
    GateMockWorker.instances.length = 0;
    const failedReadyRef = { current: false };
    let failedRuntimeRef: ReturnType<typeof useModelRuntime> | null = null;
    function FailedGateHarness() {
      const searchClientRef = useRef<StubSearchClient | null>(null);
      const runtime = useModelRuntime({
        searchClientRef,
        isKnowledgeReadyRef: failedReadyRef,
        waitForKnowledgeReady: () => Promise.resolve(false),
      });
      failedRuntimeRef = runtime;
      return <div data-testid="failed-gate-status">{runtime.llmState.status}</div>;
    }
    const failedView = render(<FailedGateHarness />);
    await act(async () => {
      await failedRuntimeRef!.loadLLM();
    });
    expect(GateMockWorker.instances.length).toBe(0);
    expect(screen.getByTestId('failed-gate-status').textContent).toBe('error');
    failedView.unmount();
  });

  it('suppresses unrelated knowledge candidates on unknown conversational prompts while preserving matched entries', () => {
    const candidates = [
      {
        id: 'kb-english',
        question: 'Bảng chữ cái tiếng Anh gồm những chữ nào?',
        keywords: ['bảng chữ cái', 'tiếng anh'],
        answer: 'Bảng chữ cái tiếng Anh gồm 26 chữ cái.',
        source: 'bundled',
        vectorKeys: [],
      },
      {
        id: 'kb-code',
        question: 'Bạn có thể giúp tôi tìm lỗi trong đoạn mã này không?',
        keywords: ['lập trình', 'tìm lỗi'],
        answer: 'Hãy dán đoạn mã để mình kiểm tra.',
        source: 'bundled',
        vectorKeys: [],
      },
    ];

    expect(buildLLMContext({ status: 'unknown', answer: '', question: '' }, candidates, 'bạn thấy thế nào')).toEqual([]);
    expect(
      buildLLMContext(
        { status: 'matched', answer: '', question: '', entry: candidates[0] },
        candidates,
        'bảng chữ cái tiếng anh'
      )
    ).toEqual([
      {
        title: 'Bảng chữ cái tiếng Anh gồm những chữ nào?',
        content: 'Bảng chữ cái tiếng Anh gồm 26 chữ cái.',
      },
    ]);
  });

  it('blocks Tier 3 LLM hallucination and batches Tier 2 streamed tokens per animation frame', async () => {
    const rafQueue: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
      rafQueue.push(cb);
      return rafQueue.length;
    });
    vi.stubGlobal('cancelAnimationFrame', vi.fn());

    let messages: ChatMessage[] = [];
    const setMessages = vi.fn((updater: ChatMessage[] | ((prev: ChatMessage[]) => ChatMessage[])) => {
      messages = typeof updater === 'function' ? updater(messages) : updater;
    });

    let resolveGenerate!: {
      resolve: (value?: unknown) => void;
      callbacks: { onToken: (text: string) => void } & Record<string, unknown>;
    };
    let rejectGenerate!: (error: unknown) => void;
    const generateMock = vi.fn((_payload, callbacks) => new Promise((resolve, reject) => {
      resolveGenerate = { resolve: resolve as (value?: unknown) => void, callbacks };
      rejectGenerate = reject;
    }));
    const startTypewriterReply = vi.fn();
    const kbEntry = {
      id: 'kb-1',
      question: 'Bảng chữ cái tiếng Anh gồm những chữ nào?',
      keywords: ['bảng chữ cái', 'tiếng anh'],
      answer: 'Bảng chữ cái tiếng Anh gồm 26 chữ cái.',
      source: 'bundled',
      status: 'approved',
    };
    const searchDetailedMock = vi.fn(async (query: string) => {
      if (query.includes('bảng chữ cái')) {
        return {
          result: {
            status: 'ambiguous',
            answer: kbEntry.answer,
            entry: kbEntry,
            score: 0.72,
            question: query,
          },
          candidates: [kbEntry],
        };
      }
      return {
        result: {
          status: 'unknown',
          answer: '',
          score: 0.2,
          question: query,
        },
        candidates: [],
      };
    });

    const controller = createChatController({
      isTyping: false,
      isStreaming: false,
      isDataLoading: false,
      setMessages,
      getMessages: () => messages,
      knowledgeData: { qaData: [kbEntry] },
      searchClientRef: { current: { searchDetailed: searchDetailedMock } as unknown as StubSearchClient },
      indexReadyRef: { current: true },
      clearAllTimers: vi.fn(),
      setIsTyping: vi.fn(),
      setIsStreaming: vi.fn(),
      appendBotReply: vi.fn(),
      handleLearnCommand: vi.fn(),
      handleImportButtonClick: vi.fn(),
      handleExportButtonClick: vi.fn(),
      clearLLMIdleUnload: vi.fn(),
      thinkingTimerRef: { current: null },
      llmState: { status: 'loaded', progress: null, error: '', modelId: '', device: 'wasm', dtype: 'int8', cached: null },
      llmClientRef: { current: { generate: generateMock } as unknown as StubLLMClient },
      setUnknownQuestions: vi.fn(),
      startTypewriterReply,
      scheduleLLMIdleUnload: vi.fn(),
      beginLLMGeneration: () => 1,
      activeBotIdRef: { current: null },
      setLLMState: vi.fn(),
      isCurrentLLMGeneration: () => true,
      stopStreamingCleanly: vi.fn(),
      clearConversation: vi.fn(),
    });

    // Tier 3 unrelated query with loaded Gemma 3: falls back to local LLM with disclaimer metadata
    controller.handleSendMessage('bạn thấy thế nào');
    await vi.waitFor(() => {
      expect(generateMock).toHaveBeenCalledTimes(1);
    });
    expect(generateMock.mock.calls[0][0].fallbackMode).toBe(true);
    expect(messages[messages.length - 1].llmFallback).toBe(true);
    expect(messages[messages.length - 1].unknownQuestion).toBe('bạn thấy thế nào');
    resolveGenerate.resolve({ type: 'complete', device: 'wasm', dtype: 'int8' });
    await vi.waitFor(() => {
      expect(messages[messages.length - 1].isStreaming).toBe(false);
    });

    // Tier 2 partial match (0.55 <= S < 0.85): invokes Gemma 3 with grounded context & streams via RAF
    controller.handleSendMessage('bảng chữ cái tiếng anh gồm những chữ');
    await vi.waitFor(() => {
      expect(generateMock).toHaveBeenCalledTimes(2);
    });

    expect(generateMock.mock.calls[1][0].context).toEqual([
      {
        title: 'Bảng chữ cái tiếng Anh gồm những chữ nào?',
        content: 'Bảng chữ cái tiếng Anh gồm 26 chữ cái.',
        source: 'bundled',
      },
    ]);

    const setMessagesCallsBeforeTokens = setMessages.mock.calls.length;
    resolveGenerate.callbacks.onToken('Xin ');
    resolveGenerate.callbacks.onToken('chào ');
    resolveGenerate.callbacks.onToken('bạn');

    // Batched into a single pending RAF rather than 3 synchronous state updates
    expect(setMessages.mock.calls.length).toBe(setMessagesCallsBeforeTokens);
    expect(rafQueue).toHaveLength(1);

    rafQueue.shift()!(0);
    expect(setMessages.mock.calls.length).toBe(setMessagesCallsBeforeTokens + 1);
    expect(messages[messages.length - 1].text).toBe('Xin chào bạn');

    // Trailing token before completion is flushed synchronously when complete arrives
    resolveGenerate.callbacks.onToken('!');
    resolveGenerate.resolve({ type: 'complete', device: 'wasm', dtype: 'int8' });
    await vi.waitFor(() => {
      expect(messages[messages.length - 1].isStreaming).toBe(false);
    });
    expect(messages[messages.length - 1].text).toBe('Xin chào bạn!');

    controller.handleSendMessage('bảng chữ cái tiếng anh gồm những chữ');
    await vi.waitFor(() => {
      expect(generateMock).toHaveBeenCalledTimes(3);
    });
    const memoryError = new Error(LLM_MEMORY_EXHAUSTED_NOTE) as Error & { code: string };
    memoryError.code = LLM_MEMORY_EXHAUSTED_CODE;
    rejectGenerate(memoryError);
    await vi.waitFor(() => {
      expect(messages[messages.length - 1].isStreaming).toBe(false);
    });
    expect(messages[messages.length - 1]).toEqual(expect.objectContaining({
      text: expect.stringContaining(kbEntry.answer),
      aiMode: 'knowledge',
      isError: false,
    }));
    expect(messages[messages.length - 1].text).toContain(LLM_MEMORY_EXHAUSTED_NOTE);
  });

  it('respects live isTypingRef, isStreamingRef, isDataLoadingRef, and llmStatusRef without recreating createChatController', () => {
    const isTypingRef = { current: false };
    const isStreamingRef = { current: false };
    const isDataLoadingRef = { current: true };
    const llmStatusRef = { current: 'not-loaded' };
    const setMessages = vi.fn();
    const setIsTyping = vi.fn();

    const controller = createChatController({
      isTypingRef,
      isStreamingRef,
      isDataLoadingRef,
      setMessages,
      knowledgeData: { qaData: [] },
      searchClientRef: { current: null },
      indexReadyRef: { current: false },
      clearAllTimers: vi.fn(),
      setIsTyping,
      setIsStreaming: vi.fn(),
      appendBotReply: vi.fn(),
      handleLearnCommand: vi.fn(),
      handleImportButtonClick: vi.fn(),
      handleExportButtonClick: vi.fn(),
      clearLLMIdleUnload: vi.fn(),
      thinkingTimerRef: { current: null },
      llmStatusRef,
      llmClientRef: { current: null },
      setUnknownQuestions: vi.fn(),
      startTypewriterReply: vi.fn(),
      scheduleLLMIdleUnload: vi.fn(),
      beginLLMGeneration: () => 1,
      activeBotIdRef: { current: null },
      setLLMState: vi.fn(),
      isCurrentLLMGeneration: () => true,
      stopStreamingCleanly: vi.fn(),
      clearConversation: vi.fn(),
    });

    controller.handleSendMessage('Blocked while loading');
    expect(setMessages).not.toHaveBeenCalled();

    isDataLoadingRef.current = false;
    isTypingRef.current = true;
    controller.handleSendMessage('Blocked while typing');
    expect(setMessages).not.toHaveBeenCalled();

    isTypingRef.current = false;
    isStreamingRef.current = true;
    controller.handleSendMessage('Blocked while streaming');
    expect(setMessages).not.toHaveBeenCalled();

    isStreamingRef.current = false;
    llmStatusRef.current = 'loaded';
    controller.handleSendMessage('Ready to send');
    expect(setMessages).toHaveBeenCalledTimes(1);
    expect(setIsTyping).toHaveBeenCalledWith(true);
  });

  it('registers the COOP/COEP service worker from index.html and prevents infinite reloads when unsupported', async () => {
    const fs = await import('node:fs');
    const html = fs.readFileSync('index.html', 'utf8');
    const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
    expect(scriptMatch).toBeTruthy();
    const scriptBody = scriptMatch![1].replace('%BASE_URL%', '/Demi/');

    const reload = vi.fn();
    const unregister = vi.fn().mockResolvedValue(true);
    const register = vi.fn().mockResolvedValue({
      active: { state: 'activated' },
      installing: null,
      waiting: null,
      unregister,
    });
    const sessionMap = new Map<string, string>();
    const makeFakeWindow = (isolated: boolean): Record<string, unknown> => ({
      crossOriginIsolated: isolated,
      isSecureContext: true,
      self: null,
      top: null,
      sessionStorage: {
        getItem: (key: string) => sessionMap.get(key) ?? null,
        setItem: (key: string, value: string) => sessionMap.set(key, value),
        removeItem: (key: string) => sessionMap.delete(key),
      },
      location: { reload },
    });

    // Pass 1: !crossOriginIsolated -> registers /Demi/coi-serviceworker.js and reloads exactly once
    const firstWin = makeFakeWindow(false);
    firstWin.self = firstWin;
    firstWin.top = firstWin;
    const nav = {
      serviceWorker: {
        controller: null,
        register,
        addEventListener: vi.fn(),
      },
    };
    new Function('window', 'navigator', scriptBody)(firstWin, nav);
    await Promise.resolve();
    await Promise.resolve();

    expect(register).toHaveBeenCalledWith('/Demi/coi-serviceworker.js', { scope: '/Demi/' });
    expect(sessionMap.get('demi_coi_reload_attempted')).toBe('1');
    expect(reload).toHaveBeenCalledTimes(1);

    // Pass 2: still !crossOriginIsolated (e.g. browser rejects credentialless) -> does NOT reload again and unregisters
    reload.mockClear();
    register.mockClear();
    new Function('window', 'navigator', scriptBody)(firstWin, nav);
    await Promise.resolve();
    await Promise.resolve();

    expect(reload).not.toHaveBeenCalled();
    expect(unregister).toHaveBeenCalledTimes(1);

    // Pass 3: crossOriginIsolated === true -> clears reload marker cleanly
    const isolatedWin = makeFakeWindow(true);
    isolatedWin.self = isolatedWin;
    isolatedWin.top = isolatedWin;
    register.mockClear();
    new Function('window', 'navigator', scriptBody)(isolatedWin, nav);
    expect(sessionMap.has('demi_coi_reload_attempted')).toBe(false);
    expect(register).not.toHaveBeenCalled();
  });
});

describe("llmClient.ui.test.jsx", () => {
class MockWorker {
  static instances: MockWorker[] = [];
  url: string;
  options: Record<string, unknown>;
  listeners: Map<string, WorkerEventListener[]>;
  messages: WorkerMessage[];
  terminated: boolean;

  constructor(url: string, options: Record<string, unknown>) {
    this.url = url;
    this.options = options;
    this.listeners = new Map();
    this.messages = [];
    this.terminated = false;
    MockWorker.instances.push(this);
  }

  addEventListener(type: string, callback: WorkerEventListener) {
    const callbacks = this.listeners.get(type) || [];
    callbacks.push(callback);
    this.listeners.set(type, callbacks);
  }

  postMessage(message: WorkerMessage) {
    this.messages.push(message);
  }

  emit(type: string, data: WorkerMessage) {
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

  it('restarts the worker in forceWasm mode when WebGPU requires a clean WASM runtime', async () => {
    const client = createLLMClient();
    const loadPromise = client.load(DEFAULT_LLM_MODEL);
    const firstWorker = MockWorker.instances[0];
    const firstReq = firstWorker.messages[0];

    expect(firstReq.supportsWasmWorkerRestart).toBe(true);
    firstWorker.emit('message', {
      requestId: firstReq.requestId,
      type: 'error',
      code: 'WASM_WORKER_RESTART_REQUIRED',
      error: 'Cần khởi động lại Worker để chuyển sang WASM runtime chuẩn.',
    });

    await Promise.resolve();
    expect(firstWorker.terminated).toBe(true);
    expect(MockWorker.instances).toHaveLength(2);
    const secondWorker = MockWorker.instances[1];
    const secondReq = secondWorker.messages[0];
    expect(secondReq).toMatchObject({
      type: 'load',
      model: DEFAULT_LLM_MODEL,
      forceWasm: true,
      supportsWasmWorkerRestart: false,
    });

    secondWorker.emit('message', {
      requestId: secondReq.requestId,
      type: 'loaded',
      modelId: DEFAULT_LLM_MODEL.id,
      device: 'wasm',
      dtype: 'q4',
    });

    await expect(loadPromise).resolves.toMatchObject({
      type: 'loaded',
      device: 'wasm',
      dtype: 'q4',
    });
    client.dispose();
  });

  it('sanitizes history client-side and refreshes worker once on recoverable template/state errors', async () => {
    const onRuntimeChanged = vi.fn();
    const client = createLLMClient({ onRuntimeChanged });

    const loadPromise = client.load(DEFAULT_LLM_MODEL);
    const firstWorker = MockWorker.instances[0];
    firstWorker.emit('message', {
      requestId: firstWorker.messages[0].requestId,
      type: 'loaded',
      modelId: DEFAULT_LLM_MODEL.id,
      device: 'wasm',
      dtype: 'q4',
    });
    await loadPromise;

    const genPromise = client.generate({
      prompt: '  Câu hỏi mới  ',
      history: [
        { role: 'assistant', content: 'Bỏ qua mở đầu' },
        { role: 'user', content: 'Hỏi 1' },
        { role: 'assistant', content: 'Đáp 1' },
        { role: 'user', content: 'Hỏi lỗi' },
        { role: 'assistant', content: `${LLM_ERROR_PREFIX} Thử lại.`, isError: true },
      ],
    });

    const firstGenReq = firstWorker.messages[1];
    expect(firstGenReq.prompt).toBe('Câu hỏi mới');
    expect(firstGenReq.history).toEqual(normalizeConversationHistory([
      { role: 'user', content: 'Hỏi 1' },
      { role: 'assistant', content: 'Đáp 1' },
    ]));

    firstWorker.emit('message', {
      requestId: firstGenReq.requestId,
      type: 'error',
      code: 'CHAT_TEMPLATE_ERROR',
      error: 'Conversation roles must alternate user/assistant/user/assistant/...',
    });

    await Promise.resolve();
    expect(firstWorker.terminated).toBe(true);
    expect(MockWorker.instances).toHaveLength(2);

    const refreshedWorker = MockWorker.instances[1];
    const reloadReq = refreshedWorker.messages[0];
    expect(reloadReq).toMatchObject({
      type: 'load',
      model: DEFAULT_LLM_MODEL,
      forceWasm: true,
    });
    refreshedWorker.emit('message', {
      requestId: reloadReq.requestId,
      type: 'loaded',
      modelId: DEFAULT_LLM_MODEL.id,
      device: 'wasm',
      dtype: 'q4',
    });

    await vi.waitFor(() => {
      expect(refreshedWorker.messages).toHaveLength(2);
    });
    const retryReq = refreshedWorker.messages[1];
    expect(retryReq).toMatchObject({
      type: 'generate',
      prompt: 'Câu hỏi mới',
      forceWasm: true,
    });
    refreshedWorker.emit('message', {
      requestId: retryReq.requestId,
      type: 'complete',
      text: 'Đã phục hồi thành công',
      device: 'wasm',
      dtype: 'q4',
    });

    await expect(genPromise).resolves.toMatchObject({
      type: 'complete',
      text: 'Đã phục hồi thành công',
    });
    expect(onRuntimeChanged).toHaveBeenCalledWith(expect.objectContaining({
      reason: 'worker-state-refreshed',
    }));
    client.dispose();
  });

  it('clears loadedModel state on unload and matching removeCache so subsequent NOT_READY does not auto-reload', async () => {
    const client = createLLMClient();

    // 1. Load -> removeCache -> generate rejects directly with NOT_READY without spawning reload worker
    const loadPromise = client.load(DEFAULT_LLM_MODEL);
    const worker = MockWorker.instances[0];
    worker.emit('message', {
      requestId: worker.messages[0].requestId,
      type: 'loaded',
      modelId: DEFAULT_LLM_MODEL.id,
      device: 'wasm',
      dtype: 'q4',
    });
    await loadPromise;

    const removePromise = client.removeCache(DEFAULT_LLM_MODEL);
    const removeReq = worker.messages[1];
    worker.emit('message', { requestId: removeReq.requestId, type: 'cache-removed' });
    await removePromise;

    const afterRemoveGen = client.generate({ prompt: 'Sau khi xóa' });
    const genReq = worker.messages[2];
    worker.emit('message', {
      requestId: genReq.requestId,
      type: 'error',
      code: 'NOT_READY',
      error: 'Chưa nạp mô hình AI.',
    });
    await expect(afterRemoveGen).rejects.toThrow('Chưa nạp mô hình AI.');
    expect(MockWorker.instances).toHaveLength(1);

    // 2. Load -> unload -> generate must not auto-reload either
    const secondLoad = client.load(DEFAULT_LLM_MODEL);
    const secondLoadReq = worker.messages[3];
    worker.emit('message', {
      requestId: secondLoadReq.requestId,
      type: 'loaded',
      modelId: DEFAULT_LLM_MODEL.id,
      device: 'wasm',
      dtype: 'q4',
    });
    await secondLoad;

    const unloadPromise = client.unload();
    const unloadReq = worker.messages[4];
    worker.emit('message', { requestId: unloadReq.requestId, type: 'unloaded' });
    await unloadPromise;
    expect(worker.terminated).toBe(true);

    const afterUnloadGen = client.generate({ prompt: 'Sau khi giải phóng' });
    const newWorker = MockWorker.instances[1];
    newWorker.emit('message', {
      requestId: newWorker.messages[0].requestId,
      type: 'error',
      code: 'NOT_READY',
      error: 'Chưa nạp mô hình AI.',
    });
    await expect(afterUnloadGen).rejects.toThrow('Chưa nạp mô hình AI.');
    expect(MockWorker.instances).toHaveLength(2);
    client.dispose();
  });
});

describe('learning conflict session and count persistence regressions', () => {
  it('resets conflict review selections when reviewSessionId changes while preserving them on validationError', () => {
    const conflicts = Array.from({ length: 22 }, (_, index) => ({
      learnedIndex: index,
      entry: { id: `learn-${index}`, question: `Câu hỏi ${index + 1}?`, answer: `Mới ${index + 1}` },
      existing: { id: `orig-${index}`, question: `Gốc ${index + 1}?`, answer: `Cũ ${index + 1}` },
      reason: 'Câu hỏi gần nghĩa.',
    }));
    const onResolveExport = vi.fn();

    const { rerenderWith } = renderLearningManager({
      originalCount: 22,
      exportReview: {
        reviewSessionId: 'review-1',
        conflicts,
        stats: { original: 22, learned: 22, added: 0, duplicates: 0, conflicts: 22, total: 22 },
      },
      onResolveExport,
    });

    fireEvent.click(screen.getByRole('button', { name: 'Trang sau' }));
    fireEvent.change(document.querySelector('[data-conflict-index="20"]') as HTMLSelectElement, { target: { value: 'replace' } });
    expect(screen.getByText('Đã chọn 1/22')).toBeTruthy();

    // Same reviewSessionId + validationError preserves page and selections
    rerenderWith({
      originalCount: 22,
      exportReview: {
        reviewSessionId: 'review-1',
        conflicts,
        stats: { original: 22, learned: 22, added: 0, duplicates: 0, conflicts: 22, total: 22 },
        validationError: 'Vui lòng chọn cách xử lý cho tất cả các mục xung đột trước khi tiếp tục.',
      },
      onResolveExport,
    });
    expect(screen.getByRole('alert').textContent).toContain('Vui lòng chọn cách xử lý');
    expect(screen.getByText('Đã chọn 1/22')).toBeTruthy();
    expect((document.querySelector('[data-conflict-index="20"]') as HTMLSelectElement).value).toBe('replace');

    // New export session resets selections and page back to initial state
    rerenderWith({
      originalCount: 22,
      exportReview: {
        reviewSessionId: 'review-2',
        conflicts,
        stats: { original: 22, learned: 22, added: 0, duplicates: 0, conflicts: 22, total: 22 },
      },
      onResolveExport,
    });
    expect(screen.getByText('Đã chọn 0/22')).toBeTruthy();
    expect(screen.getByText(/Trang 1\/2/)).toBeTruthy();
  });

  it('increments persisted learningCount accurately across sequential review approvals', async () => {
    window.localStorage.clear();
    saveLearningSettings({ learningCount: 5 });

    await deleteKnowledgeDatabase();
    await saveLearnedKnowledgeRecord({
      id: 'learn-seq-1',
      question: 'Câu hỏi rà soát 1?',
      answer: 'Đáp án ban đầu 1.',
      keywords: ['rà soát 1'],
      status: 'approved',
    });
    await saveLearnedKnowledgeRecord({
      id: 'learn-seq-2',
      question: 'Câu hỏi rà soát 2?',
      answer: 'Đáp án ban đầu 2.',
      keywords: ['rà soát 2'],
      status: 'approved',
    });
    const proposal1 = await createLearnedKnowledgeReviewProposal({
      recordId: 'learn-seq-1',
      proposedRecord: {
        id: 'learn-seq-1',
        question: 'Câu hỏi rà soát 1?',
        answer: 'Đáp án mới 1.',
        keywords: ['rà soát 1'],
      },
      similarity: 0.92,
    });
    const proposal2 = await createLearnedKnowledgeReviewProposal({
      recordId: 'learn-seq-2',
      proposedRecord: {
        id: 'learn-seq-2',
        question: 'Câu hỏi rà soát 2?',
        answer: 'Đáp án mới 2.',
        keywords: ['rà soát 2'],
      },
      similarity: 0.91,
    });

    let latestHook: ReturnType<typeof useLearningManagement> | null = null;
    function HookHarness() {
      latestHook = useLearningManagement({
        appendBotReply: vi.fn(),
        clearExportReview: vi.fn(),
      });
      return <span data-testid="learning-count">{latestHook.learningCount}</span>;
    }

    try {
      render(<HookHarness />);
      const resolveFirstRef = latestHook!.handleResolveReviewProposal;
      await act(async () => {
        await resolveFirstRef(proposal1.proposalId, 'accept');
        await resolveFirstRef(proposal2.proposalId, 'accept');
      });

      expect(screen.getByTestId('learning-count').textContent).toBe('7');
      expect(loadLearningSettings().learningCount).toBe(7);
    } finally {
      await deleteKnowledgeDatabase();
      window.localStorage.clear();
    }
  });
});
});

describe('upgraded UX features (citations, shortcuts, filters, preview, backup confirm)', () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });
  it('displays citation origin, token speed, stopped status, and toggles citation details in MessageBubble', () => {
    render(
      <MessageBubble
        message={{
          id: 'cit-msg-1',
          sender: 'bot',
          text: 'Đây là câu trả lời tổng hợp.',
          time: '10:00',
          aiMode: 'llm',
          tokensPerSec: 16.4,
          stopped: true,
          isStreaming: false,
          citations: [{
            id: 'src-1',
            question: 'Quy tắc an toàn giao thông?',
            answer: 'Dừng lại khi có tín hiệu đèn đỏ.',
            source: 'bundled',
            categoryId: 'traffic',
            score: 0.94,
          }],
        }}
      />
    );

    expect(screen.getByText(/AI \+ Kho tri thức/)).toBeTruthy();
    expect(screen.getByText(/16\.4 tok\/s/)).toBeTruthy();
    expect(screen.getByText(/Đã dừng/)).toBeTruthy();

    const toggleButton = screen.getByRole('button', { name: /Nguồn \(1\)/ });
    expect(screen.queryByRole('region', { name: 'Chi tiết nguồn trích dẫn' })).toBeNull();

    fireEvent.click(toggleButton);
    const region = screen.getByRole('region', { name: 'Chi tiết nguồn trích dẫn' });
    expect(within(region).getByText('Quy tắc an toàn giao thông?')).toBeTruthy();
    expect(within(region).getByText(/Kho đóng gói · traffic · Khớp 94%/)).toBeTruthy();
  });

  it('shows Stop button while typing and recalls prompt history with ArrowUp/ArrowDown', () => {
    const onStopGenerating = vi.fn();
    const { rerender } = render(
      <ChatInput
        onSendMessage={vi.fn()}
        onStopGenerating={onStopGenerating}
        isStreaming={false}
        isTyping={true}
        disabled={true}
        promptHistory={['Câu hỏi một', 'Câu hỏi hai']}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: 'Dừng phản hồi' }));
    expect(onStopGenerating).toHaveBeenCalledOnce();

    rerender(
      <ChatInput
        onSendMessage={vi.fn()}
        onStopGenerating={onStopGenerating}
        isStreaming={false}
        isTyping={false}
        disabled={false}
        promptHistory={['Câu hỏi một', 'Câu hỏi hai']}
      />
    );

    const input = screen.getByLabelText('Nhập câu hỏi cho trợ lý AI Demi') as HTMLInputElement;
    fireEvent.keyDown(input, { key: 'ArrowUp' });
    expect(input.value).toBe('Câu hỏi hai');
    fireEvent.keyDown(input, { key: 'ArrowUp' });
    expect(input.value).toBe('Câu hỏi một');
    fireEvent.keyDown(input, { key: 'ArrowDown' });
    expect(input.value).toBe('Câu hỏi hai');
    fireEvent.keyDown(input, { key: 'ArrowDown' });
    expect(input.value).toBe('');
  });

  it('opens LearningManager and focuses search with Ctrl/Cmd + K', () => {
    mockElementScrollTo();
    render(<App />);

    fireEvent.keyDown(document, { key: 'k', ctrlKey: true });
    expect(screen.getByRole('dialog', { name: 'Quản lý kiến thức học được' })).toBeTruthy();
    const searchInput = screen.getByLabelText('Tìm kiếm kiến thức');
    expect(searchInput).toBeTruthy();
  });

  it('filters by source and category, renders live edit preview, and handles in-app backup confirmation', async () => {
    const onLoadPage = vi.fn().mockResolvedValue({
      records: [{
        id: 'traffic-1',
        question: 'Đèn vàng có ý nghĩa gì?',
        answer: 'Giảm tốc độ và dừng lại trước vạch.',
        keywords: ['đèn vàng'],
        source: 'learned',
        categoryId: 'traffic',
        status: 'approved',
      }],
      nextCursor: null,
      hasMore: false,
    });
    const onConfirmPendingBackup = vi.fn();
    const onCancelPendingBackup = vi.fn();

    renderLearningManager({
      onLoadPage,
      pendingBackupConfirm: {
        kind: 'full-backup',
        fileName: 'demi-backup.json',
        summary: { schemaVersion: 2, original: 100, learned: 5, unknown: 2, chat: 8, versions: 12, reviews: 1 },
      },
      onConfirmPendingBackup,
      onCancelPendingBackup,
    });

    await screen.findByText('Đèn vàng có ý nghĩa gì?');

    fireEvent.click(within(screen.getByRole('group', { name: 'Lọc theo nguồn kiến thức' })).getByRole('button', { name: 'Tất cả' }));
    await vi.waitFor(() => {
      expect(onLoadPage).toHaveBeenCalledWith(expect.objectContaining({ source: 'all' }));
    });

    fireEvent.change(screen.getByLabelText('Lọc theo danh mục'), { target: { value: 'traffic' } });
    await vi.waitFor(() => {
      expect(onLoadPage).toHaveBeenCalledWith(expect.objectContaining({ source: 'all', categoryId: 'traffic' }));
    });

    fireEvent.click(await screen.findByTitle('Sửa'));
    fireEvent.change(screen.getByLabelText('Câu hỏi'), { target: { value: 'Đèn vàng cần làm gì?' } });
    const preview = screen.getByRole('region', { name: 'Xem trước bản ghi đang sửa' });
    expect(within(preview).getByText('Đèn vàng cần làm gì?')).toBeTruthy();

    const backupConfirm = screen.getByRole('region', { name: 'Xác nhận khôi phục Backup' });
    expect(within(backupConfirm).getByText(/demi-backup\.json/)).toBeTruthy();
    fireEvent.click(within(backupConfirm).getByRole('button', { name: 'Xác nhận khôi phục' }));
    expect(onConfirmPendingBackup).toHaveBeenCalledOnce();
    fireEvent.click(within(backupConfirm).getByRole('button', { name: 'Hủy' }));
    expect(onCancelPendingBackup).toHaveBeenCalledOnce();
  });

  it('exports backup cleanly from the SQLite generation store and appends soft warning note for malformed active localStorage keys', async () => {
    await deleteKnowledgeDatabase();
    window.localStorage.clear();
    await saveLearnedKnowledgeRecord({
      id: 'ui-backup-learned-1',
      question: 'Kiến thức đã học từ IndexedDB?',
      answer: 'Được xuất trực tiếp từ Generation IndexedDB.',
      keywords: ['indexeddb'],
      status: 'approved',
    });

    vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:demi-test');
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});

    const appendBotReply = vi.fn();
    const setBackupProgress = vi.fn();
    const setBackupNotice = vi.fn();
    const management = createBackupManagement({
      knowledgeData: demiKnowledgeData,
      setKnowledgeSnapshot: vi.fn(),
      setMessages: vi.fn(),
      refreshAfterFullRestore: vi.fn(),
      refreshLearnedKnowledge: vi.fn(),
      refreshReviewProposals: vi.fn(),
      clearExportReview: vi.fn(),
      appendBotReply,
      setBackupProgress,
      setBackupNotice,
      setPendingBackupConfirm: vi.fn(),
      setShowLearningManager: vi.fn(),
    });

    try {
      await management.handleBackupExport();
      expect(appendBotReply).toHaveBeenCalledTimes(1);
      expect(appendBotReply.mock.calls[0][0]).toContain('Đã tạo backup Demi đầy đủ');
      expect(appendBotReply.mock.calls[0][0]).not.toContain('Lưu ý nhẹ');
      expect(setBackupNotice).toHaveBeenLastCalledWith(null);

      // Inject malformed JSON inside active localStorage keys and re-export
      window.localStorage.setItem(UNKNOWN_QUESTIONS_KEY, '{broken-unknown-json');
      window.localStorage.setItem(CHAT_STORAGE_KEY, '{broken-chat-json');
      await management.handleBackupExport();
      expect(appendBotReply).toHaveBeenCalledTimes(2);
      expect(appendBotReply.mock.calls[1][0]).toContain('Đã tạo backup Demi đầy đủ');
      expect(appendBotReply.mock.calls[1][0]).toContain('Lưu ý nhẹ:');
      expect(appendBotReply.mock.calls[1][0]).toContain(UNKNOWN_QUESTIONS_KEY);
      expect(appendBotReply.mock.calls[1][0]).toContain(CHAT_STORAGE_KEY);
      expect(setBackupNotice).toHaveBeenLastCalledWith(
        expect.objectContaining({
          type: 'warning',
          title: 'Lưu ý nhẹ khi xuất backup',
          message: expect.stringContaining(UNKNOWN_QUESTIONS_KEY),
        })
      );
    } finally {
      await deleteKnowledgeDatabase();
      window.localStorage.clear();
    }
  });

  it('safely formats missing or null counts without throwing toLocaleString TypeErrors', async () => {
    render(
      <ChatSidebar
        onSelectQuestion={vi.fn()}
        suggestedQuestions={[]}
        onNewChat={vi.fn()}
        learnedTotal={null}
        originalCount={undefined}
        mobileOpen={false}
        onCloseMobile={vi.fn()}
      />
    );
    expect(screen.getByText(/0 đã học · 0 kiến thức gốc/)).toBeTruthy();

    const { rerenderWith } = renderLearningManager({
      embeddingState: { status: 'indexing', progress: { stage: 'index' }, error: '' },
    });
    expect(screen.getByText(/Đã lập chỉ mục 0 \/ 0 bản ghi/)).toBeTruthy();

    rerenderWith({
      embeddingState: { status: 'removing', progress: { stage: 'remove-index' }, error: '' },
    });
    expect(screen.getByText(/Đang gỡ chỉ mục 0 \/ 0 bản ghi/)).toBeTruthy();

    await deleteKnowledgeDatabase();

    const { createKnowledgeBackupStream } = await import('./infrastructure/knowledgeStore.ts');
    const reader = createKnowledgeBackupStream({}).getReader();
    const chunks: BlobPart[] = [];
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      chunks.push(value);
    }
    const streamBlob = new Blob(chunks, { type: 'application/x-ndjson' });
    const streamText = await new Promise((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => resolve(fr.result);
      fr.onerror = () => reject(fr.error);
      fr.readAsText(streamBlob);
    });
    const file = {
      name: 'demi-stream.ndjson',
      size: streamBlob.size,
      text: async () => streamText,
    };

    const setBackupProgress = vi.fn();
    const setPendingBackupConfirm = vi.fn();
    const appendBotReply = vi.fn();
    const management = createBackupManagement({
      knowledgeData: demiKnowledgeData,
      setKnowledgeSnapshot: vi.fn(),
      setMessages: vi.fn(),
      refreshAfterFullRestore: vi.fn(),
      refreshLearnedKnowledge: vi.fn(),
      refreshReviewProposals: vi.fn(),
      clearExportReview: vi.fn(),
      appendBotReply,
      setBackupProgress,
      setPendingBackupConfirm,
      setShowLearningManager: vi.fn(),
    });

    try {
      const input = { files: [file], value: 'demi-stream.ndjson' };
      await management.handleStreamingBackupImport({ currentTarget: input });
      expect(appendBotReply).not.toHaveBeenCalled();
      expect(setPendingBackupConfirm).toHaveBeenCalledWith(
        expect.objectContaining({ kind: 'streaming-backup', fileName: 'demi-stream.ndjson' })
      );
      expect(setBackupProgress).toHaveBeenCalledWith(
        expect.objectContaining({
          active: true,
          stage: 'stage',
          label: expect.stringContaining('Đang xác minh backup streaming ('),
        })
      );
    } finally {
      await deleteKnowledgeDatabase();
    }
  });

  it('renders and dismisses backupNotice warning banner in LearningManager', () => {
    const onDismissBackupNotice = vi.fn();
    renderLearningManager({
      backupNotice: {
        type: 'warning',
        title: 'Lưu ý nhẹ khi xuất backup',
        message: 'Đã lọc bỏ 1 bản ghi lỗi trong demi_atgt_custom_knowledge_base_v1.',
      },
      onDismissBackupNotice,
    });

    const notice = screen.getByRole('status', { name: 'Thông báo cảnh báo backup' });
    expect(within(notice).getByText('Lưu ý nhẹ khi xuất backup')).toBeTruthy();
    expect(within(notice).getByText(/đã lọc bỏ 1 bản ghi lỗi/i)).toBeTruthy();
    fireEvent.click(within(notice).getByRole('button', { name: 'Đóng thông báo backup' }));
    expect(onDismissBackupNotice).toHaveBeenCalledOnce();
  });

  it('debounces search input by 300ms and flushes immediately on Enter or Clear', async () => {
    vi.useFakeTimers();
    try {
      const onLoadPage = vi.fn().mockResolvedValue({
        records: [{
          id: 'debounced-1',
          question: 'Kiến thức tìm theo debounce',
          answer: 'Kết quả chính xác.',
          keywords: ['debounce'],
          status: 'approved',
        }],
        nextCursor: null,
        hasMore: false,
      });

      renderLearningManager({ onLoadPage });
      await act(async () => {
        await Promise.resolve();
      });
      expect(onLoadPage).toHaveBeenCalledTimes(1);

      const searchInput = screen.getByPlaceholderText('Tìm câu hỏi, câu trả lời, từ khóa...');
      fireEvent.change(searchInput, { target: { value: 'debounce' } });

      // Must not query the store before 300ms elapses
      await act(async () => {
        vi.advanceTimersByTime(250);
        await Promise.resolve();
      });
      expect(onLoadPage).toHaveBeenCalledTimes(1);

      // Fires at 300ms
      await act(async () => {
        vi.advanceTimersByTime(60);
        await Promise.resolve();
      });
      expect(onLoadPage).toHaveBeenLastCalledWith(expect.objectContaining({ query: 'debounce' }));

      // Enter key flushes immediately without waiting 300ms
      fireEvent.change(searchInput, { target: { value: 'enter-flush' } });
      fireEvent.keyDown(searchInput, { key: 'Enter' });
      await act(async () => {
        await Promise.resolve();
      });
      expect(onLoadPage).toHaveBeenLastCalledWith(expect.objectContaining({ query: 'enter-flush' }));

      // Clear button flushes empty query immediately without waiting 300ms
      fireEvent.click(screen.getByRole('button', { name: 'Xóa từ khóa tìm kiếm' }));
      await act(async () => {
        await Promise.resolve();
      });
      expect(onLoadPage).toHaveBeenLastCalledWith(expect.objectContaining({ query: '' }));
    } finally {
      vi.useRealTimers();
    }
  });

  it('applies bulk selection smoothly across 220 conflicts and submits immediately', () => {
    const bulkConflicts = Array.from({ length: 220 }, (_, index) => ({
      learnedIndex: index,
      entry: { id: `bulk-learn-${index}`, question: `Câu hỏi ${index + 1}?`, answer: `Mới ${index + 1}` },
      existing: { id: `bulk-orig-${index}`, question: `Câu hỏi gốc ${index + 1}?`, answer: `Cũ ${index + 1}` },
      reason: 'Câu hỏi gần nghĩa nhưng câu trả lời khác.',
    }));
    const onResolveExport = vi.fn();

    renderLearningManager({
      learned: [],
      originalCount: 220,
      exportReview: {
        conflicts: bulkConflicts,
        stats: { original: 220, learned: 220, added: 0, duplicates: 0, conflicts: 220, total: 220 },
      },
      onResolveExport,
    });

    fireEvent.change(screen.getByLabelText('Chọn cách xử lý hàng loạt'), { target: { value: 'replace' } });
    fireEvent.click(screen.getByRole('button', { name: 'Áp dụng cho tất cả' }));
    expect(screen.getByText('Đã chọn 220/220')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Trang sau' }));
    expect(screen.getByText(/Trang 2\/11/)).toBeTruthy();

    fireEvent.click(screen.getByText('Áp dụng và tải JSON'));
    expect(onResolveExport).toHaveBeenCalledWith(Array(220).fill('replace'));
  });

  it('queues sequential useDemiBootstrap runs and trims unknown question when teaching from App', async () => {
    mockElementScrollTo();
    window.matchMedia = vi.fn().mockReturnValue({ matches: true });
    await deleteKnowledgeDatabase();
    window.localStorage.clear();

    const { useDemiBootstrap } = await import('./features/chat/chatRuntime.ts');
    const bootstrapModule = await import('./infrastructure/knowledgeStore.ts');

    function BootstrapHarness({ signature }: { signature: string }) {
      const searchClientRef = useRef<StubSearchClient | null>(null);
      const indexReadyRef = useRef(false);
      const state = useDemiBootstrap({
        knowledgeData: { qaData: [] },
        baseDataSignature: signature,
        searchClientRef,
        indexReadyRef,
        onInitialized: vi.fn(),
        onFailure: vi.fn(),
      });
      return <div data-testid="boot-loading">{String(state.isDataLoading)}</div>;
    }

    try {
      const { rerender } = render(<BootstrapHarness signature="queue-sig-1" />);

      // Trigger a second bootstrap run while the first may still be pending:
      // it must queue behind the first instead of racing the SQLite store.
      rerender(<BootstrapHarness signature="queue-sig-2" />);
      await vi.waitFor(() => {
        expect(screen.getByTestId('boot-loading').textContent).toBe('false');
      });
      expect(await bootstrapModule.getKnowledgeMetadata('bundled-signature')).toBe('queue-sig-2');
    } finally {
      cleanup();
      vi.restoreAllMocks();
      await deleteKnowledgeDatabase();
    }

    // Verify App handleTeachQuestion trims surrounding whitespace and appends " | "
    window.localStorage.setItem(
      CHAT_STORAGE_KEY,
      JSON.stringify([
        {
          id: 'bot-unknown-trim',
          sender: 'bot',
          text: 'Chưa rõ câu trả lời.',
          time: '09:00',
          unknownQuestion: '   Câu hỏi có khoảng trắng?   ',
          isStreaming: false,
        },
      ])
    );

    render(<App />);
    fireEvent.click(screen.getByRole('button', { name: 'Dạy bot câu này' }));
    const input = screen.getByLabelText('Nhập câu hỏi cho trợ lý AI Demi') as HTMLInputElement;
    expect(input.value).toBe('/learn Câu hỏi có khoảng trắng? | ');
    window.localStorage.clear();
  });

  it('clears pending backup confirmation on commit, blocks concurrent double-clicks, and defers signature computation', async () => {
    await deleteKnowledgeDatabase();
    window.localStorage.clear();

    const { createFullBackup } = await import('./utils/coreUtils.ts');
    const largeBundled = {
      ...demiKnowledgeData,
      qaData: Array.from({ length: 120 }, (_, idx) => ({
        id: `qa-${idx}`,
        keywords: [`từ khóa ${idx}`],
        answer: `Câu trả lời ${idx}`,
      })),
    };
    const backupObj = createFullBackup(largeBundled, window.localStorage, {}, { versions: [], reviews: [] });
    const backupText = JSON.stringify(backupObj);
    const file = {
      name: 'demi-backup.json',
      size: backupText.length,
      text: async () => backupText,
    };

    const setPendingBackupConfirm = vi.fn();
    const setKnowledgeSnapshot = vi.fn();
    const appendBotReply = vi.fn();
    let releaseRefresh!: (value?: unknown) => void;
    const refreshAfterFullRestore = vi.fn(
      () => new Promise((_, reject) => {
        releaseRefresh = () => reject(new Error('UI refresh failed'));
      }),
    );

    const management = createBackupManagement({
      knowledgeData: demiKnowledgeData,
      setKnowledgeSnapshot,
      setMessages: vi.fn(),
      refreshAfterFullRestore,
      refreshLearnedKnowledge: vi.fn(),
      refreshReviewProposals: vi.fn(),
      clearExportReview: vi.fn(),
      appendBotReply,
      setBackupProgress: vi.fn(),
      setPendingBackupConfirm,
      setShowLearningManager: vi.fn(),
    });

    try {
      await management.handleBackupImport({ currentTarget: { files: [file], value: 'demi-backup.json' } });
      expect(setPendingBackupConfirm).toHaveBeenCalledTimes(1);
      const pending = setPendingBackupConfirm.mock.calls[0][0];
      expect(pending.kind).toBe('full-backup');
      expect(pending.signature).toBeUndefined();

      const firstConfirm = management.confirmPendingBackup();
      const secondConfirm = management.confirmPendingBackup();
      expect(await secondConfirm).toBe(false);

      await vi.waitFor(() => {
        expect(refreshAfterFullRestore).toHaveBeenCalledTimes(1);
      });
      // Pending confirm must already be cleared before refreshAfterFullRestore settles
      expect(setPendingBackupConfirm).toHaveBeenLastCalledWith(null);
      expect(setKnowledgeSnapshot).toHaveBeenCalledWith(
        expect.objectContaining({
          data: expect.objectContaining({ qaData: expect.arrayContaining([]) }),
          signature: expect.stringContaining(''),
        }),
      );

      releaseRefresh?.();
      expect(await firstConfirm).toBe(false);
      expect(appendBotReply).toHaveBeenCalledWith(
        expect.stringContaining('Backup đã được khôi phục nhưng không làm mới được giao diện'),
      );
    } finally {
      await deleteKnowledgeDatabase();
      window.localStorage.clear();
    }
  });

  it('fences stale loadLLM completions behind removeLLM and disposes replacement search workers on unmount', async () => {
    class RuntimeMockWorker {
      static instances: RuntimeMockWorker[] = [];
      url: string;
      options: Record<string, unknown>;
      listeners: Map<string, WorkerEventListener[]>;
      messages: WorkerMessage[];
      terminated: boolean;
      constructor(url: string, options: Record<string, unknown>) {
        this.url = String(url);
        this.options = options;
        this.listeners = new Map();
        this.messages = [];
        this.terminated = false;
        RuntimeMockWorker.instances.push(this);
      }
      addEventListener(type: string, cb: WorkerEventListener) {
        const list = this.listeners.get(type) || [];
        list.push(cb);
        this.listeners.set(type, list);
      }
      postMessage(msg: WorkerMessage) {
        this.messages.push(msg);
      }
      emit(type: string, data: WorkerMessage) {
        for (const cb of this.listeners.get(type) || []) {
          cb({ data, message: data?.message });
        }
      }
      terminate() {
        this.terminated = true;
      }
    }

    vi.stubGlobal('Worker', RuntimeMockWorker);
    let runtimeRef: ReturnType<typeof useModelRuntime> | null = null;
    const externalSearchRef: { current: StubSearchClient | null } = { current: null };

    function RuntimeHarness() {
      const searchClientRef = useRef<StubSearchClient | null>(externalSearchRef.current);
      externalSearchRef.current = searchClientRef.current;
      const runtime = useModelRuntime({ searchClientRef });
      runtimeRef = runtime;
      return (
        <div>
          <span data-testid="llm-status">{runtime.llmState.status}</span>
          <span data-testid="emb-status">{runtime.embeddingState.status}</span>
        </div>
      );
    }

    const { unmount } = render(<RuntimeHarness />);
    // Seed search client and trigger removeEmbeddingModel + replacement worker
    const initialSearchClient = createKnowledgeSearchClient();
    externalSearchRef.current = initialSearchClient;

    // 1. Start loadLLM(), then invoke removeLLM() mid-flight: load completion must be ignored
    let loadPromise: Promise<unknown> | null = null;
    await act(async () => {
      loadPromise = runtimeRef!.loadLLM();
      await Promise.resolve();
    });
    expect(screen.getByTestId('llm-status').textContent).toBe('loading');

    const llmWorker = RuntimeMockWorker.instances.find((w) => w.url.includes('llm.worker'))!;
    const loadReq = llmWorker.messages[0];

    let removePromise: Promise<unknown> | null = null;
    await act(async () => {
      removePromise = runtimeRef!.removeLLM();
      await Promise.resolve();
    });
    expect(screen.getByTestId('llm-status').textContent).toBe('removing');

    // Late loaded event from superseded load request must NOT overwrite 'removing'
    await act(async () => {
      llmWorker.emit('message', {
        requestId: loadReq.requestId,
        type: 'loaded',
        modelId: DEFAULT_LLM_MODEL.id,
        device: 'wasm',
        dtype: 'q4',
      });
      await loadPromise;
    });
    expect(screen.getByTestId('llm-status').textContent).toBe('removing');

    // Finish unload + remove-cache on the newer removeLLM operation
    const unloadReq = llmWorker.messages.find((m) => m.type === 'unload')!;
    await act(async () => {
      llmWorker.emit('message', { requestId: unloadReq.requestId, type: 'unloaded' });
      await Promise.resolve();
    });
    const nextLlmWorker = RuntimeMockWorker.instances.filter((w) => w.url.includes('llm.worker')).at(-1)!;
    const cacheReq = nextLlmWorker.messages.find((m) => m.type === 'remove-cache')!;
    await act(async () => {
      nextLlmWorker.emit('message', { requestId: cacheReq.requestId, type: 'cache-removed' });
      await removePromise;
    });
    expect(screen.getByTestId('llm-status').textContent).toBe('not-loaded');

    // 2. Verify unmount terminates all created workers without leak
    unmount();
    expect(RuntimeMockWorker.instances.every((w) => w.terminated || w === (initialSearchClient as unknown))).toBe(true);
    initialSearchClient.dispose();
  });

  it('guards LearningManager mutations against concurrent double-clicks and surfaces version restore errors', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    let rejectRestore!: (value?: unknown) => void;
    const onRestoreVersion = vi.fn(
      () => new Promise((_, reject) => {
        rejectRestore = () => reject(new Error('Không ghi được phiên bản khôi phục'));
      }),
    );
    const onLoadVersions = vi.fn().mockResolvedValue([
      {
        versionId: 'v-active',
        status: 'active',
        createdAt: '2026-02-01T00:00:00.000Z',
        content: { question: 'Câu hỏi phiên bản?', answer: 'Bản mới' },
      },
      {
        versionId: 'v-old',
        status: 'archived',
        createdAt: '2026-01-01T00:00:00.000Z',
        content: { question: 'Câu hỏi phiên bản?', answer: 'Bản cũ' },
      },
    ]);
    const onDelete = vi.fn();

    renderLearningManager({
      learned: [{
        id: 'ver-rec-1',
        question: 'Câu hỏi phiên bản?',
        answer: 'Bản mới',
        keywords: ['phiên bản'],
        status: 'approved',
      }],
      onLoadVersions,
      onRestoreVersion,
      onDelete,
    });

    fireEvent.click(screen.getByRole('button', { name: 'Lịch sử phiên bản' }));
    const restoreBtn = await screen.findByRole('button', { name: 'Khôi phục phiên bản này' });

    // Trigger restore, then double-click restore & delete while first mutation is in-flight
    fireEvent.click(restoreBtn);
    fireEvent.click(restoreBtn);
    fireEvent.click(screen.getByRole('button', { name: 'Xóa: Câu hỏi phiên bản?' }));

    expect(onRestoreVersion).toHaveBeenCalledTimes(1);
    expect(onDelete).not.toHaveBeenCalled();

    await act(async () => {
      rejectRestore?.();
      await Promise.resolve();
    });

    expect(screen.getByRole('alert').textContent).toContain('Không ghi được phiên bản khôi phục');
  });
});





// Rust WASM adapter contract tests are kept with the UI/Vitest suite.

afterEach(() => installWasmTextNormalizer(null));

describe('WASM text-normalization adapter', () => {
  it('uses Rust exports after successful initialization', () => {
    installWasmTextNormalizer({
      normalizeText: (value) => `rust:${value}`,
      normalizeSearchText: (value) => `rust-search:${value}`,
    });

    expect(normalizeText('Demi!')).toBe('rust:Demi!');
    expect(normalizeSearchText('Demi!')).toBe('rust-search:Demi!');
  });

  it('uses Rust candidate ranking when the WASM export is installed', () => {
    const records = [
      { id: 'first', status: 'approved', source: 'bundled' },
      { id: 'second', status: 'approved', source: 'learned' },
    ];
    installWasmTextNormalizer({
      normalizeText: (value) => value,
      normalizeSearchText: (value) => value,
      rankLexicalCandidates: () => '[1,0]',
    });

    expect(rankLexicalCandidates(records, {
      queryTokens: ['hello'],
      normalizedQuery: 'hello',
      maxCandidates: 2,
    })).toEqual([records[1], records[0]]);
  });

  it('falls back to JavaScript when the WASM ranker returns invalid indices', () => {
    const records = [
      {
        id: 'valid',
        status: 'approved',
        source: 'bundled',
        normalizedQuestion: 'hello',
        normalizedAliases: [],
        tokens: ['hello'],
      },
    ];
    installWasmTextNormalizer({
      normalizeText: (value) => value,
      normalizeSearchText: (value) => value,
      rankLexicalCandidates: () => '[999]',
    });

    expect(rankLexicalCandidates(records, {
      queryTokens: ['hello'],
      normalizedQuery: 'hello',
    })).toEqual(records);
  });

  it('retains the legacy JavaScript fallback when WASM is unavailable', () => {
    installWasmTextNormalizer(null);
    expect(normalizeText('  Xin, chào!  ')).toBe('xin chào');
    expect(normalizeSearchText('Xin chào')).toBe('xin chao');
  });
});


describe('Demi WASM module contract', () => {
  it('accepts the complete versioned API', () => {
    const module = {
      wasm_api_version: () => 'demi-wasm/0.1.0',
      normalize_text: (value: string) => value,
      normalize_search_text: (value: string) => value,
      lexical_jaccard: () => 1,
      rank_lexical_candidates: () => '[]',
    };

    expect(() => assertDemiWasmModule(module)).not.toThrow();
  });

  it('rejects an incomplete generated module', () => {
    expect(() => assertDemiWasmModule({ normalize_text: (value) => value })).toThrow(
      'Incompatible Demi WASM module',
    );
  });

});
