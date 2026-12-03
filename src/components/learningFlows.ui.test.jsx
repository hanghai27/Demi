import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import ChatInput from './ChatInput';
import MessageBubble from './MessageBubble';
import LearningManager from './LearningManager';
import App from '../App';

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
