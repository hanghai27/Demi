import { useEffect, useRef, useState } from 'react';
import {
  ArrowUpRight,
  BookOpen,
  Check,
  Copy,
  Download,
  Menu,
  Moon,
  MessageSquarePlus,
  PackageOpen,
  Plus,
  Send,
  ShieldCheck,
  Sparkles,
  Sun,
  Square,
  Trash2,
  Upload,
  User,
  X,
} from 'lucide-react';

export function ChatInput({
  onSendMessage,
  onStopGenerating,
  isStreaming,
  disabled,
  draft,
  onDraftChange,
}) {
  const [inputState, setInputState] = useState(() => ({
    draft,
    value: typeof draft === 'string' ? draft : '',
  }));
  const inputValue =
    typeof draft === 'string' && draft !== inputState.draft
      ? draft
      : inputState.value;
  const trimmedInput = inputValue.trim();
  const canSubmit = trimmedInput.length > 0 && !disabled && !isStreaming;

  const handleSubmit = (event) => {
    event.preventDefault();
    if (!canSubmit) return;
    onSendMessage(trimmedInput);
    setInputState({ draft, value: '' });
    onDraftChange?.('');
  };

  return (
    <div className="demi-composer-shell border-t border-[var(--border)] bg-[var(--surface-panel)] px-3 py-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] sm:px-6 sm:py-4">
      <form
        onSubmit={handleSubmit}
        className="demi-composer mx-auto flex max-w-3xl items-center gap-2.5 rounded-full border border-[var(--border-strong)] bg-[var(--surface-raised)] p-1.5 pl-4 shadow-xs transition-colors focus-within:border-[var(--accent)] focus-within:bg-[var(--surface-panel)] focus-within:ring-2 focus-within:ring-[var(--accent)]/15"
      >
        <label htmlFor="chat-message-input" className="sr-only">
          Nhập câu hỏi cho trợ lý AI Demi
        </label>
        <input
          id="chat-message-input"
          type="text"
          value={inputValue}
          onChange={(event) => {
            setInputState({ draft, value: event.target.value });
            onDraftChange?.(event.target.value);
          }}
          placeholder="Đặt câu hỏi hoặc gõ /help để xem lệnh..."
          autoComplete="off"
          className="h-10 min-w-0 flex-1 bg-transparent text-base text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none sm:text-sm"
        />
        {isStreaming ? (
          <button
            type="button"
            onClick={onStopGenerating}
            aria-label="Dừng phản hồi"
            className="inline-flex h-11 shrink-0 items-center justify-center gap-1.5 rounded-full bg-[var(--danger-soft)] px-4 text-sm font-semibold text-[var(--danger)] transition-colors duration-150 hover:bg-[var(--danger-border)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)] sm:px-5"
          >
            <Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
            <span className="hidden sm:inline">Dừng</span>
          </button>
        ) : (
          <button
            type="submit"
            disabled={!canSubmit}
            aria-label="Gửi tin nhắn"
            className="inline-flex h-11 shrink-0 items-center justify-center gap-1.5 rounded-full bg-[var(--accent-strong)] px-4 text-sm font-semibold text-white transition-colors duration-150 hover:bg-[var(--accent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:bg-[var(--surface-hover)] disabled:text-[var(--text-muted)] sm:px-5"
          >
            <span className="hidden sm:inline">Gửi</span>
            <Send className="h-4 w-4" aria-hidden="true" />
          </button>
        )}
      </form>
    </div>
  );
}

export function ChatSidebar({
  onSelectQuestion,
  suggestedQuestions,
  onNewChat,
  disabled,
  mobileOpen,
  onCloseMobile,
}) {
  const handlePickQuestion = (question) => {
    onCloseMobile();
    onSelectQuestion(question);
  };
  const handleReset = () => {
    onCloseMobile();
    onNewChat();
  };
  const mobileDialogRef = useRef(null);

  useEffect(() => {
    if (!mobileOpen) return undefined;
    const previousFocus = document.activeElement;
    const dialog = mobileDialogRef.current;
    dialog?.querySelector('button')?.focus();

    const handleDialogKeyDown = (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onCloseMobile();
        return;
      }
      if (event.key !== 'Tab' || !dialog) return;
      const focusable = [...dialog.querySelectorAll(
        'button:not([disabled]), a[href], input:not([disabled]), [tabindex]:not([tabindex="-1"])'
      )];
      if (!focusable.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      const activeElement = document.activeElement;
      if (event.shiftKey && (activeElement === first || event.target === first)) {
        event.preventDefault();
        last.focus({ preventScroll: true });
      } else if (!event.shiftKey && (activeElement === last || event.target === last)) {
        event.preventDefault();
        first.focus({ preventScroll: true });
      } else if (!dialog.contains(activeElement)) {
        // Recover focus if browser chrome or an external control moved it outside.
        event.preventDefault();
        (event.shiftKey ? last : first).focus({ preventScroll: true });
      }
    };

    document.addEventListener('keydown', handleDialogKeyDown, true);
    return () => {
      document.removeEventListener('keydown', handleDialogKeyDown, true);
      if (previousFocus instanceof HTMLElement && previousFocus.isConnected) {
        previousFocus.focus();
      }
    };
  }, [mobileOpen, onCloseMobile]);

  const sidebarContent = (
    <div className="demi-sidebar-content flex h-full flex-col bg-[var(--surface-raised)] text-[var(--text-primary)]">
      <div className="border-b border-white/10 p-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <span aria-hidden="true" className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[var(--warning-soft)] text-[var(--text-primary)]">
              <Sparkles className="h-5 w-5" />
            </span>
            <div>
              <div className="font-display text-base font-bold tracking-tight text-white">Demi AI</div>
              <div className="text-[11px] text-[var(--text-secondary)]">Trợ lý AI đa lĩnh vực</div>
            </div>
          </div>
          <button type="button" onClick={onCloseMobile} aria-label="Đóng thanh bên" className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-panel)]/10 hover:text-[var(--text-primary)] lg:hidden">
            <X className="h-4 w-4" />
          </button>
        </div>
        <button type="button" onClick={handleReset} className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-[var(--warning-soft)] px-3.5 py-2.5 text-sm font-bold text-[var(--text-primary)] transition-colors hover:bg-[var(--warning)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--warning)]">
          <Plus className="h-4 w-4" aria-hidden="true" />
          <span>Cuộc trò chuyện mới</span>
        </button>
      </div>
      <div className="flex-1 overflow-y-auto p-3.5">
        <p className="px-2 text-xs font-semibold text-[var(--text-muted)]">Chủ đề gợi ý</p>
        <div className="mt-2.5 space-y-1.5">
          {suggestedQuestions.map((item) => (
            <button key={item.id} type="button" disabled={disabled} onClick={() => handlePickQuestion(item.question)} className="group flex w-full items-start gap-2.5 rounded-xl px-3 py-2.5 text-left transition-colors hover:bg-[var(--surface-panel)]/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--warning)] disabled:cursor-not-allowed disabled:opacity-50">
              <MessageSquarePlus className="mt-0.5 h-4 w-4 shrink-0 text-[var(--warning)]/80 transition-colors group-hover:text-[var(--warning)]" aria-hidden="true" />
              <div className="min-w-0">
                <div className="text-[11px] font-medium text-[var(--text-muted)]">{item.topic}</div>
                <div className="mt-0.5 text-sm leading-snug font-medium text-[var(--text-primary)] group-hover:text-[var(--text-primary)]">{item.question}</div>
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
  return (
    <>
      <aside aria-label="Thanh điều hướng trợ lý AI" className="demi-sidebar hidden w-72 shrink-0 lg:block xl:w-80">{sidebarContent}</aside>
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden" role="dialog" aria-modal="true" aria-label="Menu gợi ý câu hỏi">
          <button
            type="button"
            aria-label="Đóng menu chủ đề"
            tabIndex={-1}
            className="fixed inset-0 cursor-default bg-slate-950/65 backdrop-blur-sm"
            onClick={onCloseMobile}
          />
          <div
            ref={mobileDialogRef}
            className="relative z-10 h-full w-80 max-w-[86vw] shadow-2xl"
          >
            {sidebarContent}
          </div>
        </div>
      )}
    </>
  );
}

export function MessageBubble({ message, onTeachQuestion }) {
  const isUser = message.sender === 'user';
  const [copied, setCopied] = useState(false);
  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Bỏ qua nếu trình duyệt chặn quyền clipboard
    }
  };

  return (
    <div data-sender={message.sender} data-streaming={message.isStreaming ? 'true' : 'false'} className={`flex items-end gap-2.5 ${isUser ? 'justify-end' : 'justify-start'}`}>
      {!isUser && <div aria-hidden="true" className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[var(--surface-raised)] text-[var(--warning)] shadow-xs"><ShieldCheck className="h-4 w-4" /></div>}
      <div className={`flex min-w-0 max-w-[84%] flex-col sm:max-w-[76%] ${isUser ? 'items-end' : 'items-start'}`}>
        <div className={`demi-message-bubble break-words rounded-2xl px-4 py-3 text-sm leading-relaxed whitespace-pre-line shadow-xs ${isUser ? 'demi-message-user rounded-br-sm bg-[var(--accent-strong)] text-white' : 'demi-message-assistant rounded-bl-sm border border-[var(--border)] bg-[var(--surface-panel)] text-[var(--text-primary)]'}`}>
          <span>{message.text}</span>
          {!isUser && message.knowledgeOrigin === 'user_learning' && !message.isStreaming && <span className="mt-2 block text-[10px] font-semibold uppercase tracking-wide text-[var(--warning)]">Kiến thức người dùng cung cấp</span>}
          {!isUser && message.unknownQuestion && !message.isStreaming && <button type="button" onClick={() => onTeachQuestion?.(message.unknownQuestion)} className="mt-3 block rounded-lg border border-[var(--warning-border)] bg-[var(--warning-soft)] px-3 py-2 text-xs font-semibold text-[var(--warning)] hover:bg-[var(--warning-soft)]">Dạy bot câu này</button>}
          {!isUser && message.isStreaming && <span aria-hidden="true" className="typing-caret ml-0.5 inline-block h-4 w-1.5 translate-y-0.5 rounded-xs bg-[var(--accent-strong)]" />}
        </div>
        <div className="mt-1.5 flex items-center gap-3 px-1">
          <span className="font-mono-num text-[11px] text-[var(--text-muted)]">{isUser ? 'Bạn' : 'Demi AI'} · {message.time}</span>
          {!isUser && !message.isStreaming && message.text.length > 0 && (
            <button type="button" onClick={handleCopy} aria-label="Sao chép câu trả lời" className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-[var(--text-muted)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]">
              {copied ? <><Check className="h-3 w-3 text-[var(--success)]" aria-hidden="true" /><span className="text-[var(--success)]">Đã chép</span></> : <><Copy className="h-3 w-3" aria-hidden="true" /><span>Sao chép</span></>}
            </button>
          )}
        </div>
      </div>
      {isUser && <div aria-hidden="true" className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[var(--warning-soft)] text-[var(--text-primary)] shadow-xs"><User className="h-4 w-4" /></div>}
    </div>
  );
}

function HeaderActionButton({
  ariaLabel,
  icon: Icon,
  label,
  onClick,
  disabled = false,
  variant = 'default',
}) {
  const classes = variant === 'destructive'
    ? 'inline-flex h-11 w-11 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg border border-[var(--border)] bg-[var(--surface-raised)] text-xs font-semibold text-[var(--text-secondary)] transition-colors hover:border-[var(--danger-border)] hover:bg-[var(--danger-soft)] hover:text-[var(--danger)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-rose-600 disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:border-[var(--border)] disabled:hover:bg-[var(--surface-raised)] disabled:hover:text-[var(--text-secondary)] sm:w-auto sm:px-2.5 lg:px-3'
    : 'inline-flex h-11 w-11 shrink-0 items-center justify-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface-panel)] text-xs font-semibold text-[var(--text-secondary)] transition-colors hover:border-[var(--accent)] hover:bg-[var(--accent-soft)] hover:text-[var(--accent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-50 sm:w-auto sm:px-2.5 lg:px-3';

  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-label={ariaLabel}
      className={classes}
    >
      <Icon className="h-3.5 w-3.5" aria-hidden="true" />
      <span className="hidden sm:inline">{label}</span>
    </button>
  );
}

export default function ChatWindow({
  messages,
  onTeachQuestion,
  inputDraft,
  onInputDraftChange,
  suggestedQuestions,
  isTyping,
  isStreaming,
  onSendMessage,
  onStopGenerating,
  onClearHistory,
  onOpenMobileSidebar,
  onImportKnowledge,
  onImportKnowledgePack,
  onExportKnowledge,
  onOpenLearningManager,
  knowledgeActionsDisabled,
  isDataLoading,
  dataLoadError,
  dataLoadingStatus,
  onRetryDataLoad,
  theme = 'dark',
  onToggleTheme,
}) {
  const scrollContainerRef = useRef(null);

  useEffect(() => {
    const container = scrollContainerRef.current;
    if (!container) {
      return;
    }
    container.scrollTo({
      top: container.scrollHeight,
      behavior: isStreaming ? 'auto' : 'smooth',
    });
  }, [messages, isTyping, isStreaming]);

  const starterCards = suggestedQuestions.slice(0, 4);
  const hasHistory = messages.length > 0 || isTyping || isStreaming;

  return (
    <main className="demi-main flex min-h-0 min-w-0 flex-1 flex-col bg-[var(--surface)]">
      {/* Header gọn tập trung vào Trợ lý AI */}
      <header className="demi-topbar flex shrink-0 flex-col gap-2 border-b border-[var(--border)] bg-[var(--surface-panel)] px-3 py-2 sm:px-4 xl:h-14 xl:flex-row xl:items-center xl:justify-between xl:gap-3 xl:px-6 xl:py-0">
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            onClick={onOpenMobileSidebar}
            aria-label="Mở danh sách chủ đề gợi ý"
            className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-[var(--border)] text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] lg:hidden"
          >
            <Menu className="h-4 w-4" />
          </button>

          <h1 className="font-display truncate text-sm font-bold tracking-tight text-[var(--text-primary)] sm:text-base">
            Trợ lý AI đa lĩnh vực - Demi
          </h1>
        </div>

        <div className="flex w-full shrink-0 items-center justify-between gap-1 sm:w-auto sm:justify-end sm:gap-1.5">
          <HeaderActionButton
            ariaLabel={theme === 'dark' ? 'Chuyển sang chế độ sáng' : 'Chuyển sang chế độ tối'}
            icon={theme === 'dark' ? Sun : Moon}
            label={theme === 'dark' ? 'Sáng' : 'Tối'}
            onClick={onToggleTheme}
          />
          <HeaderActionButton
            ariaLabel="Import dữ liệu JSON"
            icon={Upload}
            label="Import"
            onClick={onImportKnowledge}
            disabled={knowledgeActionsDisabled}
          />
          {onImportKnowledgePack && (
            <HeaderActionButton
              ariaLabel="Cài gói kiến thức"
              icon={PackageOpen}
              label="Gói kiến thức"
              onClick={onImportKnowledgePack}
              disabled={knowledgeActionsDisabled}
            />
          )}
          <HeaderActionButton
            ariaLabel="Quản lý kiến thức đã học"
            icon={BookOpen}
            label="Học tập"
            onClick={onOpenLearningManager}
          />
          <HeaderActionButton
            ariaLabel="Export dữ liệu JSON"
            icon={Download}
            label="Export"
            onClick={onExportKnowledge}
            disabled={knowledgeActionsDisabled}
          />
          <HeaderActionButton
            ariaLabel="Xóa hội thoại"
            icon={Trash2}
            label="Xóa hội thoại"
            onClick={onClearHistory}
            disabled={!hasHistory}
            variant="destructive"
          />
        </div>
      </header>

      {dataLoadError && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--warning-border)] bg-[var(--warning-soft)] px-4 py-2 text-xs text-[var(--warning)] sm:px-6"
        >
          <p>
            Không khởi tạo được dữ liệu cục bộ ({dataLoadError}). Đang dùng kho kiến thức
            được đóng gói trong ứng dụng.
          </p>
          <button
            type="button"
            onClick={onRetryDataLoad}
            className="rounded border border-[var(--warning-border)] px-2 py-1 font-semibold hover:bg-[var(--warning-soft)]"
          >
            Thử lại
          </button>
        </div>
      )}

      {isDataLoading && (
        <p
          role="status"
          className="border-b border-[var(--border)] bg-[var(--surface-panel)] px-4 py-2 text-xs text-[var(--text-secondary)] sm:px-6"
        >
          {dataLoadingStatus || 'Đang khởi tạo kho kiến thức cục bộ...'}
        </p>
      )}

      {/* Vùng hiển thị hội thoại hoặc màn hình chào AI */}
      <div
        ref={scrollContainerRef}
        data-testid="chat-messages-area"
        className="chat-scroll min-h-0 flex-1 overflow-y-auto px-3 py-4 sm:px-6 sm:py-6"
      >
        {messages.length === 0 ? (
          <div className="demi-welcome mx-auto flex min-h-full max-w-2xl flex-col items-center justify-center py-6 text-center sm:py-8">
            <div
              aria-hidden="true"
              className="demi-orb flex h-14 w-14 items-center justify-center rounded-2xl bg-[var(--surface-raised)] text-[var(--warning)] shadow-lg shadow-slate-900/10"
            >
              <ShieldCheck className="h-7 w-7" />
            </div>

            <p className="mt-5 text-xs font-bold uppercase tracking-[0.16em] text-[var(--accent)]">
              Trợ lý AI đa lĩnh vực
            </p>
            <h2 className="font-display mt-2 text-2xl font-bold tracking-tight text-[var(--text-primary)] sm:text-3xl [text-wrap:balance]">
              Bạn muốn bắt đầu từ đâu?
            </h2>
            <p className="mt-2.5 max-w-lg text-sm leading-relaxed text-[var(--text-secondary)]">
              Đặt câu hỏi, khám phá một ý tưởng hoặc nhờ Demi hỗ trợ công việc bạn đang làm. Chọn gợi ý bên dưới hoặc nhập yêu cầu của riêng bạn.
            </p>

            <div className="mt-6 grid w-full grid-cols-1 gap-3 text-left sm:mt-8 sm:grid-cols-2">
              {starterCards.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  disabled={isTyping || isStreaming || isDataLoading}
                  onClick={() => onSendMessage(item.question)}
                  className="demi-prompt-card group flex min-h-20 items-start justify-between gap-3 rounded-2xl border border-[var(--border)] bg-[var(--surface-panel)] p-4 shadow-xs transition-all duration-150 hover:-translate-y-0.5 hover:border-[var(--accent)] hover:shadow-md focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <div>
                    <div className="text-xs font-semibold text-[var(--warning)]">
                      {item.topic}
                    </div>
                    <div className="mt-1 text-sm font-semibold text-[var(--text-primary)]">
                      {item.question}
                    </div>
                  </div>
                  <ArrowUpRight
                    className="mt-0.5 h-4 w-4 shrink-0 text-[var(--text-muted)] transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-[var(--accent)]"
                    aria-hidden="true"
                  />
                </button>
              ))}
            </div>
            <p className="mt-5 text-xs text-[var(--text-muted)]">
              Gõ <kbd className="rounded border border-[var(--border-strong)] bg-[var(--surface-panel)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]">/help</kbd> để xem lệnh. Hội thoại và kiến thức được lưu trên thiết bị này.
            </p>
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-5">
            {messages.map((message) => (
              <MessageBubble key={message.id} message={message} onTeachQuestion={onTeachQuestion} />
            ))}

            {isTyping && (
              <div
                role="status"
                aria-live="polite"
                data-testid="typing-indicator"
                className="flex items-end gap-2.5"
              >
                <div
                  aria-hidden="true"
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[var(--surface-raised)] text-[var(--warning)] shadow-xs"
                >
                  <ShieldCheck className="h-4 w-4" />
                </div>
                <div className="flex items-center gap-2.5 rounded-2xl rounded-bl-sm border border-[var(--border)] bg-[var(--surface-panel)] px-4 py-2.5 text-xs font-medium text-[var(--text-secondary)] shadow-xs">
                  <span className="flex items-center gap-1" aria-hidden="true">
                    <span className="typing-dot h-1.5 w-1.5 rounded-full bg-[var(--accent-strong)]" />
                    <span className="typing-dot h-1.5 w-1.5 rounded-full bg-[var(--accent-strong)]" />
                    <span className="typing-dot h-1.5 w-1.5 rounded-full bg-[var(--accent-strong)]" />
                  </span>
                  <span>Bot đang gõ...</span>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      <ChatInput
        onSendMessage={onSendMessage}
        draft={inputDraft}
        onDraftChange={onInputDraftChange}
        onStopGenerating={onStopGenerating}
        isStreaming={isStreaming}
        disabled={isTyping || isDataLoading}
      />
    </main>
  );
}
