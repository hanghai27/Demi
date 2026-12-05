import { memo, useEffect, useId, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  BookOpen,
  Check,
  ChevronDown,
  Code2,
  Copy,
  Cpu,
  Database,
  Download,
  HelpCircle,
  Lightbulb,
  Loader2,
  Menu,
  MessageSquare,
  Moon,
  MoreHorizontal,
  PackageOpen,
  Plus,
  Send,
  Sparkles,
  Square,
  Sun,
  Trash2,
  Upload,
  User,
  X,
} from 'lucide-react';

function DemiBrandMark({ size = 32 }) {
  const gradId = useId();
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      aria-hidden="true"
      className="shrink-0"
    >
      <defs>
        <linearGradient id={gradId} x1="4" y1="4" x2="36" y2="36" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#93C5FD" />
          <stop offset="50%" stopColor="#3B82F6" />
          <stop offset="100%" stopColor="#0EA5E9" />
        </linearGradient>
      </defs>
      <rect width="40" height="40" rx="12" fill={`url(#${gradId})`} fillOpacity="0.18" />
      <rect x="0.75" y="0.75" width="38.5" height="38.5" rx="11.25" stroke={`url(#${gradId})`} strokeOpacity="0.6" strokeWidth="1.5" />
      <path
        d="M20 8.5L29.5 14V26L20 31.5L10.5 26V14L20 8.5Z"
        stroke={`url(#${gradId})`}
        strokeWidth="2.2"
        strokeLinejoin="round"
      />
      <circle cx="20" cy="20" r="4.2" fill={`url(#${gradId})`} />
    </svg>
  );
}

function DemiOrbHero() {
  const coreId = useId();
  const swirlId = useId();
  const accentId = useId();
  const rimId = useId();
  return (
    <div aria-hidden="true" className="demi-orb-halo">
      <div className="demi-orb-ring flex h-18 w-18 items-center justify-center rounded-full">
        <svg width="72" height="72" viewBox="0 0 72 72" fill="none">
          <defs>
            <radialGradient id={coreId} cx="34%" cy="26%" r="72%">
              <stop offset="0%" stopColor="#E0F2FE" />
              <stop offset="24%" stopColor="#60A5FA" />
              <stop offset="60%" stopColor="#1D4ED8" />
              <stop offset="100%" stopColor="#07122B" />
            </radialGradient>
            <linearGradient id={swirlId} x1="12" y1="60" x2="60" y2="12" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#38BDF8" stopOpacity="0.88" />
              <stop offset="50%" stopColor="#93C5FD" stopOpacity="0.92" />
              <stop offset="100%" stopColor="#2563EB" stopOpacity="0.45" />
            </linearGradient>
            <linearGradient id={accentId} x1="16" y1="14" x2="56" y2="58" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#BAE6FD" stopOpacity="0.85" />
              <stop offset="100%" stopColor="#0284C7" stopOpacity="0.15" />
            </linearGradient>
            <radialGradient id={rimId} cx="50%" cy="50%" r="50%">
              <stop offset="72%" stopColor="#60A5FA" stopOpacity="0" />
              <stop offset="100%" stopColor="#BAE6FD" stopOpacity="0.55" />
            </radialGradient>
          </defs>
          <circle cx="36" cy="36" r="35" fill={`url(#${coreId})`} />
          <ellipse
            cx="36"
            cy="36"
            rx="27"
            ry="12"
            transform="rotate(-24 36 36)"
            stroke={`url(#${swirlId})`}
            strokeWidth="2.4"
            strokeOpacity="0.82"
          />
          <ellipse
            cx="36"
            cy="37"
            rx="22"
            ry="9.5"
            transform="rotate(28 36 37)"
            stroke={`url(#${accentId})`}
            strokeWidth="1.6"
            strokeOpacity="0.65"
          />
          <circle cx="36" cy="36" r="34.5" fill={`url(#${rimId})`} />
          <ellipse
            cx="27"
            cy="22"
            rx="11"
            ry="5.5"
            transform="rotate(-20 27 22)"
            fill="#FFFFFF"
            fillOpacity="0.28"
          />
        </svg>
      </div>
    </div>
  );
}

function StarterIcon({ id }) {
  if (id === 'sug-programming') return <Code2 className="h-4 w-4 text-[var(--accent-light)]" aria-hidden="true" />;
  if (id === 'sug-ideas') return <Lightbulb className="h-4 w-4 text-[var(--accent-alt)]" aria-hidden="true" />;
  return <BookOpen className="h-4 w-4 text-[var(--accent-light)]" aria-hidden="true" />;
}

function llmStatusSummary(llmStatus) {
  switch (llmStatus) {
    case 'loaded':
      return 'Qwen2.5 0.5B · Sẵn sàng';
    case 'generating':
      return 'Qwen2.5 0.5B · Đang trả lời';
    case 'loading':
      return 'Qwen2.5 0.5B · Đang nạp';
    case 'error':
      return 'Qwen2.5 0.5B · Lỗi nạp';
    default:
      return 'Qwen2.5 0.5B · Cục bộ';
  }
}

const COMPOSER_CHIP_CLASS =
  'inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-[var(--border)] bg-[var(--surface-raised)]/45 px-2.5 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-45';

const MENU_ITEM_CLASS =
  'flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-45';

export function ChatInput({
  onSendMessage,
  onStopGenerating,
  isStreaming,
  disabled,
  draft,
  onDraftChange,
  onImportKnowledge,
  onImportKnowledgePack,
  knowledgeActionsDisabled,
}) {
  const [inputState, setInputState] = useState(() => ({
    draft,
    value: typeof draft === 'string' ? draft : '',
  }));
  const inputRef = useRef(null);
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

  const handlePrefillLearn = () => {
    const nextDraft = '/learn ';
    setInputState({ draft, value: nextDraft });
    onDraftChange?.(nextDraft);
    inputRef.current?.focus();
  };

  return (
    <div className="shrink-0 px-3 pt-2 pb-[max(0.85rem,env(safe-area-inset-bottom))] sm:px-6 sm:pb-5">
      <form
        onSubmit={handleSubmit}
        className="demi-composer mx-auto flex max-w-3xl flex-col gap-3 rounded-[22px] border p-3.5 transition-all duration-150 focus-within:border-[var(--accent-border)] focus-within:ring-2 focus-within:ring-[var(--accent)]/20 sm:p-4"
      >
        <label htmlFor="chat-message-input" className="sr-only">
          Nhập câu hỏi cho trợ lý AI Demi
        </label>
        <input
          ref={inputRef}
          id="chat-message-input"
          name="chatMessage"
          type="text"
          value={inputValue}
          onChange={(event) => {
            setInputState({ draft, value: event.target.value });
            onDraftChange?.(event.target.value);
          }}
          placeholder="Đặt câu hỏi, nhập /learn để dạy kiến thức hoặc /help để xem lệnh..."
          autoComplete="off"
          className="h-10 w-full min-w-0 bg-transparent px-1 text-base text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none sm:text-sm"
        />

        <div className="flex items-end justify-between gap-2 pt-0.5 sm:items-center">
          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
            {onImportKnowledge && (
              <button
                type="button"
                onClick={onImportKnowledge}
                disabled={knowledgeActionsDisabled}
                className={COMPOSER_CHIP_CLASS}
              >
                <Upload className="h-3.5 w-3.5 text-[var(--accent-light)]" aria-hidden="true" />
                <span>Import JSON</span>
              </button>
            )}
            {onImportKnowledgePack && (
              <button
                type="button"
                onClick={onImportKnowledgePack}
                disabled={knowledgeActionsDisabled}
                className={COMPOSER_CHIP_CLASS}
              >
                <PackageOpen className="h-3.5 w-3.5 text-[var(--accent-alt)]" aria-hidden="true" />
                <span>Gói kiến thức</span>
              </button>
            )}
            {onDraftChange && (
              <button
                type="button"
                onClick={handlePrefillLearn}
                disabled={disabled || isStreaming}
                className={COMPOSER_CHIP_CLASS}
              >
                <Sparkles className="h-3.5 w-3.5 text-[var(--accent-light)]" aria-hidden="true" />
                <span>Dạy /learn</span>
              </button>
            )}
          </div>

          {isStreaming ? (
            <button
              type="button"
              onClick={onStopGenerating}
              aria-label="Dừng phản hồi"
              className="inline-flex h-9 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-xl border border-[var(--danger-border)] bg-[var(--danger-soft)] px-3.5 text-xs font-semibold text-[var(--danger)] transition-colors duration-150 hover:bg-[var(--danger)] hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)]"
            >
              <Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
              <span>Dừng</span>
            </button>
          ) : (
            <button
              type="submit"
              disabled={!canSubmit}
              aria-label="Gửi tin nhắn"
              className="demi-send-button inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-xl text-sm font-semibold transition-all duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] sm:w-auto sm:gap-1.5 sm:px-4"
            >
              <span className="hidden sm:inline">Gửi</span>
              <Send className="h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </div>
      </form>
    </div>
  );
}

export function ChatSidebar({
  onSelectQuestion,
  suggestedQuestions,
  onNewChat,
  onOpenLearningManager,
  learnedTotal = 0,
  originalCount = 0,
  reviewCount = 0,
  embeddingStatus = 'not-installed',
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
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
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
    <div className="demi-sidebar-content flex h-full flex-col">
      <div className="px-4 pt-4 pb-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2.5">
            <DemiBrandMark size={34} />
            <div className="min-w-0">
              <div className="font-display truncate text-sm font-bold tracking-tight text-[var(--text-primary)]">
                Demi AI
              </div>
              <div className="truncate text-[11px] text-[var(--text-muted)]">
                Trợ lý tri thức cục bộ
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Đóng thanh bên"
            className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-lg text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] lg:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <button
          type="button"
          onClick={handleReset}
          className="demi-new-chat-btn mt-4 flex h-10 w-full items-center justify-center gap-2 whitespace-nowrap rounded-xl px-3.5 text-sm font-semibold text-white transition-all duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
        >
          <Plus className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>Cuộc trò chuyện mới</span>
        </button>
      </div>

      <div className="chat-scroll flex-1 overflow-y-auto px-3 py-2">
        <div className="flex items-center gap-2 px-2.5 py-1.5 text-xs font-medium text-[var(--text-muted)]">
          <MessageSquare className="h-3.5 w-3.5 text-[var(--accent-light)]" aria-hidden="true" />
          <span>Chủ đề gợi ý</span>
        </div>
        <div className="mt-1 space-y-1">
          {suggestedQuestions.map((item) => (
            <button
              key={item.id}
              type="button"
              disabled={disabled}
              onClick={() => handlePickQuestion(item.question)}
              className="group flex w-full flex-col rounded-xl border border-transparent px-3 py-2 text-left transition-colors hover:border-[var(--border)] hover:bg-[var(--surface-hover)]/80 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <span className="truncate text-[13px] font-medium text-[var(--text-secondary)] transition-colors group-hover:text-[var(--text-primary)]">
                {item.question}
              </span>
              <span className="mt-0.5 text-[11px] text-[var(--text-muted)]">
                {item.topic}
              </span>
            </button>
          ))}
        </div>
      </div>

      <div className="border-t border-[var(--border)] p-3">
        <div className="space-y-0.5">
          {onOpenLearningManager && (
            <button
              type="button"
              onClick={() => {
                onCloseMobile();
                onOpenLearningManager();
              }}
              className="flex h-9 w-full items-center justify-between gap-2 rounded-lg px-2.5 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
            >
              <span className="flex items-center gap-2">
                <BookOpen className="h-3.5 w-3.5 text-[var(--accent-light)]" aria-hidden="true" />
                <span>Kho học tập &amp; mô hình</span>
              </span>
              {reviewCount > 0 && (
                <span className="font-mono-num text-[11px] font-semibold text-[var(--warning)]">
                  {reviewCount} rà soát
                </span>
              )}
            </button>
          )}
          <button
            type="button"
            disabled={disabled}
            onClick={() => handlePickQuestion('/help')}
            className="flex h-9 w-full items-center gap-2 rounded-lg px-2.5 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-50"
          >
            <HelpCircle className="h-3.5 w-3.5 text-[var(--text-muted)]" aria-hidden="true" />
            <span>Hướng dẫn lệnh (/help)</span>
          </button>
        </div>

        <div className="demi-sidebar-card mt-3 rounded-2xl border border-[var(--accent-border)] p-3.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
            <Database className="h-3.5 w-3.5 text-[var(--accent-alt)]" aria-hidden="true" />
            <span>Kho dữ liệu trên thiết bị</span>
          </div>
          <p className="font-mono-num mt-1.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
            {learnedTotal.toLocaleString('vi-VN')} đã học · {originalCount.toLocaleString('vi-VN')} kiến thức gốc
            {embeddingStatus === 'ready' ? ' · Vector sẵn sàng' : ''}
          </p>
          {onOpenLearningManager && (
            <button
              type="button"
              onClick={() => {
                onCloseMobile();
                onOpenLearningManager();
              }}
              className="mt-3 flex h-8 w-full items-center justify-center rounded-lg bg-[var(--accent-soft)] text-xs font-semibold text-[var(--accent-light)] transition-colors hover:bg-[var(--accent-strong)] hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
            >
              Mở quản lý tri thức
            </button>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <>
      <aside
        aria-label="Thanh điều hướng trợ lý AI"
        className="demi-sidebar hidden w-[272px] shrink-0 lg:block xl:w-[284px]"
      >
        {sidebarContent}
      </aside>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-50 flex lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Menu gợi ý câu hỏi"
        >
          <button
            type="button"
            aria-label="Đóng menu chủ đề"
            tabIndex={-1}
            className="fixed inset-0 cursor-default bg-black/70 backdrop-blur-xs"
            onClick={onCloseMobile}
          />
          <div
            ref={mobileDialogRef}
            className="relative z-10 h-full w-80 max-w-[86vw] border-r border-[var(--border)] shadow-2xl"
          >
            {sidebarContent}
          </div>
        </div>
      )}
    </>
  );
}

export const MessageBubble = memo(function MessageBubble({ message, onTeachQuestion }) {
  const isUser = message.sender === 'user';
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef(null);

  useEffect(() => () => {
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
  }, []);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.text);
      setCopied(true);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => setCopied(false), 1500);
    } catch {
      // Bỏ qua nếu trình duyệt chặn quyền clipboard
    }
  };

  return (
    <div
      data-sender={message.sender}
      data-streaming={message.isStreaming ? 'true' : 'false'}
      className={`demi-message-in flex items-end gap-3 ${isUser ? 'justify-end' : 'justify-start'}`}
    >
      {!isUser && (
        <div className="shrink-0">
          <DemiBrandMark size={30} />
        </div>
      )}
      <div className={`flex min-w-0 max-w-[85%] flex-col sm:max-w-[78%] ${isUser ? 'items-end' : 'items-start'}`}>
        <div
          className={`break-words rounded-2xl px-4 py-3 text-sm leading-[1.65] whitespace-pre-line ${
            isUser
              ? 'demi-message-user rounded-br-sm text-white'
              : 'demi-message-assistant rounded-bl-sm border text-[var(--text-primary)]'
          }`}
        >
          {!isUser && message.isStreaming && !message.text ? (
            <span className="inline-flex items-center gap-2 text-xs text-[var(--text-secondary)]">
              <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--accent-light)]" aria-hidden="true" />
              <span>Đang khởi tạo câu trả lời từ mô hình AI…</span>
            </span>
          ) : (
            <span>{message.text}</span>
          )}
          {!isUser && message.knowledgeOrigin === 'user_learning' && !message.isStreaming && (
            <span className="mt-2 block text-[11px] font-medium text-[var(--warning)]">
              Nguồn: Kiến thức người dùng dạy
            </span>
          )}
          {!isUser && message.unknownQuestion && !message.isStreaming && (
            <div className="mt-3">
              <button
                type="button"
                onClick={() => onTeachQuestion?.(message.unknownQuestion)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--warning-border)] bg-[var(--warning-soft)] px-3 py-1.5 text-xs font-semibold text-[var(--warning)] transition-colors hover:brightness-110 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
              >
                Dạy bot câu này
              </button>
            </div>
          )}
          {!isUser && message.isStreaming && message.text.length > 0 && (
            <span
              aria-hidden="true"
              className="typing-caret ml-0.5 inline-block h-4 w-1.5 translate-y-0.5 rounded-xs bg-[var(--accent-light)]"
            />
          )}
        </div>
        <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 px-1">
          <span className="font-mono-num text-[11px] text-[var(--text-muted)]">
            {isUser ? 'Bạn' : 'Demi AI'}
            {!isUser && message.aiMode === 'llm' ? ' · Qwen2.5 0.5B' : ''}
            {' · '}
            {message.time}
          </span>
          {!isUser && !message.isStreaming && message.text.length > 0 && (
            <button
              type="button"
              onClick={handleCopy}
              aria-label="Sao chép câu trả lời"
              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-[var(--text-muted)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
            >
              {copied ? (
                <>
                  <Check className="h-3 w-3 text-[var(--success)]" aria-hidden="true" />
                  <span className="text-[var(--success)]">Đã chép</span>
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3" aria-hidden="true" />
                  <span>Sao chép</span>
                </>
              )}
            </button>
          )}
        </div>
      </div>
      {isUser && (
        <div
          aria-hidden="true"
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-[var(--border-strong)] bg-[var(--surface-panel)] text-[var(--text-secondary)]"
        >
          <User className="h-4 w-4" />
        </div>
      )}
    </div>
  );
});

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
  llmStatus = 'not-loaded',
  reviewCount = 0,
  theme = 'dark',
  onToggleTheme,
}) {
  const scrollContainerRef = useRef(null);
  const actionsMenuRef = useRef(null);
  const [actionsMenuOpen, setActionsMenuOpen] = useState(false);

  const starterCards = suggestedQuestions.slice(0, 3);
  const hasHistory = messages.length > 0 || isTyping || isStreaming;

  useEffect(() => {
    if (!hasHistory) return;
    const container = scrollContainerRef.current;
    if (!container) return;
    container.scrollTo({
      top: container.scrollHeight,
      behavior: isStreaming ? 'auto' : 'smooth',
    });
  }, [hasHistory, messages, isTyping, isStreaming]);

  useEffect(() => {
    if (!actionsMenuOpen) return undefined;
    const handleOutsideClick = (event) => {
      if (actionsMenuRef.current && !actionsMenuRef.current.contains(event.target)) {
        setActionsMenuOpen(false);
      }
    };
    const handleEscape = (event) => {
      if (event.key === 'Escape') setActionsMenuOpen(false);
    };
    document.addEventListener('mousedown', handleOutsideClick);
    document.addEventListener('keydown', handleEscape);
    return () => {
      document.removeEventListener('mousedown', handleOutsideClick);
      document.removeEventListener('keydown', handleEscape);
    };
  }, [actionsMenuOpen]);

  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col lg:p-3 lg:pl-0">
      <main className="demi-main-frame flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden lg:rounded-[24px] lg:border lg:border-[var(--border-strong)]">
        <header className="demi-topbar flex h-14 shrink-0 items-center justify-between gap-2 border-b border-[var(--border)] px-3 sm:px-5">
          <div className="flex min-w-0 items-center gap-2.5">
            <button
              type="button"
              onClick={onOpenMobileSidebar}
              aria-label="Mở danh sách chủ đề gợi ý"
              className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-[var(--border)] bg-[var(--surface-panel)] text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>

            <h1 className="font-display truncate text-sm font-semibold tracking-tight text-[var(--text-primary)] sm:text-base">
              Trợ lý AI đa lĩnh vực - Demi
            </h1>

            <button
              type="button"
              onClick={onOpenLearningManager}
              className="hidden h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-[var(--border-strong)] bg-[var(--surface-panel)]/85 px-2.5 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:border-[var(--accent-border)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] md:inline-flex"
            >
              {llmStatus === 'loading' || llmStatus === 'generating' ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--accent-light)]" aria-hidden="true" />
              ) : llmStatus === 'error' ? (
                <AlertCircle className="h-3.5 w-3.5 text-[var(--danger)]" aria-hidden="true" />
              ) : (
                <Cpu className="h-3.5 w-3.5 text-[var(--accent-light)]" aria-hidden="true" />
              )}
              <span>{llmStatusSummary(llmStatus)}</span>
              <ChevronDown className="h-3 w-3 text-[var(--text-muted)]" aria-hidden="true" />
            </button>
          </div>

          <div className="flex shrink-0 items-center gap-1.5">
            <button
              type="button"
              onClick={onToggleTheme}
              aria-label={theme === 'dark' ? 'Chuyển sang chế độ sáng' : 'Chuyển sang chế độ tối'}
              className="inline-flex h-9 w-9 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg border border-[var(--border)] bg-[var(--surface-panel)]/85 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:border-[var(--accent-border)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] sm:w-auto sm:px-3"
            >
              {theme === 'dark' ? (
                <Sun className="h-3.5 w-3.5 text-[var(--accent-alt)]" aria-hidden="true" />
              ) : (
                <Moon className="h-3.5 w-3.5 text-[var(--accent)]" aria-hidden="true" />
              )}
              <span className="hidden sm:inline">{theme === 'dark' ? 'Sáng' : 'Tối'}</span>
            </button>

            <button
              type="button"
              onClick={onOpenLearningManager}
              aria-label="Quản lý kiến thức đã học"
              className="inline-flex h-9 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg border border-[var(--border)] bg-[var(--surface-panel)]/85 px-2.5 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:border-[var(--accent-border)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] sm:px-3"
            >
              <BookOpen className="h-3.5 w-3.5 text-[var(--accent-light)]" aria-hidden="true" />
              <span className="hidden sm:inline">Học tập</span>
              {reviewCount > 0 && (
                <span className="font-mono-num text-[11px] font-semibold text-[var(--warning)]">
                  · {reviewCount}
                </span>
              )}
            </button>

            <div className="relative" ref={actionsMenuRef}>
              <button
                type="button"
                onClick={() => setActionsMenuOpen((open) => !open)}
                aria-label="Thao tác dữ liệu và hội thoại"
                aria-expanded={actionsMenuOpen}
                aria-haspopup="menu"
                className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-[var(--border)] bg-[var(--surface-panel)]/85 text-[var(--text-secondary)] transition-colors hover:border-[var(--accent-border)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
              >
                <MoreHorizontal className="h-4 w-4" />
              </button>

              {actionsMenuOpen && (
                <div
                  role="menu"
                  aria-label="Tùy chọn dữ liệu và hội thoại"
                  className="absolute right-0 z-30 mt-2 w-56 rounded-xl border border-[var(--border-strong)] bg-[var(--surface-panel)] p-1.5 shadow-2xl"
                >
                  <button
                    type="button"
                    role="menuitem"
                    disabled={knowledgeActionsDisabled}
                    onClick={() => {
                      setActionsMenuOpen(false);
                      onImportKnowledge?.();
                    }}
                    className={MENU_ITEM_CLASS}
                  >
                    <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Import dữ liệu JSON</span>
                  </button>
                  {onImportKnowledgePack && (
                    <button
                      type="button"
                      role="menuitem"
                      disabled={knowledgeActionsDisabled}
                      onClick={() => {
                        setActionsMenuOpen(false);
                        onImportKnowledgePack();
                      }}
                      className={MENU_ITEM_CLASS}
                    >
                      <PackageOpen className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Cài gói kiến thức</span>
                    </button>
                  )}
                  <button
                    type="button"
                    role="menuitem"
                    disabled={knowledgeActionsDisabled}
                    onClick={() => {
                      setActionsMenuOpen(false);
                      onExportKnowledge?.();
                    }}
                    className={MENU_ITEM_CLASS}
                  >
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Export dữ liệu JSON</span>
                  </button>
                  <div className="my-1 border-t border-[var(--border)]" />
                  <button
                    type="button"
                    role="menuitem"
                    disabled={!hasHistory}
                    onClick={() => {
                      setActionsMenuOpen(false);
                      onClearHistory();
                    }}
                    className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs font-medium text-[var(--danger)] transition-colors hover:bg-[var(--danger-soft)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)] disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Xóa hội thoại</span>
                  </button>
                </div>
              )}
            </div>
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
              className="rounded-lg border border-[var(--warning-border)] px-2.5 py-1 font-semibold transition-colors hover:bg-[var(--warning-soft)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--warning)]"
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

        <div
          ref={scrollContainerRef}
          data-testid="chat-messages-area"
          className="chat-scroll min-h-0 flex-1 overflow-y-auto px-3 py-5 sm:px-6 sm:py-8"
        >
          {messages.length === 0 ? (
            <div className="demi-welcome-stage mx-auto flex min-h-full flex-col items-center justify-center text-center">
              <DemiOrbHero />

              <h2 className="font-display mt-7 text-[32px] font-bold tracking-tight text-[var(--text-primary)] sm:text-[42px] [text-wrap:balance]">
                Bạn muốn bắt đầu từ đâu?
              </h2>
              <p className="mt-3 max-w-lg text-sm leading-relaxed text-[var(--text-secondary)]">
                Tra cứu kho kiến thức cục bộ, dạy kiến thức mới bằng lệnh{' '}
                <code className="font-mono-num rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-xs text-[var(--accent-light)]">/learn</code>{' '}
                hoặc bật mô hình AI chạy trực tiếp trên trình duyệt.
              </p>

              <div className="mt-9 grid w-full max-w-3xl grid-cols-1 gap-3.5 text-left sm:grid-cols-3">
                {starterCards.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    disabled={isTyping || isStreaming || isDataLoading}
                    onClick={() => onSendMessage(item.question)}
                    className="demi-prompt-card group flex min-h-[132px] flex-col justify-between rounded-2xl border p-5 hover:-translate-y-0.5 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-2.5 text-xs font-semibold text-[var(--text-primary)]">
                        <span className="inline-flex h-7 w-7 items-center justify-center rounded-lg border border-[var(--accent-border)]/40 bg-[var(--accent-soft)]">
                          <StarterIcon id={item.id} />
                        </span>
                        <span>{item.topic}</span>
                      </span>
                      <ArrowRight
                        className="h-3.5 w-3.5 shrink-0 text-[var(--accent-light)] opacity-0 transition-all duration-150 group-hover:translate-x-0.5 group-hover:opacity-100"
                        aria-hidden="true"
                      />
                    </div>
                    <p className="mt-3.5 text-xs leading-relaxed text-[var(--text-secondary)]">
                      {item.question}
                    </p>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-6">
              {messages.map((message) => (
                <MessageBubble key={message.id} message={message} onTeachQuestion={onTeachQuestion} />
              ))}

              {isTyping && (
                <div
                  role="status"
                  aria-live="polite"
                  data-testid="typing-indicator"
                  className="flex items-end gap-3"
                >
                  <DemiBrandMark size={30} />
                  <div className="demi-message-assistant flex items-center gap-2.5 rounded-2xl rounded-bl-sm border px-4 py-2.5 text-xs font-medium text-[var(--text-secondary)]">
                    <span className="flex items-center gap-1" aria-hidden="true">
                      <span className="typing-dot h-1.5 w-1.5 rounded-full bg-[var(--accent-light)]" />
                      <span className="typing-dot h-1.5 w-1.5 rounded-full bg-[var(--accent-light)]" />
                      <span className="typing-dot h-1.5 w-1.5 rounded-full bg-[var(--accent-light)]" />
                    </span>
                    <span>Demi đang suy nghĩ...</span>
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
          onImportKnowledge={onImportKnowledge}
          onImportKnowledgePack={onImportKnowledgePack}
          knowledgeActionsDisabled={knowledgeActionsDisabled}
        />
      </main>
    </div>
  );
}
