import { useEffect, useRef } from 'react';
import {
  ArrowUpRight,
  BookOpen,
  Download,
  Menu,
  PackageOpen,
  ShieldCheck,
  Trash2,
  Upload,
} from 'lucide-react';
import MessageBubble from './MessageBubble';
import ChatInput from './ChatInput';

function HeaderActionButton({
  ariaLabel,
  icon: Icon,
  label,
  onClick,
  disabled = false,
  variant = 'default',
}) {
  const classes = variant === 'destructive'
    ? 'inline-flex h-10 w-10 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-slate-50 text-xs font-semibold text-slate-700 transition-colors hover:border-rose-200 hover:bg-rose-50 hover:text-rose-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-rose-600 disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:border-slate-200 disabled:hover:bg-slate-50 disabled:hover:text-slate-700 sm:w-auto sm:px-2.5 lg:px-3'
    : 'inline-flex h-10 w-10 shrink-0 items-center justify-center gap-1.5 rounded-lg border border-slate-200 bg-white text-xs font-semibold text-slate-700 transition-colors hover:border-[#1652A8] hover:bg-blue-50 hover:text-[#1652A8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1652A8] disabled:cursor-not-allowed disabled:opacity-50 sm:w-auto sm:px-2.5 lg:px-3';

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
    <main className="flex min-h-0 min-w-0 flex-1 flex-col bg-slate-100">
      {/* Header gọn tập trung vào Trợ lý AI */}
      <header className="flex shrink-0 flex-col gap-2 border-b border-slate-200 bg-white px-3 py-2 sm:px-4 xl:h-14 xl:flex-row xl:items-center xl:justify-between xl:gap-3 xl:px-6 xl:py-0">
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            onClick={onOpenMobileSidebar}
            aria-label="Mở danh sách chủ đề gợi ý"
            className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border border-slate-200 text-slate-700 transition-colors hover:bg-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1652A8] lg:hidden"
          >
            <Menu className="h-4 w-4" />
          </button>

          <h1 className="font-display truncate text-sm font-bold tracking-tight text-[#0B2545] sm:text-base">
            Trợ lý AI đa lĩnh vực - Demi
          </h1>
        </div>

        <div className="flex w-full shrink-0 items-center justify-between gap-1 sm:w-auto sm:justify-end sm:gap-1.5">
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
        <p
          role="alert"
          className="border-b border-amber-200 bg-amber-50 px-4 py-2 text-xs text-amber-900 sm:px-6"
        >
          Không tải được nguồn dữ liệu tùy chọn ({dataLoadError}). Đang dùng kho kiến thức
          được đóng gói trong ứng dụng.
        </p>
      )}

      {isDataLoading && (
        <p
          role="status"
          className="border-b border-slate-200 bg-white px-4 py-2 text-xs text-slate-600 sm:px-6"
        >
          Đang khởi tạo kho kiến thức cục bộ...
        </p>
      )}

      {/* Vùng hiển thị hội thoại hoặc màn hình chào AI */}
      <div
        ref={scrollContainerRef}
        data-testid="chat-messages-area"
        className="chat-scroll min-h-0 flex-1 overflow-y-auto px-3 py-4 sm:px-6 sm:py-6"
      >
        {messages.length === 0 ? (
          <div className="mx-auto flex min-h-full max-w-2xl flex-col items-center justify-center py-6 text-center sm:py-8">
            <div
              aria-hidden="true"
              className="flex h-14 w-14 items-center justify-center rounded-2xl bg-[#0B2545] text-amber-400 shadow-lg shadow-slate-900/10"
            >
              <ShieldCheck className="h-7 w-7" />
            </div>

            <p className="mt-5 text-xs font-bold uppercase tracking-[0.16em] text-[#1652A8]">
              Trợ lý AI đa lĩnh vực
            </p>
            <h2 className="font-display mt-2 text-2xl font-bold tracking-tight text-[#0B2545] sm:text-3xl [text-wrap:balance]">
              Bạn muốn bắt đầu từ đâu?
            </h2>
            <p className="mt-2.5 max-w-lg text-sm leading-relaxed text-slate-600">
              Đặt câu hỏi, khám phá một ý tưởng hoặc nhờ Demi hỗ trợ công việc bạn đang làm. Chọn gợi ý bên dưới hoặc nhập yêu cầu của riêng bạn.
            </p>

            <div className="mt-6 grid w-full grid-cols-1 gap-3 text-left sm:mt-8 sm:grid-cols-2">
              {starterCards.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  disabled={isTyping || isStreaming || isDataLoading}
                  onClick={() => onSendMessage(item.question)}
                  className="group flex min-h-20 items-start justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-xs transition-all duration-150 hover:-translate-y-0.5 hover:border-[#1652A8] hover:shadow-md focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1652A8] disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <div>
                    <div className="text-xs font-semibold text-amber-700">
                      {item.topic}
                    </div>
                    <div className="mt-1 text-sm font-semibold text-[#0B2545]">
                      {item.question}
                    </div>
                  </div>
                  <ArrowUpRight
                    className="mt-0.5 h-4 w-4 shrink-0 text-slate-400 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-[#1652A8]"
                    aria-hidden="true"
                  />
                </button>
              ))}
            </div>
            <p className="mt-5 text-xs text-slate-500">
              Gõ <kbd className="rounded border border-slate-300 bg-white px-1.5 py-0.5 font-mono text-[11px] text-slate-700">/help</kbd> để xem lệnh. Hội thoại và kiến thức được lưu trên thiết bị này.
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
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[#0B2545] text-amber-400 shadow-xs"
                >
                  <ShieldCheck className="h-4 w-4" />
                </div>
                <div className="flex items-center gap-2.5 rounded-2xl rounded-bl-sm border border-slate-200 bg-white px-4 py-2.5 text-xs font-medium text-slate-600 shadow-xs">
                  <span className="flex items-center gap-1" aria-hidden="true">
                    <span className="typing-dot h-1.5 w-1.5 rounded-full bg-[#1652A8]" />
                    <span className="typing-dot h-1.5 w-1.5 rounded-full bg-[#1652A8]" />
                    <span className="typing-dot h-1.5 w-1.5 rounded-full bg-[#1652A8]" />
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
