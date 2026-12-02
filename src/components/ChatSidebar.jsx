import { MessageSquarePlus, Plus, ShieldCheck, X } from 'lucide-react';

export default function ChatSidebar({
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

  const sidebarContent = (
    <div className="flex h-full flex-col bg-[#0B2545] text-slate-100">
      {/* Logo & New Chat */}
      <div className="border-b border-white/10 p-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <span
              aria-hidden="true"
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-amber-500 text-[#071931]"
            >
              <ShieldCheck className="h-5 w-5" />
            </span>
            <div>
              <div className="font-display text-base font-bold tracking-tight text-white">
                Demi AI
              </div>
              <div className="text-[11px] text-slate-300">
                Trợ lý AI đa lĩnh vực
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Đóng thanh bên"
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-slate-300 transition-colors hover:bg-white/10 hover:text-white lg:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <button
          type="button"
          onClick={handleReset}
          className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-amber-500 px-3.5 py-2.5 text-sm font-bold text-[#071931] transition-colors hover:bg-amber-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-300"
        >
          <Plus className="h-4 w-4" aria-hidden="true" />
          <span>Cuộc trò chuyện mới</span>
        </button>
      </div>

      {/* Chủ đề gợi ý */}
      <div className="flex-1 overflow-y-auto p-3.5">
        <p className="px-2 text-xs font-semibold text-slate-400">
          Chủ đề gợi ý
        </p>

        <div className="mt-2.5 space-y-1.5">
          {suggestedQuestions.map((item) => (
            <button
              key={item.id}
              type="button"
              disabled={disabled}
              onClick={() => handlePickQuestion(item.question)}
              className="group flex w-full items-start gap-2.5 rounded-xl px-3 py-2.5 text-left transition-colors hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <MessageSquarePlus
                className="mt-0.5 h-4 w-4 shrink-0 text-amber-400/80 transition-colors group-hover:text-amber-300"
                aria-hidden="true"
              />
              <div className="min-w-0">
                <div className="text-[11px] font-medium text-slate-400">
                  {item.topic}
                </div>
                <div className="mt-0.5 text-sm leading-snug font-medium text-slate-100 group-hover:text-white">
                  {item.question}
                </div>
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop Sidebar */}
      <aside
        aria-label="Thanh điều hướng trợ lý AI"
        className="hidden w-72 shrink-0 lg:block xl:w-80"
      >
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-50 flex lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Menu gợi ý câu hỏi"
        >
          <div
            className="fixed inset-0 bg-slate-950/60 backdrop-blur-xs"
            onClick={onCloseMobile}
          />
          <div className="relative z-10 w-72 max-w-[82vw] shadow-2xl">
            {sidebarContent}
          </div>
        </div>
      )}
    </>
  );
}
