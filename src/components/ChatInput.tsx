import { useEffect, useState, type FormEvent } from 'react';
import { Send, Square } from 'lucide-react';

interface ChatInputProps {
  onSendMessage: (message: string) => void;
  onStopGenerating: () => void;
  isStreaming: boolean;
  disabled: boolean;
  draft?: string;
  onDraftChange?: (value: string) => void;
}

export default function ChatInput({
  onSendMessage,
  onStopGenerating,
  isStreaming,
  disabled,
  draft,
  onDraftChange,
}: ChatInputProps) {
  const [inputValue, setInputValue] = useState('');
  useEffect(() => { if (typeof draft === 'string') setInputValue(draft); }, [draft]);
  const trimmedInput = inputValue.trim();
  const canSubmit = trimmedInput.length > 0 && !disabled && !isStreaming;

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canSubmit) {
      return;
    }

    onSendMessage(trimmedInput);
    setInputValue('');
    onDraftChange?.('');
  };

  return (
    <div className="border-t border-slate-200 bg-white px-3 py-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] sm:px-6 sm:py-4">
      <form
        onSubmit={handleSubmit}
        className="mx-auto flex max-w-3xl items-center gap-2.5 rounded-full border border-slate-300 bg-slate-50 p-1.5 pl-4 shadow-xs transition-colors focus-within:border-[#1652A8] focus-within:bg-white focus-within:ring-2 focus-within:ring-[#1652A8]/15"
      >
        <label htmlFor="chat-message-input" className="sr-only">
          Nhập câu hỏi cho trợ lý AI Demi
        </label>
        <input
          id="chat-message-input"
          type="text"
          value={inputValue}
          onChange={(event) => { setInputValue(event.target.value); onDraftChange?.(event.target.value); }}
          placeholder="Đặt câu hỏi hoặc gõ /help để xem lệnh..."
          autoComplete="off"
          className="h-10 min-w-0 flex-1 bg-transparent text-base text-slate-900 placeholder:text-slate-400 focus:outline-none sm:text-sm"
        />

        {isStreaming ? (
          <button
            type="button"
            onClick={onStopGenerating}
            aria-label="Dừng phản hồi"
            className="inline-flex h-10 shrink-0 items-center justify-center gap-1.5 rounded-full bg-slate-800 px-4 text-sm font-semibold text-white transition-colors duration-150 hover:bg-slate-950 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-800 sm:px-5"
          >
            <Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
            <span className="hidden sm:inline">Dừng</span>
          </button>
        ) : (
          <button
            type="submit"
            disabled={!canSubmit}
            aria-label="Gửi tin nhắn"
            className="inline-flex h-10 shrink-0 items-center justify-center gap-1.5 rounded-full bg-[#1652A8] px-4 text-sm font-semibold text-white transition-colors duration-150 hover:bg-[#0B2545] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1652A8] disabled:cursor-not-allowed disabled:bg-slate-300 disabled:text-slate-500 sm:px-5"
          >
            <span className="hidden sm:inline">Gửi</span>
            <Send className="h-4 w-4" aria-hidden="true" />
          </button>
        )}
      </form>
    </div>
  );
}
