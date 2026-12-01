import { useState } from 'react';
import { Check, Copy, ShieldCheck, User } from 'lucide-react';

export default function MessageBubble({ message, onTeachQuestion }) {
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
    <div
      data-sender={message.sender}
      data-streaming={message.isStreaming ? 'true' : 'false'}
      className={`flex items-end gap-2.5 ${
        isUser ? 'justify-end' : 'justify-start'
      }`}
    >
      {!isUser && (
        <div
          aria-hidden="true"
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[#0B2545] text-amber-400 shadow-xs"
        >
          <ShieldCheck className="h-4 w-4" />
        </div>
      )}

      <div
        className={`flex min-w-0 max-w-[84%] flex-col sm:max-w-[76%] ${
          isUser ? 'items-end' : 'items-start'
        }`}
      >
        <div
          className={`break-words rounded-2xl px-4 py-3 text-sm leading-relaxed whitespace-pre-line shadow-xs ${
            isUser
              ? 'rounded-br-sm bg-[#1652A8] text-white'
              : 'rounded-bl-sm border border-slate-200 bg-white text-slate-800'
          }`}
        >
          <span>{message.text}</span>
          {!isUser && message.knowledgeOrigin === 'user_learning' && !message.isStreaming && (
            <span className="mt-2 block text-[10px] font-semibold uppercase tracking-wide text-amber-700">Kiến thức người dùng cung cấp</span>
          )}
          {!isUser && message.unknownQuestion && !message.isStreaming && (
            <button type="button" onClick={() => onTeachQuestion?.(message.unknownQuestion)} className="mt-3 block rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs font-semibold text-amber-900 hover:bg-amber-100">Dạy bot câu này</button>
          )}
          {!isUser && message.isStreaming && (
            <span
              aria-hidden="true"
              className="typing-caret ml-0.5 inline-block h-4 w-1.5 translate-y-0.5 rounded-xs bg-[#1652A8]"
            />
          )}
        </div>

        <div className="mt-1.5 flex items-center gap-3 px-1">
          <span className="font-mono-num text-[11px] text-slate-500">
            {isUser ? 'Bạn' : 'Demi AI'} · {message.time}
          </span>

          {!isUser && !message.isStreaming && message.text.length > 0 && (
            <button
              type="button"
              onClick={handleCopy}
              aria-label="Sao chép câu trả lời"
              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-slate-500 transition-colors hover:bg-slate-200/70 hover:text-slate-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1652A8]"
            >
              {copied ? (
                <>
                  <Check className="h-3 w-3 text-emerald-600" aria-hidden="true" />
                  <span className="text-emerald-700">Đã chép</span>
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
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-amber-500 text-[#071931] shadow-xs"
        >
          <User className="h-4 w-4" />
        </div>
      )}
    </div>
  );
}
