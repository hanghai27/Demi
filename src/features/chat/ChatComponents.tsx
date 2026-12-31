import { memo, startTransition, useCallback, useEffect, useId, useMemo, useRef, useState, type ChangeEvent, type FormEvent, type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent, type ReactNode, type Ref } from 'react';
import { DEFAULT_LLM_MODEL, LLM_MODEL_CATALOG } from '../../engines/engines.ts';
import {
  areQuestionsEquivalent,
  computeTextDiff,
  formatErrorMessage,
  formatKnowledgeSourceLabel,
  formatLocaleCount,
  getRecordCategory,
  getRecordDisplayQuestion,
  matchesRecordCategory,
  normalizeRecordKeywords,
  normalizeSearchText,
  stripDerivedRecordFields,
  type UnknownRecord,
} from '../../utils/coreUtils.ts';
import {
  getAllLearnedKnowledge,
  getKnowledgeBrowserPage,
  getLearnedKnowledgeCandidates,
  getLearnedKnowledgeCount,
  getLearnedKnowledgePage,
  getLearnedKnowledgeRecord,
  getLearnedKnowledgeVersions,
  getPendingLearnedKnowledgeReviews,
  createLearnedKnowledgeReviewProposal,
  removeLearnedKnowledgeRecord,
  replaceAllLearnedKnowledge,
  resolveLearnedKnowledgeReview,
  saveLearnedKnowledgeRecord,
} from '../../infrastructure/knowledgeStore.ts';
import {
  clearLearningHistory,
  clearUnknownQuestions,
  createLearningSnapshot,
  deleteLearningHistoryEntry,
  loadLearningHistory,
  loadLearningSettings,
  loadUnknownQuestions,
  recordLearningHistory,
  restoreLearningSnapshot,
  saveLearningSettings,
  validateLearningRestoreSnapshot,
} from '../../utils/coreUtils.ts';
import {
  findNearDuplicateKnowledge,
  learnFromCommand,
  parseLearnCommandPayload,
  validateLearnedKnowledge,
} from '../../engines/engines.ts';
import { LLM_LOCAL_FALLBACK_NOTE, type ChatMessage, type EmbeddingRuntimeState, type LLMRuntimeState } from './chatRuntime.ts';
import type { GenerationKnowledgeRecord, GenerationVersionRecord } from '../../infrastructure/knowledgeStore.ts';
import type { BackupNotice, BackupProgressState, PendingBackup } from '../../infrastructure/knowledgeStore.ts';

type ReviewProposalItem = Awaited<ReturnType<typeof getPendingLearnedKnowledgeReviews>>[number];
type UnknownQuestionItem = ReturnType<typeof loadUnknownQuestions>[number];
type LearningHistoryItem = ReturnType<typeof loadLearningHistory>[number];

interface ExportConflictItem {
  entry?: GenerationKnowledgeRecord | null;
  existing?: GenerationKnowledgeRecord | null;
  reason?: string;
  learnedIndex?: number;
  [key: string]: unknown;
}

interface ExportConflictDecision {
  action?: string;
  deleteOld?: boolean;
}
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  BookOpen,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Clock,
  Clock3,
  Code2,
  Copy,
  Cpu,
  Database,
  Download,
  Eye,
  GraduationCap,
  HelpCircle,
  Lightbulb,
  Loader2,
  Menu,
  Moon,
  MoreHorizontal,
  PackageOpen,
  Paperclip,
  Pencil,
  Plus,
  RotateCcw,
  Search,
  Send,
  ShieldAlert,
  Sparkles,
  Square,
  Sun,
  Trash2,
  Upload,
  User,
  X,
} from 'lucide-react';

type SuggestionItem = { id?: string; topic?: string; question: string; [key: string]: unknown };
type TextDiffSegment = ReturnType<typeof computeTextDiff>['beforeSegments'][number] | ReturnType<typeof computeTextDiff>['afterSegments'][number];
type ConflictDiffCacheEntry = { existingAnswer: string; entryAnswer: string; diff: ReturnType<typeof computeTextDiff> };

// ---------------------------------------------------------------------------
// Brand & visual primitives
// ---------------------------------------------------------------------------

const DemiBrandMark = memo(function DemiBrandMark({ size = 32, shape = 'square' }: { size?: number; shape?: string }) {
  const coreId = useId();
  const depthId = useId();
  const rimId = useId();
  const crestId = useId();
  const glowLeftId = useId();
  const glowRightId = useId();
  const badgeBgId = useId();
  const badgeRimId = useId();
  const isPlain = shape === 'plain';
  const isCircle = shape === 'circle';

  const starPath =
    'M18.2 10.6 C19.1 7.8 20.9 7.8 21.8 10.6 C22.8 14.4 25.6 17.2 29.4 18.2 C32.2 19.1 32.2 20.9 29.4 21.8 C25.6 22.8 22.8 25.6 21.8 29.4 C20.9 32.2 19.1 32.2 18.2 29.4 C17.2 25.6 14.4 22.8 10.6 21.8 C7.8 20.9 7.8 19.1 10.6 18.2 C14.4 17.2 17.2 14.4 18.2 10.6 Z';

  return (
    <svg
      width={size}
      height={size}
      viewBox={isPlain ? '6 6 28 28' : '0 0 40 40'}
      fill="none"
      aria-hidden="true"
      className={`demi-brand-mark shrink-0 ${isPlain ? '' : 'demi-brand-badge'}`}
    >
      <defs>
        <linearGradient id={badgeBgId} x1="0" y1="6" x2="40" y2="34" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="var(--brand-bg-start)" />
          <stop offset="55%" stopColor="var(--brand-bg-mid)" />
          <stop offset="100%" stopColor="var(--brand-bg-end)" />
        </linearGradient>
        <linearGradient id={badgeRimId} x1="2" y1="2" x2="38" y2="38" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="var(--brand-rim-start)" stopOpacity="0.62" />
          <stop offset="55%" stopColor="var(--brand-rim-mid)" stopOpacity="0.42" />
          <stop offset="100%" stopColor="var(--brand-rim-end)" stopOpacity="0.54" />
        </linearGradient>
        <radialGradient id={glowLeftId} cx="38%" cy="54%" r="44%">
          <stop offset="0%" stopColor="var(--brand-glow-left)" stopOpacity="0.42" />
          <stop offset="55%" stopColor="#2563EB" stopOpacity="0.16" />
          <stop offset="100%" stopColor="#1E3A8A" stopOpacity="0" />
        </radialGradient>
        <radialGradient id={glowRightId} cx="65%" cy="54%" r="42%">
          <stop offset="0%" stopColor="var(--brand-glow-right)" stopOpacity="0.44" />
          <stop offset="55%" stopColor="#7C3AED" stopOpacity="0.18" />
          <stop offset="100%" stopColor="#4C1D95" stopOpacity="0" />
        </radialGradient>
        <linearGradient id={coreId} x1="9" y1="11" x2="31" y2="23" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#38BDF8" />
          <stop offset="35%" stopColor="#2563EB" />
          <stop offset="70%" stopColor="#4F46E5" />
          <stop offset="100%" stopColor="#9333EA" />
        </linearGradient>
        <radialGradient id={depthId} cx="50%" cy="50%" r="46%">
          <stop offset="0%" stopColor="var(--brand-depth)" stopOpacity="0.52" />
          <stop offset="68%" stopColor="#312E81" stopOpacity="0.16" />
          <stop offset="100%" stopColor="#312E81" stopOpacity="0" />
        </radialGradient>
        <linearGradient id={rimId} x1="9" y1="11" x2="31" y2="23" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#67E8F9" />
          <stop offset="30%" stopColor="#BAE6FD" />
          <stop offset="60%" stopColor="#818CF8" />
          <stop offset="86%" stopColor="#C084FC" />
          <stop offset="100%" stopColor="#E879F9" />
        </linearGradient>
        <linearGradient id={crestId} x1="9" y1="11" x2="31" y2="23" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#E0F2FE" />
          <stop offset="45%" stopColor="#C7D2FE" />
          <stop offset="100%" stopColor="#F5D0FE" />
        </linearGradient>
      </defs>
      {!isPlain && isCircle && (
        <>
          <circle cx="20" cy="20" r="19" fill={`url(#${badgeBgId})`} />
          <circle cx="20" cy="20" r="19" fill={`url(#${glowLeftId})`} />
          <circle cx="20" cy="20" r="19" fill={`url(#${glowRightId})`} />
          <circle
            cx="20"
            cy="20"
            r="19"
            stroke={`url(#${badgeRimId})`}
            strokeWidth="1.2"
          />
        </>
      )}
      {!isPlain && !isCircle && (
        <>
          <rect x="0.5" y="0.5" width="39" height="39" rx="11.5" fill={`url(#${badgeBgId})`} />
          <rect x="0.5" y="0.5" width="39" height="39" rx="11.5" fill={`url(#${glowLeftId})`} />
          <rect x="0.5" y="0.5" width="39" height="39" rx="11.5" fill={`url(#${glowRightId})`} />
          <rect
            x="0.75"
            y="0.75"
            width="38.5"
            height="38.5"
            rx="11.25"
            stroke={`url(#${badgeRimId})`}
            strokeWidth="1.2"
          />
        </>
      )}
      <g className="demi-brand-star">
        <path
          d={starPath}
          stroke={`url(#${rimId})`}
          strokeOpacity="0.34"
          strokeWidth="3.6"
          strokeLinejoin="round"
        />
        <path d={starPath} fill={`url(#${coreId})`} />
        <path d={starPath} fill={`url(#${depthId})`} />
        <path
          d={starPath}
          stroke={`url(#${rimId})`}
          strokeOpacity="0.92"
          strokeWidth="2.1"
          strokeLinejoin="round"
        />
        <path
          d={starPath}
          stroke={`url(#${crestId})`}
          strokeOpacity="0.78"
          strokeWidth="0.75"
          strokeLinejoin="round"
        />
      </g>
    </svg>
  );
});

const AuroraWavesBackdrop = memo(function AuroraWavesBackdrop() {
  const waveAId = useId();
  const waveBId = useId();
  const waveCId = useId();

  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 1200 800"
      preserveAspectRatio="none"
      className="demi-aurora-waves pointer-events-none absolute inset-0 z-0 h-full w-full select-none"
    >
      <defs>
        <linearGradient id={waveAId} x1="0%" y1="100%" x2="100%" y2="0%">
          <stop offset="0%" stopColor="var(--aurora-a-mid)" stopOpacity="0" />
          <stop offset="42%" stopColor="var(--aurora-a-mid)" stopOpacity="0.28" />
          <stop offset="76%" stopColor="var(--aurora-a-end)" stopOpacity="0.32" />
          <stop offset="100%" stopColor="var(--aurora-b-end)" stopOpacity="0.10" />
        </linearGradient>
        <linearGradient id={waveBId} x1="10%" y1="90%" x2="95%" y2="10%">
          <stop offset="0%" stopColor="var(--aurora-a-mid)" stopOpacity="0" />
          <stop offset="48%" stopColor="var(--aurora-b-mid)" stopOpacity="0.24" />
          <stop offset="100%" stopColor="var(--aurora-b-end)" stopOpacity="0.22" />
        </linearGradient>
        <linearGradient id={waveCId} x1="0%" y1="80%" x2="100%" y2="20%">
          <stop offset="0%" stopColor="var(--aurora-a-mid)" stopOpacity="0.08" />
          <stop offset="55%" stopColor="var(--aurora-line)" stopOpacity="0.24" />
          <stop offset="100%" stopColor="var(--aurora-b-end)" stopOpacity="0.14" />
        </linearGradient>
      </defs>
      <path
        d="M-40 620 C 260 520, 520 340, 860 120 C 1010 25, 1130 -10, 1260 -30 L 1260 840 L -40 840 Z"
        fill={`url(#${waveAId})`}
      />
      <path
        d="M120 820 C 390 610, 660 440, 1020 330 C 1110 302, 1190 292, 1260 288 L 1260 840 Z"
        fill={`url(#${waveBId})`}
      />
      <path
        d="M-60 440 C 240 270, 540 160, 920 110 C 1070 90, 1180 60, 1260 20"
        stroke={`url(#${waveCId})`}
        strokeWidth="2.2"
        fill="none"
      />
      <path
        d="M180 820 C 460 590, 740 430, 1240 320"
        stroke={`url(#${waveCId})`}
        strokeWidth="1.8"
        fill="none"
      />
    </svg>
  );
});

const DemiOrbHero = memo(function DemiOrbHero() {
  const coreId = useId();
  const swirlId = useId();
  const accentId = useId();
  const rimId = useId();
  return (
    <div aria-hidden="true" className="demi-orb-halo">
      <div className="demi-orb-ring flex h-18 w-18 items-center justify-center rounded-full">
        <svg width="72" height="72" viewBox="0 0 72 72" fill="none">
          <defs>
            <radialGradient id={coreId} cx="32%" cy="24%" r="74%">
              <stop offset="0%" stopColor="#F0F9FF" />
              <stop offset="22%" stopColor="#7DD3FC" />
              <stop offset="56%" stopColor="#3B82F6" />
              <stop offset="84%" stopColor="#4338CA" />
              <stop offset="100%" stopColor="#1E103C" />
            </radialGradient>
            <linearGradient id={swirlId} x1="12" y1="60" x2="60" y2="12" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#38BDF8" stopOpacity="0.95" />
              <stop offset="50%" stopColor="#A5B4FC" stopOpacity="0.95" />
              <stop offset="100%" stopColor="#8B5CF6" stopOpacity="0.55" />
            </linearGradient>
            <linearGradient id={accentId} x1="16" y1="14" x2="56" y2="58" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#E0F2FE" stopOpacity="0.92" />
              <stop offset="100%" stopColor="#7C3AED" stopOpacity="0.25" />
            </linearGradient>
            <radialGradient id={rimId} cx="50%" cy="50%" r="50%">
              <stop offset="68%" stopColor="#60A5FA" stopOpacity="0" />
              <stop offset="100%" stopColor="#DDD6FE" stopOpacity="0.72" />
            </radialGradient>
          </defs>
          <circle cx="36" cy="36" r="35" fill={`url(#${coreId})`} />
          <g className="demi-orb-orbit-a">
            <ellipse
              cx="36"
              cy="36"
              rx="27"
              ry="12"
              transform="rotate(-24 36 36)"
              stroke={`url(#${swirlId})`}
              strokeWidth="2.4"
              strokeOpacity="0.88"
            />
          </g>
          <g className="demi-orb-orbit-b">
            <ellipse
              cx="36"
              cy="37"
              rx="22"
              ry="9.5"
              transform="rotate(28 36 37)"
              stroke={`url(#${accentId})`}
              strokeWidth="1.7"
              strokeOpacity="0.74"
            />
          </g>
          <circle cx="36" cy="36" r="34.5" fill={`url(#${rimId})`} />
          <ellipse
            cx="27"
            cy="22"
            rx="11"
            ry="5.5"
            transform="rotate(-20 27 22)"
            fill="#FFFFFF"
            fillOpacity="0.34"
          />
        </svg>
      </div>
    </div>
  );
});

// ---------------------------------------------------------------------------
// Shared formatting & filter helpers
// ---------------------------------------------------------------------------

function StarterIcon({ id }: { id?: string }) {
  if (id === 'sug-programming') return <Code2 className="h-4 w-4 text-[var(--accent-light)]" aria-hidden="true" />;
  if (id === 'sug-ideas') return <Lightbulb className="h-4 w-4 text-[var(--accent-alt)]" aria-hidden="true" />;
  return <BookOpen className="h-4 w-4 text-[var(--accent-light)]" aria-hidden="true" />;
}

function llmStatusSummary(llmStatus: unknown) {
  const modelName = DEFAULT_LLM_MODEL.shortLabel;
  switch (llmStatus) {
    case 'loaded':
      return `${modelName} · Sẵn sàng`;
    case 'generating':
      return `${modelName} · Đang trả lời`;
    case 'loading':
      return `${modelName} · Đang nạp`;
    case 'error':
      return `${modelName} · Lỗi nạp`;
    default:
      return `${modelName} · Cục bộ`;
  }
}

const COMPOSER_CHIP_CLASS =
  'demi-composer-chip inline-flex h-8.5 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border px-3.5 text-xs font-medium transition-[transform,opacity,border-color,background-color] duration-150 active:scale-[0.98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-45';

const MENU_ITEM_CLASS =
  'flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs font-medium text-[var(--text-secondary)] transition-[transform,opacity] duration-150 hover:bg-[var(--surface-hover)] hover:text-[var(--text-primary)] active:scale-[0.99] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-45';

function formatSourceOriginLabel(source: unknown) {
  return formatKnowledgeSourceLabel(source, 'origin');
}

// ---------------------------------------------------------------------------
// Chat surface components
// ---------------------------------------------------------------------------

export const ChatInput = memo(function ChatInput({
  onSendMessage,
  onStopGenerating,
  isStreaming,
  isTyping = false,
  disabled,
  draft,
  onDraftChange,
  promptHistory = [],
  onImportKnowledge,
  onImportKnowledgePack,
  knowledgeActionsDisabled,
}: {
  onSendMessage: (text: string) => void;
  onStopGenerating?: () => void;
  isStreaming?: boolean;
  isTyping?: boolean;
  disabled?: boolean;
  draft?: string;
  onDraftChange?: (value: string) => void;
  promptHistory?: string[];
  onImportKnowledge?: () => void;
  onImportKnowledgePack?: () => void;
  knowledgeActionsDisabled?: boolean;
}) {
  const [inputState, setInputState] = useState(() => ({
    draft,
    value: typeof draft === 'string' ? draft : '',
  }));
  const [historyCursor, setHistoryCursor] = useState(-1);
  const savedDraftRef = useRef('');
  const inputRef = useRef<HTMLTextAreaElement | HTMLInputElement | null>(null);
  const selectionRafRef = useRef<number | null>(null);
  const inputValue =
    typeof draft === 'string' && draft !== inputState.draft
      ? draft
      : inputState.value;
  const trimmedInput = inputValue.trim();
  const canStop = Boolean(isStreaming || isTyping);
  const canSubmit = trimmedInput.length > 0 && !disabled && !canStop;

  useEffect(() => () => {
    if (selectionRafRef.current !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(selectionRafRef.current);
      selectionRafRef.current = null;
    }
  }, []);

  const applyComposerValue = useCallback((nextValue: string) => {
    setInputState({ draft, value: nextValue });
    onDraftChange?.(nextValue);
  }, [draft, onDraftChange]);

  const handleSubmit = useCallback((event: FormEvent) => {
    event.preventDefault();
    if (!canSubmit) return;
    onSendMessage(trimmedInput);
    setHistoryCursor(-1);
    savedDraftRef.current = '';
    applyComposerValue('');
  }, [canSubmit, onSendMessage, trimmedInput, applyComposerValue]);

  const handlePrefillLearn = useCallback(() => {
    setHistoryCursor(-1);
    applyComposerValue('/learn ');
    inputRef.current?.focus();
  }, [applyComposerValue]);

  const handleInputChange = useCallback((event: ChangeEvent<HTMLTextAreaElement | HTMLInputElement>) => {
    setHistoryCursor(-1);
    applyComposerValue(event.target.value);
  }, [applyComposerValue]);

  const handleInputKeyDown = useCallback((event: ReactKeyboardEvent<HTMLTextAreaElement | HTMLInputElement>) => {
    if (event.key === 'ArrowUp' && promptHistory.length > 0) {
      if (historyCursor === -1 && inputValue.trim().length > 0) return;
      event.preventDefault();
      if (historyCursor === -1) {
        savedDraftRef.current = inputValue;
      }
      const nextIndex = historyCursor === -1
        ? promptHistory.length - 1
        : Math.max(0, historyCursor - 1);
      const recalled = promptHistory[nextIndex] || '';
      setHistoryCursor(nextIndex);
      applyComposerValue(recalled);
      if (typeof requestAnimationFrame === 'function') {
        if (selectionRafRef.current !== null && typeof cancelAnimationFrame === 'function') {
          cancelAnimationFrame(selectionRafRef.current);
        }
        selectionRafRef.current = requestAnimationFrame(() => {
          selectionRafRef.current = null;
          const el = inputRef.current;
          if (el) el.setSelectionRange(recalled.length, recalled.length);
        });
      }
      return;
    }

    if (event.key === 'ArrowDown' && historyCursor >= 0) {
      event.preventDefault();
      if (historyCursor < promptHistory.length - 1) {
        const nextIndex = historyCursor + 1;
        const recalled = promptHistory[nextIndex] || '';
        setHistoryCursor(nextIndex);
        applyComposerValue(recalled);
      } else {
        setHistoryCursor(-1);
        applyComposerValue(savedDraftRef.current);
      }
    }
  }, [historyCursor, inputValue, promptHistory, applyComposerValue]);

  return (
    <div className="relative z-10 shrink-0 px-3 pt-2 pb-[max(0.85rem,env(safe-area-inset-bottom))] sm:px-6 sm:pb-5">
      <form
        onSubmit={handleSubmit}
        className="demi-composer mx-auto flex max-w-3xl flex-col gap-3 rounded-[22px] border p-3.5 transition-[transform,opacity] duration-150 focus-within:border-[var(--accent-border)] focus-within:ring-2 focus-within:ring-[var(--accent)]/20 sm:px-4.5 sm:py-3.5"
      >
        <label htmlFor="chat-message-input" className="sr-only">
          Nhập câu hỏi cho trợ lý AI Demi
        </label>
        <div className="flex items-center gap-2.5 px-1">
          <Paperclip className="h-4 w-4 shrink-0 text-[var(--text-muted)]" aria-hidden="true" />
          <input
            ref={inputRef as Ref<HTMLInputElement>}
            id="chat-message-input"
            name="chatMessage"
            type="text"
            value={inputValue}
            onChange={handleInputChange}
            onKeyDown={handleInputKeyDown}
            placeholder="Nhập câu hỏi của bạn..."
            autoComplete="off"
            className="h-10 w-full min-w-0 bg-transparent text-base text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none sm:text-sm"
          />
        </div>

        <div className="flex items-end justify-between gap-2 pt-0.5 sm:items-center">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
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
                disabled={disabled || canStop}
                className={COMPOSER_CHIP_CLASS}
              >
                <Sparkles className="h-3.5 w-3.5 text-[var(--accent-light)]" aria-hidden="true" />
                <span>Dạy /learn</span>
              </button>
            )}
          </div>

          {canStop ? (
            <button
              type="button"
              onClick={onStopGenerating}
              aria-label="Dừng phản hồi"
              title="Dừng phản hồi (Esc)"
              className="inline-flex h-9.5 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-full border border-[var(--danger-border)] bg-[var(--danger-soft)] px-4 text-xs font-semibold text-[var(--danger)] transition-colors duration-150 hover:bg-[var(--danger)] hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)]"
            >
              <Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
              <span>Dừng</span>
            </button>
          ) : (
            <button
              type="submit"
              disabled={!canSubmit}
              aria-label="Gửi tin nhắn"
              className="demi-send-button inline-flex h-9.5 w-9.5 shrink-0 items-center justify-center rounded-full text-sm font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] sm:w-auto sm:gap-2 sm:px-5"
            >
              <Send className="h-4 w-4" aria-hidden="true" />
              <span className="hidden sm:inline">Gửi</span>
            </button>
          )}
        </div>
      </form>
    </div>
  );
});

export const ChatSidebar = memo(function ChatSidebar({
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
  desktopCollapsed = false,
  onToggleDesktopCollapse,
  activeQuestion = '',
}: {
  onSelectQuestion: (question: string) => void;
  suggestedQuestions?: SuggestionItem[];
  onNewChat: () => void;
  onOpenLearningManager?: () => void;
  learnedTotal?: number;
  originalCount?: number;
  reviewCount?: number;
  embeddingStatus?: string;
  disabled?: boolean;
  mobileOpen?: boolean;
  onCloseMobile: () => void;
  desktopCollapsed?: boolean;
  onToggleDesktopCollapse?: () => void;
  activeQuestion?: string;
}) {
  const handlePickQuestion = useCallback((question: string) => {
    onCloseMobile();
    onSelectQuestion(question);
  }, [onCloseMobile, onSelectQuestion]);
  const handleReset = useCallback(() => {
    onCloseMobile();
    onNewChat();
  }, [onCloseMobile, onNewChat]);
  const handleOpenManager = useCallback(() => {
    onCloseMobile();
    onOpenLearningManager?.();
  }, [onCloseMobile, onOpenLearningManager]);
  const handlePickHelp = useCallback(() => {
    handlePickQuestion('/help');
  }, [handlePickQuestion]);
  const mobileDialogRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!mobileOpen) return undefined;
    const previousFocus = document.activeElement;
    const dialog = mobileDialogRef.current;
    const getFocusableElements = () => {
      if (!dialog) return [];
      return [...dialog.querySelectorAll<HTMLElement>(
        'button:not([disabled]), a[href], input:not([disabled]), [tabindex]:not([tabindex="-1"])'
      )].filter((element) => {
        const style = window.getComputedStyle(element);
        return style.display !== 'none' &&
          style.visibility !== 'hidden' &&
          element.getClientRects().length > 0;
      });
    };
    getFocusableElements()[0]?.focus();

    const handleDialogKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        onCloseMobile();
        return;
      }
      if (event.key !== 'Tab' || !dialog) return;
      const focusable = getFocusableElements();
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
      <div className="px-4 pt-4.5 pb-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-3">
            <DemiBrandMark size={42} shape="square" />
            <div className="min-w-0">
              <div className="font-display truncate text-[15px] font-bold tracking-tight text-[var(--text-primary)]">
                Demi AI
              </div>
              <div className="truncate text-[11px] text-[var(--text-muted)]">
                Trợ lý AI thông minh của bạn
              </div>
            </div>
          </div>
          {onToggleDesktopCollapse && (
            <button
              type="button"
              onClick={onToggleDesktopCollapse}
              aria-label="Thu gọn thanh bên"
              title="Thu gọn thanh bên"
              className="hidden h-7 w-7 shrink-0 items-center justify-center rounded-full border border-[var(--border-strong)] bg-[var(--surface-panel)]/70 text-[var(--text-secondary)] transition-colors hover:border-[var(--accent-border)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] lg:inline-flex"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
          )}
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
          className="demi-new-chat-btn mt-4.5 flex h-10.5 w-full items-center justify-center gap-2 whitespace-nowrap rounded-full px-4 text-sm font-semibold text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
        >
          <Plus className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>Cuộc trò chuyện mới</span>
        </button>
      </div>

      <div className="chat-scroll flex-1 overflow-y-auto px-3 py-2">
        <div className="flex items-center justify-between gap-2 px-2 py-1.5">
          <span className="inline-flex items-center gap-2 text-xs font-medium text-[var(--text-secondary)]">
            <Clock className="h-3.5 w-3.5 text-[var(--text-muted)]" aria-hidden="true" />
            <span>Chủ đề gợi ý</span>
          </span>
          {onOpenLearningManager && (
            <button
              type="button"
              onClick={handleOpenManager}
              className="inline-flex items-center gap-1 rounded-md px-1 py-0.5 text-[11px] font-medium text-[var(--text-muted)] transition-colors hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
            >
              <span>Xem tất cả</span>
              <ArrowRight className="h-3 w-3" aria-hidden="true" />
            </button>
          )}
        </div>
        <div className="mt-1.5 space-y-1">
          {(suggestedQuestions || []).map((item) => {
            const isActive = Boolean(activeQuestion && item.question === activeQuestion);
            return (
              <button
                key={item.id}
                type="button"
                disabled={disabled}
                onClick={() => handlePickQuestion(item.question)}
                className={`group flex w-full items-stretch gap-2.5 rounded-xl border px-2.5 py-2 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-50 ${
                  isActive ? 'demi-topic-item-active' : 'demi-topic-item'
                }`}
              >
                <span
                  aria-hidden="true"
                  className={`my-0.5 w-[3px] shrink-0 rounded-full transition-colors ${
                    isActive
                      ? 'bg-sky-400 shadow-[0_0_8px_rgba(56,189,248,0.65)]'
                      : 'bg-indigo-400/45 group-hover:bg-sky-400'
                  }`}
                />
                <span className="flex min-w-0 flex-1 flex-col">
                  <span
                    className={`truncate text-[13px] font-medium transition-colors group-hover:text-[var(--text-primary)] ${
                      isActive ? 'text-[var(--text-primary)]' : 'text-[var(--text-secondary)]'
                    }`}
                  >
                    {item.question}
                  </span>
                  <span className="mt-0.5 text-[11px] text-[var(--text-muted)]">
                    {item.topic}
                  </span>
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="border-t border-[var(--border)] p-3">
        <div className="space-y-0.5">
          {onOpenLearningManager && (
            <button
              type="button"
              onClick={handleOpenManager}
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
            onClick={handlePickHelp}
            className="flex h-9 w-full items-center gap-2 rounded-lg px-2.5 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-50"
          >
            <HelpCircle className="h-3.5 w-3.5 text-[var(--text-muted)]" aria-hidden="true" />
            <span>Hướng dẫn lệnh (/help)</span>
          </button>
        </div>

        <div className="demi-sidebar-card mt-3 rounded-2xl border p-3.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
            <Database className="h-3.5 w-3.5 text-[var(--accent-alt)]" aria-hidden="true" />
            <span>Kho dữ liệu trên thiết bị</span>
          </div>
          <p className="font-mono-num mt-1.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
            {formatLocaleCount(learnedTotal)} đã học · {formatLocaleCount(originalCount)} kiến thức gốc
            {embeddingStatus === 'ready' ? ' · Vector sẵn sàng' : ''}
          </p>
          {onOpenLearningManager && (
            <button
              type="button"
              onClick={handleOpenManager}
              className="demi-sidebar-card-btn mt-3 flex h-8.5 w-full items-center justify-center rounded-xl text-xs font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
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
      {!desktopCollapsed && (
        <aside
          aria-label="Thanh điều hướng trợ lý AI"
          className="demi-sidebar hidden w-[272px] shrink-0 lg:block xl:w-[284px]"
        >
          {sidebarContent}
        </aside>
      )}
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
});

export const MessageBubble = memo(function MessageBubble({ message, onTeachQuestion }: { message: ChatMessage; onTeachQuestion?: (question: string) => void }) {
  const isUser = message.sender === 'user';
  const [copied, setCopied] = useState(false);
  const [showCitations, setShowCitations] = useState(false);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => () => {
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
  }, []);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.text || '');
      setCopied(true);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => setCopied(false), 1500);
    } catch {
      // Bỏ qua nếu trình duyệt chặn quyền clipboard
    }
  };

  const citations = !isUser && Array.isArray(message.citations) ? message.citations : [];
  const tokenSpeed = typeof message.tokensPerSec === 'number' && Number.isFinite(message.tokensPerSec)
    ? message.tokensPerSec
    : 0;
  const hasTokenSpeed = !isUser && tokenSpeed > 0;
  const sourceBadgeText = !isUser
    ? message.aiMode === 'llm'
      ? `${DEFAULT_LLM_MODEL.shortLabel} · ${citations.length ? 'AI + Kho tri thức' : (message.llmFallback ? 'AI cục bộ (ngoài kho)' : 'AI tự sinh')}`
      : message.aiMode === 'knowledge'
        ? message.unknownQuestion
          ? 'Chưa tìm thấy kiến thức phù hợp'
          : `Kho tri thức (${formatSourceOriginLabel(message.knowledgeSource || (message.knowledgeOrigin === 'user_learning' ? 'learned' : 'bundled'))})`
        : ''
    : '';

  return (
    <div
      data-sender={message.sender}
      data-streaming={message.isStreaming ? 'true' : 'false'}
      className={`demi-message-in flex items-start gap-3 ${isUser ? 'justify-end' : 'justify-start'}`}
    >
      {!isUser && (
        <div className="mt-0.5 shrink-0">
          <DemiBrandMark size={36} shape="circle" />
        </div>
      )}
      <div className={`flex min-w-0 max-w-[85%] flex-col sm:max-w-[78%] ${isUser ? 'items-end' : 'items-start'}`}>
        <div
          className={`break-words text-sm leading-[1.65] whitespace-pre-line ${
            isUser
              ? 'demi-message-user rounded-[24px] rounded-br-[6px] px-5 py-3'
              : 'demi-message-assistant rounded-[20px] rounded-tl-[6px] border px-5 py-3.5 text-[var(--text-primary)]'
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
          {!isUser && message.knowledgeOrigin === 'user_learning' && !message.isStreaming && !(typeof message.text === 'string' && message.text.includes('Nguồn:')) && (
            <span className="mt-2 block text-[11px] font-medium text-[var(--warning)]">
              Nguồn: Kiến thức người dùng dạy
            </span>
          )}
          {!isUser && message.llmFallback && !message.isStreaming && (
            <span className="mt-2 block text-[11px] font-medium text-[var(--text-muted)]">
              {message.llmFallbackNote || LLM_LOCAL_FALLBACK_NOTE}
            </span>
          )}
          {!isUser && message.unknownQuestion && !message.isStreaming && (
            <div className="mt-3">
              <button
                type="button"
                onClick={() => message.unknownQuestion && onTeachQuestion?.(message.unknownQuestion)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--warning-border)] bg-[var(--warning-soft)] px-3 py-1.5 text-xs font-semibold text-[var(--warning)] transition-[transform,opacity] duration-150 hover:opacity-90 active:scale-[0.98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
              >
                Dạy bot câu này
              </button>
            </div>
          )}
          {!isUser && message.isStreaming && (message.text?.length ?? 0) > 0 && (
            <span
              aria-hidden="true"
              className="typing-caret ml-0.5 inline-block h-4 w-1.5 translate-y-0.5 rounded-xs bg-[var(--accent-light)]"
            />
          )}
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-x-2.5 gap-y-1 px-1">
          <span className="font-mono-num inline-flex items-center gap-1.5 text-[11px] text-[var(--text-muted)]">
            {!isUser && <DemiBrandMark size={15} shape="plain" />}
            <span>
              {isUser ? 'Bạn' : 'Demi AI'}
              {sourceBadgeText ? ` · ${sourceBadgeText}` : ''}
              {hasTokenSpeed ? ` · ${tokenSpeed.toFixed(1)} tok/s` : ''}
              {!isUser && message.stopped ? ' · Đã dừng' : ''}
              {' · '}
              {message.time}
            </span>
          </span>
          {!isUser && !message.isStreaming && citations.length > 0 && (
            <button
              type="button"
              onClick={() => setShowCitations((open) => !open)}
              aria-expanded={showCitations}
              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-[var(--accent-light)] transition-colors hover:bg-[var(--accent-soft)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
            >
              <BookOpen className="h-3 w-3" aria-hidden="true" />
              <span>Nguồn ({citations.length})</span>
              <ChevronDown
                className={`h-3 w-3 transition-transform duration-150 ${showCitations ? 'rotate-180' : ''}`}
                aria-hidden="true"
              />
            </button>
          )}
          {!isUser && !message.isStreaming && (message.text?.length ?? 0) > 0 && (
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
        {!isUser && showCitations && citations.length > 0 && (
          <div
            role="region"
            aria-label="Chi tiết nguồn trích dẫn"
            className="mt-2 w-full space-y-2 rounded-xl border border-[var(--border-strong)] bg-[var(--surface-panel)]/95 p-3 text-xs"
          >
            {citations.map((item) => (
              <div
                key={item.id || `${item.question}::${item.source || ''}::${item.categoryId || ''}`}
                className="first:pt-0 first:border-t-0 border-t border-[var(--border)] pt-2"
              >
                <p className="font-semibold text-[var(--text-primary)]">{item.question}</p>
                <p className="font-mono-num mt-0.5 text-[11px] text-[var(--text-muted)]">
                  {formatSourceOriginLabel(item.source)} · {item.categoryId || 'general'}
                  {Number.isFinite(item.score) ? ` · Khớp ${Math.round(Number(item.score) * 100)}%` : ''}
                </p>
                {item.answer && (
                  <p className="mt-1 line-clamp-3 whitespace-pre-wrap text-[var(--text-secondary)]">
                    {item.answer}
                  </p>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
      {isUser && (
        <div
          aria-hidden="true"
          className="demi-user-avatar mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-full border"
        >
          <User className="h-4 w-4" />
        </div>
      )}
    </div>
  );
});

const ChatWindow = memo(function ChatWindow({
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
  operationProgress = null,
  onCancelTransfer = null,
  desktopSidebarCollapsed = false,
  onExpandDesktopSidebar = null,
}: {
  messages: ChatMessage[];
  onTeachQuestion?: (question: string) => void;
  inputDraft?: string;
  onInputDraftChange?: (value: string) => void;
  suggestedQuestions?: SuggestionItem[];
  isTyping?: boolean;
  isStreaming?: boolean;
  onSendMessage: (text: string) => void;
  onStopGenerating?: () => void;
  onClearHistory?: () => void;
  onOpenMobileSidebar?: () => void;
  onImportKnowledge?: () => void;
  onImportKnowledgePack?: () => void;
  onExportKnowledge?: () => void;
  onOpenLearningManager?: () => void;
  knowledgeActionsDisabled?: boolean;
  isDataLoading?: boolean;
  dataLoadError?: string;
  dataLoadingStatus?: unknown;
  onRetryDataLoad?: () => void;
  llmStatus?: string;
  reviewCount?: number;
  theme?: string;
  onToggleTheme?: () => void;
  operationProgress?: UnknownRecord | null;
  onCancelTransfer?: (() => void) | null;
  desktopSidebarCollapsed?: boolean;
  onExpandDesktopSidebar?: (() => void) | null;
}) {
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const actionsMenuRef = useRef<HTMLDivElement | null>(null);
  const isNearBottomRef = useRef<boolean>(true);
  const scrollRafRef = useRef<number | null>(null);
  const lastUserMessageIdRef = useRef<string | null | undefined>(null);
  const [actionsMenuOpen, setActionsMenuOpen] = useState(false);

  const promptHistory = useMemo(
    () => messages.filter((item) => item.sender === 'user').map((item) => item.text || ''),
    [messages],
  );
  const starterCards = useMemo(
    () => suggestedQuestions?.slice(0, 3) ?? [],
    [suggestedQuestions],
  );
  const hasHistory = messages.length > 0 || isTyping || isStreaming;
  const lastMessage = messages[messages.length - 1];
  const lastMessageId = lastMessage?.id;
  const lastMessageSender = lastMessage?.sender;
  const lastMessageTextLength = lastMessage?.text?.length ?? 0;

  const handleMessagesScroll = useCallback(() => {
    const container = scrollContainerRef.current;
    if (!container) return;
    const distanceFromBottom = container.scrollHeight - container.scrollTop - container.clientHeight;
    isNearBottomRef.current = distanceFromBottom <= 96;
  }, []);

  const handleToggleActionsMenu = useCallback(() => {
    setActionsMenuOpen((open) => !open);
  }, []);

  const runMenuAction = useCallback((action: (() => void) | null | undefined) => {
    setActionsMenuOpen(false);
    action?.();
  }, []);

  useEffect(() => () => {
    if (scrollRafRef.current !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(scrollRafRef.current);
      scrollRafRef.current = null;
    }
  }, []);

  useEffect(() => {
    if (!hasHistory) {
      isNearBottomRef.current = true;
      lastUserMessageIdRef.current = null;
      return;
    }
    if (lastMessageSender === 'user' && lastMessageId !== lastUserMessageIdRef.current) {
      lastUserMessageIdRef.current = lastMessageId;
      isNearBottomRef.current = true;
    } else if (isTyping) {
      isNearBottomRef.current = true;
    }
    if (!isNearBottomRef.current) return;

    const container = scrollContainerRef.current;
    if (!container) return;

    const syncScroll = () => {
      if (isStreaming) {
        container.scrollTop = container.scrollHeight;
        return;
      }
      if (typeof container.scrollTo === 'function') {
        container.scrollTo({ top: container.scrollHeight, behavior: 'smooth' });
      } else {
        container.scrollTop = container.scrollHeight;
      }
    };

    if (isStreaming && typeof requestAnimationFrame === 'function') {
      if (scrollRafRef.current !== null) return;
      scrollRafRef.current = requestAnimationFrame(() => {
        scrollRafRef.current = null;
        if (isNearBottomRef.current && scrollContainerRef.current) {
          scrollContainerRef.current.scrollTop = scrollContainerRef.current.scrollHeight;
        }
      });
      return;
    }

    syncScroll();
  }, [hasHistory, lastMessageId, lastMessageSender, lastMessageTextLength, isTyping, isStreaming]);

  useEffect(() => {
    if (!actionsMenuOpen) return undefined;
    const handleOutsideClick = (event: MouseEvent) => {
      if (actionsMenuRef.current && !actionsMenuRef.current.contains(event.target as Node | null)) {
        setActionsMenuOpen(false);
      }
    };
    const handleEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.stopPropagation();
        setActionsMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', handleOutsideClick);
    document.addEventListener('keydown', handleEscape, true);
    return () => {
      document.removeEventListener('mousedown', handleOutsideClick);
      document.removeEventListener('keydown', handleEscape, true);
    };
  }, [actionsMenuOpen]);

  return (
    <div className={`flex min-h-0 min-w-0 flex-1 flex-col ${desktopSidebarCollapsed ? 'lg:p-3' : 'lg:p-3 lg:pl-0'}`}>
      <main className="demi-main-frame relative flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden lg:rounded-[24px] lg:border">
        <AuroraWavesBackdrop />

        <header className="demi-topbar mx-3 mt-3 flex h-14 shrink-0 items-center justify-between gap-2 rounded-2xl border px-3.5 sm:mx-4 sm:mt-3.5 sm:px-4">
          <div className="flex min-w-0 items-center gap-2.5">
            <button
              type="button"
              onClick={onOpenMobileSidebar}
              aria-label="Mở danh sách chủ đề gợi ý"
              className="demi-topbar-pill inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-full border transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>

            {desktopSidebarCollapsed && onExpandDesktopSidebar && (
              <button
                type="button"
                onClick={onExpandDesktopSidebar}
                aria-label="Mở rộng thanh bên"
                title="Mở rộng thanh bên"
                className="demi-topbar-pill hidden h-8 w-8 shrink-0 items-center justify-center rounded-full border transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] lg:inline-flex"
              >
                <ChevronRight className="h-4 w-4" />
              </button>
            )}

            <h1 className="font-display truncate text-sm font-semibold tracking-tight text-[var(--text-primary)] sm:text-base">
              Trợ lý AI đa lĩnh vực - Demi
            </h1>

            <button
              type="button"
              onClick={onOpenLearningManager}
              className="demi-topbar-pill hidden h-8.5 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border px-3 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] md:inline-flex"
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

          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              onClick={onToggleTheme}
              aria-label={theme === 'dark' ? 'Chuyển sang chế độ sáng' : 'Chuyển sang chế độ tối'}
              className="demi-topbar-pill inline-flex h-9 w-9 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-full border text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] sm:w-auto sm:px-3.5"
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
              title="Quản lý học tập (Ctrl/Cmd + K)"
              className="demi-topbar-pill inline-flex h-9 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-full border px-3 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] sm:px-3.5"
            >
              <GraduationCap className="h-3.5 w-3.5 text-[var(--accent-light)]" aria-hidden="true" />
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
                onClick={handleToggleActionsMenu}
                aria-label="Thao tác dữ liệu và hội thoại"
                aria-expanded={actionsMenuOpen}
                aria-haspopup="menu"
                className="demi-topbar-pill inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-full border transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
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
                    onClick={() => runMenuAction(onImportKnowledge)}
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
                      onClick={() => runMenuAction(onImportKnowledgePack)}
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
                    onClick={() => runMenuAction(onExportKnowledge)}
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
                    onClick={() => runMenuAction(onClearHistory)}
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
            className="relative z-10 mx-3 mt-2 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--warning-border)] bg-[var(--warning-soft)] px-4 py-2 text-xs text-[var(--warning)] sm:mx-4"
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
            className="relative z-10 mx-3 mt-2 rounded-xl border border-[var(--border)] bg-[var(--surface-panel)]/90 px-4 py-2 text-xs text-[var(--text-secondary)] sm:mx-4"
          >
            {String(dataLoadingStatus || 'Đang khởi tạo kho kiến thức cục bộ...')}
          </p>
        )}

        {operationProgress != null && Boolean(operationProgress.active) && (
          <div
            role="status"
            aria-live="polite"
            className="relative z-10 mx-3 mt-2 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)] px-4 py-2 text-xs text-[var(--text-primary)] sm:mx-4"
          >
            <div className="flex min-w-0 flex-1 items-center gap-2.5">
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--accent-light)]" aria-hidden="true" />
              <span className="truncate font-medium">{String(operationProgress.label || 'Đang xử lý dữ liệu...')}</span>
              {Number(operationProgress.total) > 0 && (
                <span className="font-mono-num shrink-0 text-[var(--text-secondary)]">
                  {Math.min(100, Math.round(((Number(operationProgress.processed) || 0) / Number(operationProgress.total)) * 100))}%
                </span>
              )}
            </div>
            {onCancelTransfer && (
              <button
                type="button"
                onClick={onCancelTransfer}
                className="rounded-md border border-[var(--border)] bg-[var(--surface-panel)] px-2 py-0.5 text-[11px] font-semibold text-[var(--text-secondary)] hover:bg-[var(--surface-hover)]"
              >
                Hủy
              </button>
            )}
          </div>
        )}

        <div
          ref={scrollContainerRef}
          onScroll={handleMessagesScroll}
          data-testid="chat-messages-area"
          className="chat-scroll relative z-10 min-h-0 flex-1 overflow-y-auto px-3 py-5 sm:px-6 sm:py-8"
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
                    onClick={() => onSendMessage(item.question || '')}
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
                        className="h-3.5 w-3.5 shrink-0 text-[var(--accent-light)] opacity-0 transition-[transform,opacity] duration-150 group-hover:translate-x-0.5 group-hover:opacity-100"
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
              {messages.map((message, index) => (
                <MessageBubble key={message.id ?? `msg-${index}`} message={message} onTeachQuestion={onTeachQuestion} />
              ))}

              {isTyping && (
                <div
                  role="status"
                  aria-live="polite"
                  data-testid="typing-indicator"
                  className="flex items-start gap-3"
                >
                  <div className="mt-0.5 shrink-0">
                    <DemiBrandMark size={36} shape="circle" />
                  </div>
                  <div className="demi-message-assistant flex items-center gap-2.5 rounded-[20px] rounded-tl-[6px] border px-5 py-3 text-xs font-medium text-[var(--text-secondary)]">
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
          promptHistory={promptHistory}
          onStopGenerating={onStopGenerating}
          isStreaming={isStreaming}
          isTyping={isTyping}
          disabled={isTyping || isDataLoading}
          onImportKnowledge={onImportKnowledge}
          onImportKnowledgePack={onImportKnowledgePack}
          knowledgeActionsDisabled={knowledgeActionsDisabled}
        />
      </main>
    </div>
  );
});

export default ChatWindow;


const TABS = [
  { id: 'knowledge', label: 'Kiến thức', Icon: BookOpen },
  { id: 'review', label: 'Rà soát', Icon: AlertTriangle },
  { id: 'unknown', label: 'Chưa biết', Icon: HelpCircle },
  { id: 'history', label: 'Lịch sử', Icon: Clock3 },
];

const EMPTY_PAGE_RECORDS: GenerationKnowledgeRecord[] = [];
const EMPTY_KEYWORDS: string[] = [];
const SEARCH_DEBOUNCE_MS = 300;
const GPU_TRANSITION_CLASS = 'transition-[transform,opacity] duration-150';
const conflictDiffCache = new WeakMap<object, ConflictDiffCacheEntry>();

// ---------------------------------------------------------------------------
// Knowledge-card helpers (diff cache, labels, filters, date formatting)
// ---------------------------------------------------------------------------

function getCachedConflictDiff(conflict: { existing?: { answer?: string } | null; entry?: { answer?: string } | null } | null | undefined) {
  const existingAnswer = conflict?.existing?.answer || '';
  const entryAnswer = conflict?.entry?.answer || '';
  if (conflict && typeof conflict === 'object') {
    const cached = conflictDiffCache.get(conflict);
    if (
      cached &&
      cached.existingAnswer === existingAnswer &&
      cached.entryAnswer === entryAnswer
    ) {
      return cached.diff;
    }
    const diff = computeTextDiff(existingAnswer, entryAnswer);
    conflictDiffCache.set(conflict, { existingAnswer, entryAnswer, diff });
    return diff;
  }
  return computeTextDiff(existingAnswer, entryAnswer);
}

const EXPORT_STAT_LABELS = [
  ['Gốc', 'original'],
  ['Đã học', 'learned'],
  ['Mới thêm', 'added'],
  ['Trùng xử lý', 'duplicates'],
  ['Xung đột', 'conflicts'],
  ['Bỏ qua', 'skipped'],
  ['Tổng hợp nhất', 'total'],
];

const SOURCE_FILTER_OPTIONS = [
  { id: 'learned', label: 'Đã học' },
  { id: 'all', label: 'Tất cả' },
  { id: 'custom', label: 'Tùy chỉnh' },
  { id: 'pack', label: 'Gói mở rộng' },
  { id: 'bundled', label: 'Đóng gói' },
];

const CATEGORY_LABELS: Record<string, string> = {
  general: 'Tổng hợp',
  programming: 'Lập trình',
  communication: 'Giao tiếp',
  traffic: 'Giao thông',
  science: 'Khoa học',
  language: 'Ngôn ngữ',
};

const BASE_CATEGORIES = ['general', 'programming', 'communication', 'traffic'];

function formatCategoryLabel(categoryId: string | null | undefined) {
  return CATEGORY_LABELS[categoryId ?? ''] || categoryId;
}

function formatSourceLabel(source: unknown) {
  return formatKnowledgeSourceLabel(source, 'short');
}

function isRecordEditable(item: { source?: unknown } | null | undefined) {
  return !item?.source || item.source === 'learned' || item.source === 'user_learning';
}

function matchesSourceFilter(item: { source?: unknown } | null | undefined, sourceFilter: unknown) {
  if (sourceFilter === 'all') return true;
  if (sourceFilter === 'learned') return isRecordEditable(item);
  return item?.source === sourceFilter;
}

const DiffTextSegments = memo(function DiffTextSegments({ segments, mode }: { segments: TextDiffSegment[]; mode: string }) {
  let offset = 0;
  return segments.map((segment) => {
    const segKey = `${segment.type}-${offset}-${segment.text.length}`;
    offset += segment.text.length;
    if (segment.type === 'removed' && (mode === 'before' || mode === 'unified')) {
      return (
        <mark
          key={segKey}
          className="rounded bg-[var(--danger-soft)] px-0.5 text-[var(--danger)] line-through decoration-[var(--danger)]"
        >
          {segment.text}
        </mark>
      );
    }
    if (segment.type === 'added' && (mode === 'after' || mode === 'unified')) {
      return (
        <mark
          key={segKey}
          className="rounded bg-[var(--success-soft)] px-0.5 font-medium text-[var(--success)]"
        >
          {segment.text}
        </mark>
      );
    }
    return <span key={segKey}>{segment.text}</span>;
  });
});

function buildUnifiedDiffSegments(beforeText: string, afterText: string) {
  const { beforeSegments, afterSegments } = computeTextDiff(beforeText, afterText);
  const unified: TextDiffSegment[] = [];
  let bi = 0;
  let ai = 0;
  while (bi < beforeSegments.length || ai < afterSegments.length) {
    const b = beforeSegments[bi];
    const a = afterSegments[ai];
    if (b && b.type === 'removed') {
      unified.push(b);
      bi += 1;
      continue;
    }
    if (a && a.type === 'added') {
      unified.push(a);
      ai += 1;
      continue;
    }
    if (b && a && b.type === 'same' && a.type === 'same') {
      unified.push(b);
      bi += 1;
      ai += 1;
      continue;
    }
    if (b) {
      unified.push(b);
      bi += 1;
    }
    if (a) {
      unified.push(a);
      ai += 1;
    }
  }
  return unified;
}

function formatDate(value: string | number | Date | null | undefined) {
  if (!value) return '';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleString('vi-VN');
}

function historyActionLabel(action: unknown) {
  switch (action) {
    case 'learn':
      return 'Học mới';
    case 'update':
      return 'Cập nhật';
    case 'edit':
      return 'Chỉnh sửa';
    case 'delete':
      return 'Xóa kiến thức';
    case 'clear':
      return 'Xóa toàn bộ';
    case 'restore':
      return 'Khôi phục';
    default:
      return 'Thay đổi';
  }
}

// ---------------------------------------------------------------------------
// Learning manager UI
// ---------------------------------------------------------------------------

const LearningManager = memo(function LearningManager({
  learned = [],
  unknown = [],
  history = [],
  reviewProposals = [],
  onResolveReview,
  onLoadVersions,
  onRestoreVersion,
  learningCount = 0,
  originalCount = 0,
  exportReview = null,
  exportProgress = null,
  pendingExportConfirm = null,
  onEdit,
  onDelete,
  onClearAll,
  onExport,
  onResolveExport,
  onCancelExport,
  onCancelExportJob,
  onConfirmPendingExport,
  onCancelPendingExport,
  onRestore,
  onDeleteHistoryEntry,
  onClearHistory,
  onExportBackup,
  onImportBackup,
  onExportStreamingBackup,
  onImportStreamingBackup,
  onLoadPage,
  learnedTotal,
  onInstallEmbeddingModel,
  onRemoveEmbeddingModel,
  embeddingState = { status: 'not-installed', progress: null, error: '' },
  llmState = { status: 'not-loaded', progress: null, error: '', modelId: '', device: null, dtype: null, cached: null },
  onLoadLLM,
  onUnloadLLM,
  onRemoveLLM,
  searchInputRef = null,
  focusSearchSignal = 0,
  backupProgress = null,
  backupNotice = null,
  onDismissBackupNotice = null,
  pendingBackupConfirm = null,
  onConfirmPendingBackup = null,
  onCancelPendingBackup = null,
}: {
  learned?: GenerationKnowledgeRecord[];
  unknown?: UnknownQuestionItem[];
  history?: LearningHistoryItem[];
  reviewProposals?: ReviewProposalItem[];
  onResolveReview?: (proposalId: string, decision: string) => unknown;
  onLoadVersions?: (recordId: string) => Promise<GenerationVersionRecord[]>;
  onRestoreVersion?: (version: GenerationVersionRecord) => Promise<unknown>;
  learningCount?: number;
  originalCount?: number;
  exportReview?: UnknownRecord | null;
  exportProgress?: UnknownRecord | null;
  pendingExportConfirm?: UnknownRecord | null;
  onEdit?: (id: string, patch: UnknownRecord) => void | Promise<unknown>;
  onDelete?: (id: string) => void | Promise<void>;
  onClearAll?: () => void | Promise<void>;
  onExport?: () => void;
  onResolveExport?: (decisions: unknown) => void | Promise<void>;
  onCancelExport?: () => void;
  onCancelExportJob?: () => void;
  onConfirmPendingExport?: (() => unknown) | null;
  onCancelPendingExport?: () => void;
  onRestore?: (snapshot: unknown) => void | Promise<void>;
  onDeleteHistoryEntry?: (index: number) => unknown;
  onClearHistory?: () => unknown;
  onExportBackup?: () => void;
  onImportBackup?: (event: unknown) => void;
  onExportStreamingBackup?: () => void;
  onImportStreamingBackup?: (event: unknown) => void;
  onLoadPage?: (options?: UnknownRecord) => Promise<{
    records?: GenerationKnowledgeRecord[];
    nextCursor?: string | null;
    hasMore?: boolean;
  }>;
  learnedTotal?: number;
  onInstallEmbeddingModel?: () => void | Promise<void>;
  onRemoveEmbeddingModel?: () => void | Promise<void>;
  embeddingState?: EmbeddingRuntimeState;
  llmState?: LLMRuntimeState;
  onLoadLLM?: () => void | Promise<void>;
  onUnloadLLM?: () => void | Promise<void>;
  onRemoveLLM?: () => void | Promise<void>;
  searchInputRef?: { current: HTMLInputElement | null } | null;
  focusSearchSignal?: number;
  backupProgress?: BackupProgressState;
  backupNotice?: BackupNotice | null;
  onDismissBackupNotice?: (() => void) | null;
  pendingBackupConfirm?: PendingBackup | null;
  onConfirmPendingBackup?: (() => unknown) | null;
  onCancelPendingBackup?: (() => void) | null;
}) {
  const [tab, setTab] = useState('knowledge');
  const [searchInput, setSearchInput] = useState('');
  const [debouncedQuery, setDebouncedQuery] = useState('');
  const [sourceFilter, setSourceFilter] = useState('learned');
  const [categoryFilter, setCategoryFilter] = useState('all');
  const [editing, setEditing] = useState<string | null>(null);
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState('');
  const [showEditPreview, setShowEditPreview] = useState(true);
  const [pageState, setPageState] = useState<{
    key: string | null;
    records: GenerationKnowledgeRecord[];
    nextCursor: string | null;
    hasMore: boolean;
    loading: boolean;
    error: string;
  }>({
    key: null,
    records: [],
    nextCursor: null,
    hasMore: false,
    loading: false,
    error: '',
  });
  const [pageRevision, setPageRevision] = useState(0);
  const pageRequestRef = useRef(0);
  const mountedRef = useRef(true);
  const mutationInFlightRef = useRef(false);
  const searchDebounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const localSearchInputRef = useRef<HTMLInputElement | null>(null);
  const activeSearchInputRef = searchInputRef || localSearchInputRef;
  const itemKeysRef = useRef(new WeakMap());
  const itemKeySequenceRef = useRef(0);
  const getStableItemKey = (item: unknown, prefix: string) => {
    if (!item || typeof item !== 'object') return `${prefix}-${String(item)}`;
    let key = itemKeysRef.current.get(item);
    if (!key) {
      key = `${prefix}-${++itemKeySequenceRef.current}`;
      itemKeysRef.current.set(item, key);
    }
    return key;
  };
  const [versionRecords, setVersionRecords] = useState<Record<string, GenerationVersionRecord[] | null>>({});
  const [versionLoading, setVersionLoading] = useState<Record<string, boolean>>({});
  const [versionErrors, setVersionErrors] = useState<Record<string, string>>({});
  const PAGE_SIZE = 50;

  const clearSearchDebounce = useCallback(() => {
    if (searchDebounceRef.current !== null) {
      clearTimeout(searchDebounceRef.current);
      searchDebounceRef.current = null;
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      clearSearchDebounce();
    };
  }, [clearSearchDebounce]);

  useEffect(() => {
    clearSearchDebounce();
    if (searchInput === debouncedQuery) return undefined;
    const timer = setTimeout(() => {
      searchDebounceRef.current = null;
      if (mountedRef.current) {
        setDebouncedQuery(searchInput);
      }
    }, SEARCH_DEBOUNCE_MS);
    searchDebounceRef.current = timer;
    return () => {
      clearTimeout(timer);
      if (searchDebounceRef.current === timer) {
        searchDebounceRef.current = null;
      }
    };
  }, [searchInput, debouncedQuery, clearSearchDebounce]);

  const pageKey = `${debouncedQuery}::${sourceFilter}::${categoryFilter}`;
  const buildPageRequest = useCallback((afterId: string | null = null) => {
    const params: { query: string; limit: number; afterId: string | null; source?: string; categoryId?: string } = { query: debouncedQuery, limit: PAGE_SIZE, afterId };
    if (sourceFilter !== 'learned') params.source = sourceFilter;
    if (categoryFilter !== 'all') params.categoryId = categoryFilter;
    return params;
  }, [debouncedQuery, sourceFilter, categoryFilter]);

  const pageStateMatchesQuery = pageState.key === pageKey;
  const pageRecords = pageStateMatchesQuery ? pageState.records : EMPTY_PAGE_RECORDS;
  const pageCursor = pageStateMatchesQuery ? pageState.nextCursor : null;
  const pageHasMore = pageStateMatchesQuery && pageState.hasMore;
  const pageLoading = Boolean(onLoadPage) &&
    (!pageStateMatchesQuery || pageState.loading);
  const pageError = pageStateMatchesQuery ? pageState.error : '';

  const [lastFocusSignal, setLastFocusSignal] = useState(0);
  if (focusSearchSignal !== lastFocusSignal) {
    setLastFocusSignal(focusSearchSignal);
    if (focusSearchSignal > 0) {
      setTab('knowledge');
      setEditing(null);
    }
  }

  useEffect(() => {
    if (!focusSearchSignal) return undefined;
    if (typeof requestAnimationFrame === 'function') {
      const id = requestAnimationFrame(() => activeSearchInputRef.current?.focus());
      return () => cancelAnimationFrame(id);
    }
    activeSearchInputRef.current?.focus();
    return undefined;
  }, [focusSearchSignal, activeSearchInputRef]);

  useEffect(() => {
    if (!onLoadPage) return undefined;
    let cancelled = false;
    const requestId = ++pageRequestRef.current;

    onLoadPage(buildPageRequest(null))
      .then((page) => {
        if (cancelled || !mountedRef.current || pageRequestRef.current !== requestId) return;
        setPageState({
          key: pageKey,
          records: page.records || [],
          nextCursor: page.nextCursor || null,
          hasMore: Boolean(page.hasMore),
          loading: false,
          error: '',
        });
      })
      .catch((error) => {
        if (cancelled || !mountedRef.current || pageRequestRef.current !== requestId) return;
        setPageState({
          key: pageKey,
          records: [],
          nextCursor: null,
          hasMore: false,
          loading: false,
          error: formatErrorMessage(error, 'Không tải được kiến thức.'),
        });
      });

    return () => {
      cancelled = true;
      pageRequestRef.current += 1;
    };
  }, [pageKey, buildPageRequest, onLoadPage, pageRevision]);

  const loadMore = useCallback(async () => {
    if (!onLoadPage || !pageHasMore || pageLoading || !pageCursor) return;
    const requestId = pageRequestRef.current;
    setPageState((current) => current.key === pageKey
      ? { ...current, loading: true, error: '' }
      : current);
    try {
      const page = await onLoadPage(buildPageRequest(pageCursor));
      if (!mountedRef.current || pageRequestRef.current !== requestId) return;
      setPageState((current) => {
        if (current.key !== pageKey) return current;
        const knownIds = new Set(current.records.map((item) => item.id));
        return {
          ...current,
          records: [...current.records, ...(page.records || []).filter((item) => !knownIds.has(item.id))],
          nextCursor: page.nextCursor || null,
          hasMore: Boolean(page.hasMore),
          loading: false,
          error: '',
        };
      });
    } catch (error) {
      if (!mountedRef.current || pageRequestRef.current !== requestId) return;
      setPageState((current) => current.key === pageKey
        ? {
          ...current,
          loading: false,
          error: formatErrorMessage(error, 'Không tải thêm được kiến thức.'),
        }
        : current);
    }
  }, [onLoadPage, pageHasMore, pageLoading, pageCursor, pageKey, buildPageRequest]);

  const filtered = useMemo(() => {
    if (onLoadPage) return pageRecords;

    const normalizedQuery = normalizeSearchText(debouncedQuery);
    return learned.filter((item) => {
      if (!matchesSourceFilter(item, sourceFilter)) return false;
      if (categoryFilter !== 'all' && !matchesRecordCategory(item, categoryFilter)) return false;
      if (!normalizedQuery) return true;
      const searchableText = [
        item.question,
        item.answer,
        ...(Array.isArray(item.keywords) ? item.keywords : []),
      ].join(' ');
      return normalizeSearchText(searchableText).includes(normalizedQuery);
    });
  }, [learned, debouncedQuery, sourceFilter, categoryFilter, onLoadPage, pageRecords]);

  const availableCategories = useMemo(() => {
    const categories = new Set(BASE_CATEGORIES);
    for (const item of pageRecords) categories.add(getRecordCategory(item));
    for (const item of learned) categories.add(getRecordCategory(item));
    if (categoryFilter !== 'all') categories.add(categoryFilter);
    return [...categories];
  }, [pageRecords, learned, categoryFilter]);

  const hasActiveFilter = Boolean(searchInput.trim() || debouncedQuery.trim()) ||
    sourceFilter !== 'learned' ||
    categoryFilter !== 'all';

  const previewKeywords = useMemo(
    () => (editing ? normalizeRecordKeywords([], { fallbackText: question }) : EMPTY_KEYWORDS),
    [editing, question],
  );

  const handleSearchChange = useCallback((event: ChangeEvent<HTMLInputElement>) => {
    const nextValue = event.target.value;
    setSearchInput(nextValue);
    if (nextValue === '') {
      clearSearchDebounce();
      setDebouncedQuery('');
    }
  }, [clearSearchDebounce]);

  const handleSearchKeyDown = useCallback((event: ReactKeyboardEvent<HTMLInputElement>) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      clearSearchDebounce();
      setDebouncedQuery(searchInput);
    }
  }, [clearSearchDebounce, searchInput]);

  const handleClearSearch = useCallback(() => {
    clearSearchDebounce();
    setSearchInput('');
    setDebouncedQuery('');
  }, [clearSearchDebounce]);

  const handleResetFilters = useCallback(() => {
    clearSearchDebounce();
    setSearchInput('');
    setDebouncedQuery('');
    setSourceFilter('learned');
    setCategoryFilter('all');
  }, [clearSearchDebounce]);

  const refreshActivePage = useCallback(() => {
    if (onLoadPage && mountedRef.current) {
      setPageRevision((revision) => revision + 1);
    }
  }, [onLoadPage]);

  const startEdit = useCallback((item: GenerationKnowledgeRecord) => {
    setEditing(item.id);
    setQuestion(item.question);
    setAnswer(item.answer);
  }, []);

  const cancelEdit = useCallback(() => {
    setEditing(null);
  }, []);

  const toggleEditPreview = useCallback(() => {
    setShowEditPreview((prev) => !prev);
  }, []);

  const runMutation = useCallback(<T,>(action: () => T | Promise<T>, afterSuccess?: (result: T) => void) => {
    if (mutationInFlightRef.current) return Promise.resolve(undefined);
    mutationInFlightRef.current = true;
    let isAsync = false;
    try {
      const result = action();
      if (result && typeof (result as { then?: unknown }).then === 'function') {
        isAsync = true;
        return Promise.resolve(result as Promise<T>)
          .then((awaited) => {
            if (mountedRef.current) afterSuccess?.(awaited);
            return awaited;
          })
          .finally(() => {
            mutationInFlightRef.current = false;
          });
      }
      if (mountedRef.current) afterSuccess?.(result as T);
      return Promise.resolve(result as T);
    } finally {
      if (!isAsync) {
        mutationInFlightRef.current = false;
      }
    }
  }, []);

  const saveEdit = useCallback(() => {
    if (!editing || !question.trim() || !answer.trim()) return Promise.resolve();
    return runMutation(
      () => onEdit?.(editing, {
        question: question.trim(),
        answer: answer.trim(),
      }),
      (saved) => {
        if (saved === false) return;
        setEditing(null);
        refreshActivePage();
      },
    );
  }, [question, answer, onEdit, editing, refreshActivePage, runMutation]);

  const deleteItem = useCallback((id: string) => {
    if (mutationInFlightRef.current) return Promise.resolve();
    if (!window.confirm('Xóa kiến thức này?')) return Promise.resolve();
    return runMutation(() => onDelete?.(id), () => {
      refreshActivePage();
    });
  }, [onDelete, refreshActivePage, runMutation]);

  const clearAll = useCallback(() => {
    if (mutationInFlightRef.current) return Promise.resolve();
    if (!window.confirm('Xóa toàn bộ kiến thức đã học và câu hỏi chưa biết? Lịch sử học được giữ lại để có thể xem và khôi phục.')) {
      return Promise.resolve();
    }
    return runMutation(() => onClearAll?.(), () => {
      refreshActivePage();
    });
  }, [onClearAll, refreshActivePage, runMutation]);

  const removeEmbeddingModel = useCallback(async () => {
    if (window.confirm('Gỡ mô hình embedding và chỉ mục vector pretrained? Kiến thức của bạn vẫn được giữ nguyên.')) {
      await onRemoveEmbeddingModel?.();
    }
  }, [onRemoveEmbeddingModel]);

  const toggleVersions = useCallback(async (recordId: string) => {
    if (versionRecords[recordId]) {
      setVersionRecords((current) => ({ ...current, [recordId]: null }));
      return;
    }
    if (!onLoadVersions) return;
    setVersionLoading((current) => ({ ...current, [recordId]: true }));
    setVersionErrors((current) => ({ ...current, [recordId]: '' }));
    try {
      const versions = await onLoadVersions(recordId);
      if (!mountedRef.current) return;
      setVersionRecords((current) => ({ ...current, [recordId]: versions }));
    } catch (error) {
      if (!mountedRef.current) return;
      setVersionErrors((current) => ({
        ...current,
        [recordId]: formatErrorMessage(error, 'Không tải được lịch sử phiên bản.'),
      }));
    } finally {
      if (mountedRef.current) {
        setVersionLoading((current) => ({ ...current, [recordId]: false }));
      }
    }
  }, [onLoadVersions, versionRecords]);

  const handleRestoreVersionItem = useCallback((recordId: string, version: GenerationVersionRecord) => {
    if (!onRestoreVersion || mutationInFlightRef.current) return Promise.resolve();
    if (!window.confirm('Khôi phục nội dung này thành một phiên bản mới? Các phiên bản hiện có vẫn được giữ lại.')) {
      return Promise.resolve();
    }
    setVersionErrors((current) => ({ ...current, [recordId]: '' }));
    return runMutation(async () => {
      try {
        const restored = await onRestoreVersion(version);
        if (!restored || !mountedRef.current) return;
        if (onLoadVersions) {
          const nextVersions = await onLoadVersions(recordId);
          if (!mountedRef.current) return;
          setVersionRecords((current) => ({ ...current, [recordId]: nextVersions }));
        }
        refreshActivePage();
      } catch (error) {
        if (!mountedRef.current) return;
        setVersionErrors((current) => ({
          ...current,
          [recordId]: formatErrorMessage(error, 'Không thể khôi phục phiên bản.'),
        }));
      }
    });
  }, [onRestoreVersion, onLoadVersions, refreshActivePage, runMutation]);

  const handleResolveReviewProposal = useCallback(async (proposalId: string, decision: string) => {
    const resolved = await onResolveReview?.(proposalId, decision);
    if (decision === 'accept' && resolved) {
      refreshActivePage();
    }
    return resolved;
  }, [onResolveReview, refreshActivePage]);

  const handleRestoreHistorySnapshot = useCallback((beforeSnapshot: unknown) => {
    if (mutationInFlightRef.current) return Promise.resolve();
    if (!window.confirm('Khôi phục trạng thái kiến thức trước thay đổi này?')) return Promise.resolve();
    return runMutation(() => onRestore?.(beforeSnapshot), () => {
      refreshActivePage();
    });
  }, [onRestore, refreshActivePage, runMutation]);

  const handleDeleteHistoryItem = useCallback((index: number) => {
    if (window.confirm('Xóa mục lịch sử này? Dữ liệu kiến thức hiện tại không bị ảnh hưởng.')) {
      onDeleteHistoryEntry?.(index);
    }
  }, [onDeleteHistoryEntry]);

  useEffect(() => {
    if (!onCancelExport) return undefined;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onCancelExport();
      }
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [onCancelExport]);

  const handleOverlayClick = useCallback((event: ReactMouseEvent<HTMLElement>) => {
    if (event.target === event.currentTarget) onCancelExport?.();
  }, [onCancelExport]);

  const handleSelectTab = useCallback((nextTab: string) => {
    setTab(nextTab);
    setEditing(null);
  }, []);

  const handleSelectSourceFilter = useCallback((nextSource: string) => {
    setSourceFilter(nextSource);
    setEditing(null);
  }, []);

  const handleCategoryChange = useCallback((event: ChangeEvent<HTMLSelectElement>) => {
    setCategoryFilter(event.target.value);
    setEditing(null);
  }, []);

  const handleRemoveLLMClick = useCallback(() => {
    if (window.confirm('Xóa mô hình Gemma 3 270M ONNX (gemma-3-270m-it-ONNX) khỏi trình duyệt? Mô hình tìm kiếm và kho kiến thức sẽ được giữ nguyên.')) {
      onRemoveLLM?.();
    }
  }, [onRemoveLLM]);

  const handleClearHistoryClick = useCallback(() => {
    if (window.confirm('Xóa toàn bộ lịch sử học? Kiến thức đã học và câu hỏi chưa biết sẽ không bị ảnh hưởng.')) {
      onClearHistory?.();
    }
  }, [onClearHistory]);

  return (
    <section
      className="demi-learning-overlay fixed inset-0 z-[60] flex items-stretch justify-end"
      role="dialog"
      aria-modal="true"
      aria-label="Quản lý kiến thức học được"
      onClick={handleOverlayClick}
    >
      <div className="demi-learning-panel flex h-full w-full max-w-2xl flex-col overflow-hidden shadow-2xl">
        <header className="flex shrink-0 items-center justify-between border-b border-[var(--border)] bg-[var(--surface-panel)] px-4 py-3 sm:px-6 sm:py-4">
          <div>
            <h2 className="font-display text-lg font-bold tracking-tight text-[var(--text-primary)]">
              Quản lý học tập
            </h2>
            <p className="text-xs text-[var(--text-muted)]">
              Kho kiến thức, mô hình AI và sao lưu cục bộ trên thiết bị
            </p>
          </div>
          <button
            type="button"
            onClick={onCancelExport}
            aria-label="Đóng"
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--border)] bg-[var(--surface-raised)] text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
          >
            <X size={18} />
          </button>
        </header>

        <nav
          aria-label="Các mục quản lý học tập"
          className="flex gap-1.5 overflow-x-auto border-b border-[var(--border)] bg-[var(--surface-panel)]/45 px-3 py-2.5 [scrollbar-width:none] sm:px-5 [&::-webkit-scrollbar]:hidden"
        >
          {TABS.map(({ id, label, Icon }) => (
            <button
              key={id}
              type="button"
              aria-current={tab === id ? 'page' : undefined}
              onClick={() => handleSelectTab(id)}
              className={
                'flex min-h-10 min-w-[4.5rem] shrink-0 flex-1 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-2 text-xs font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] sm:px-3 sm:text-sm ' +
                (tab === id
                  ? 'border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--text-primary)]'
                  : 'border border-transparent text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] hover:text-[var(--text-primary)]')
              }
            >
              <Icon size={15} className="shrink-0" />
              <span>{label}</span>
              <span className="font-mono-num shrink-0 text-[11px] opacity-75">
                {id === 'knowledge'
                  ? (learnedTotal ?? learned.length)
                  : id === 'review'
                    ? reviewProposals.length
                  : id === 'unknown'
                    ? unknown.length
                    : history.length}
              </span>
            </button>
          ))}
        </nav>

        <div className="chat-scroll min-h-0 flex-1 overflow-y-auto p-4 pb-[max(1rem,env(safe-area-inset-bottom))] sm:p-6">
          {tab === 'knowledge' && (
            <>
              <section className="mb-4 rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)] p-4" aria-label="Quản lý mô hình AI sinh văn bản">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-[min(100%,15rem)] flex-1">
                    <h3 className="flex items-center gap-2 text-sm font-semibold text-[var(--text-primary)]">
                      <span>Mô hình AI hội thoại</span>
                      {(llmState.status === 'loading' || llmState.status === 'generating') && (
                        <Loader2 size={14} className="animate-spin text-[var(--accent-light)]" aria-hidden="true" />
                      )}
                    </h3>
                    <p className="mt-1 text-xs text-[var(--text-secondary)]">{LLM_MODEL_CATALOG[0].label} · sinh câu trả lời · WebGPU hoặc WASM</p>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {llmState.status === 'loaded' || llmState.status === 'generating' ? (
                      <button type="button" onClick={onUnloadLLM} disabled={llmState.status === 'generating'} className="rounded-lg border border-[var(--accent-border)] bg-[var(--surface-panel)] px-3 py-2 text-xs font-semibold text-[var(--text-primary)] transition-colors hover:bg-[var(--surface-hover)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:opacity-50">Giải phóng RAM</button>
                    ) : (
                      <button type="button" onClick={onLoadLLM} disabled={!onLoadLLM || ['loading', 'removing'].includes(llmState.status)} className="rounded-lg bg-[var(--accent-strong)] px-3 py-2 text-xs font-semibold text-white transition-colors hover:bg-[var(--accent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-50">{llmState.status === 'loading' ? 'Đang nạp…' : 'Nạp mô hình AI'}</button>
                    )}
                    <button type="button" onClick={handleRemoveLLMClick} disabled={!onRemoveLLM || ['loading', 'generating', 'removing'].includes(llmState.status)} className="rounded-lg border border-[var(--danger-border)] bg-[var(--surface-panel)] px-3 py-2 text-xs font-semibold text-[var(--danger)] transition-colors hover:bg-[var(--danger-soft)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)] disabled:cursor-not-allowed disabled:opacity-50">Xóa mô hình gemma-3-270m-it-ONNX</button>
                  </div>
                </div>
                <p className="mt-2.5 text-xs leading-relaxed text-[var(--text-muted)]">{LLM_MODEL_CATALOG[0].description} Model chỉ được nạp khi bạn yêu cầu. Xóa mô hình không xóa kho kiến thức hay mô hình tìm kiếm.</p>
                <div className="mt-2.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[var(--text-secondary)]">
                  <span>Trạng thái: {({ 'not-loaded': 'Chưa nạp', loading: 'Đang nạp', loaded: 'Sẵn sàng', generating: 'Đang trả lời', removing: 'Đang xóa', error: 'Có lỗi' } as Record<string, string>)[llmState.status] || llmState.status}</span>
                  {llmState.device && <span>Backend: {llmState.device === 'webgpu' ? 'WebGPU' : 'WASM'}</span>}
                  {llmState.dtype && <span>Định dạng: {llmState.dtype}</span>}
                  {llmState.cached !== null && <span>{llmState.cached ? 'Nguồn: cache trình duyệt' : 'Nguồn: tải mới'}</span>}
                </div>
                {llmState.progress && (
                  <div className="mt-3">
                    <div className="mb-1 flex justify-between text-xs text-[var(--text-secondary)]">
                      <span>{llmState.progress.status || 'Đang xử lý model'}</span>
                      <span className="font-mono-num">{Number.isFinite(llmState.progress.progress) ? Math.round(llmState.progress.progress ?? 0) + '%' : '…'}</span>
                    </div>
                    {Number.isFinite(llmState.progress.progress) && (
                      <ProgressBar value={llmState.progress.progress} fillClassName="bg-[var(--accent)] transition-transform duration-200" />
                    )}
                  </div>
                )}
                {llmState.error && <p role="alert" className="mt-2 text-xs text-[var(--danger)]">{llmState.error}</p>}
              </section>
              <div className="mb-4 rounded-xl border border-[var(--accent-alt-border)] bg-[var(--accent-alt-soft)] p-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="min-w-[min(100%,15rem)] flex-1">
                    <h3 className="flex items-center gap-2 text-sm font-semibold text-[var(--text-primary)]">
                      <span>Mô hình tìm kiếm ngữ nghĩa</span>
                      {['downloading', 'indexing'].includes(embeddingState.status) && (
                        <Loader2 size={14} className="animate-spin text-[var(--accent-alt)]" aria-hidden="true" />
                      )}
                    </h3>
                    <p className="mt-1 text-xs text-[var(--text-secondary)]">
                      Granite Multilingual R2 · ONNX INT8 · 384 chiều · tải khoảng 98 MB
                    </p>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={onInstallEmbeddingModel}
                      disabled={!onInstallEmbeddingModel || ['downloading', 'indexing', 'removing'].includes(embeddingState.status)}
                      className="rounded-lg bg-[var(--accent-alt-strong)] px-3 py-2 text-xs font-semibold text-white transition-colors hover:bg-[var(--accent-alt)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-alt)] disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      {embeddingState.status === 'ready'
                        ? 'Cập nhật / lập lại chỉ mục'
                        : embeddingState.status === 'downloading'
                          ? 'Đang tải mô hình…'
                          : embeddingState.status === 'indexing'
                            ? 'Đang tạo chỉ mục…'
                            : embeddingState.status === 'removing'
                              ? 'Đang gỡ mô hình…'
                              : 'Tải và cài mô hình'}
                    </button>
                    {['ready', 'error'].includes(embeddingState.status) && (
                      <button
                        type="button"
                        onClick={removeEmbeddingModel}
                        disabled={!onRemoveEmbeddingModel}
                        className="flex items-center gap-1 rounded-lg border border-[var(--danger-border)] bg-[var(--surface-panel)] px-3 py-2 text-xs font-semibold text-[var(--danger)] transition-colors hover:bg-[var(--danger-soft)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)] disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        <Trash2 size={14} />
                        Gỡ mô hình
                      </button>
                    )}
                  </div>
                </div>
                {embeddingState.progress?.stage === 'download' && Number.isFinite(embeddingState.progress.progress) && (
                  <div className="mt-3">
                    <div className="mb-1 flex justify-between text-xs text-[var(--text-secondary)]">
                      <span>Đang tải tài nguyên mô hình</span>
                      <span className="font-mono-num">{Math.round(embeddingState.progress.progress ?? 0)}%</span>
                    </div>
                    <ProgressBar value={embeddingState.progress.progress} fillClassName="bg-[var(--accent-alt)]" />
                  </div>
                )}
                {embeddingState.progress?.stage === 'index' && (
                  <p className="font-mono-num mt-2 text-xs text-[var(--text-secondary)]">
                    Đã lập chỉ mục {formatLocaleCount(embeddingState.progress?.processed)} / {formatLocaleCount(embeddingState.progress?.total)} bản ghi
                  </p>
                )}
                {embeddingState.progress?.stage === 'remove-index' && (
                  <p className="font-mono-num mt-2 text-xs text-[var(--text-secondary)]">
                    Đang gỡ chỉ mục {formatLocaleCount(embeddingState.progress?.processed)} / {formatLocaleCount(embeddingState.progress?.total)} bản ghi
                  </p>
                )}
                {embeddingState.status === 'ready' && (
                  <p className="mt-2 text-xs text-[var(--success)]">
                    Đã lưu mô hình trong cache trình duyệt và lập chỉ mục vector pretrained.
                  </p>
                )}
                {embeddingState.error && (
                  <p role="alert" className="mt-2 text-xs text-[var(--danger)]">{embeddingState.error}</p>
                )}
              </div>

              <div className="mb-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
                <StatCard label="Kiến thức gốc" value={originalCount} />
                <StatCard label="Đã học" value={learnedTotal ?? learned.length} />
                <StatCard label="Câu hỏi chưa biết" value={unknown.length} />
                <StatCard label="Tổng lượt học" value={learningCount} />
              </div>

              <div className="mb-3 space-y-2.5">
                <label htmlFor="learning-knowledge-search" className="demi-learning-card flex items-center gap-2 rounded-xl border px-3 focus-within:border-[var(--accent-border)] focus-within:ring-2 focus-within:ring-[var(--accent)]/20">
                  <Search size={16} className="text-[var(--accent-light)]" />
                  <input
                    ref={activeSearchInputRef}
                    id="learning-knowledge-search"
                    name="learningKnowledgeSearch"
                    type="search"
                    value={searchInput}
                    onChange={handleSearchChange}
                    onKeyDown={handleSearchKeyDown}
                    placeholder="Tìm câu hỏi, câu trả lời, từ khóa..."
                    aria-label="Tìm kiếm kiến thức"
                    className="h-10 min-w-0 flex-1 bg-transparent text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] outline-none"
                  />
                  {searchInput && (
                    <button
                      type="button"
                      onClick={handleClearSearch}
                      aria-label="Xóa từ khóa tìm kiếm"
                      className={`rounded p-1 text-[var(--text-muted)] hover:bg-[var(--surface-hover)] hover:text-[var(--text-primary)] ${GPU_TRANSITION_CLASS}`}
                    >
                      <X size={14} />
                    </button>
                  )}
                </label>

                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap gap-1" role="group" aria-label="Lọc theo nguồn kiến thức">
                    {SOURCE_FILTER_OPTIONS.map((option) => (
                      <button
                        key={option.id}
                        type="button"
                        aria-pressed={sourceFilter === option.id}
                        onClick={() => handleSelectSourceFilter(option.id)}
                        className={
                          `rounded-lg border px-2.5 py-1 text-xs font-medium ${GPU_TRANSITION_CLASS} active:scale-[0.98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] ` +
                          (sourceFilter === option.id
                            ? 'border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--text-primary)]'
                            : 'border-[var(--border)] bg-[var(--surface-raised)]/50 text-[var(--text-secondary)] hover:opacity-90')
                        }
                      >
                        {option.label}
                      </button>
                    ))}
                  </div>

                  <div className="flex items-center gap-2">
                    <select
                      id="learning-category-filter"
                      name="learningCategoryFilter"
                      aria-label="Lọc theo danh mục"
                      value={categoryFilter}
                      onChange={handleCategoryChange}
                      className="h-8 rounded-lg border border-[var(--border-strong)] bg-[var(--surface-main)] px-2.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                    >
                      <option value="all">Tất cả danh mục</option>
                      {availableCategories.map((categoryId) => (
                        <option key={categoryId} value={categoryId}>
                          {formatCategoryLabel(categoryId)}
                        </option>
                      ))}
                    </select>
                    {hasActiveFilter && (
                      <button
                        type="button"
                        onClick={handleResetFilters}
                        className={`rounded-lg border border-[var(--border)] px-2 py-1 text-xs text-[var(--text-muted)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS}`}
                      >
                        Đặt lại
                      </button>
                    )}
                  </div>
                </div>
              </div>

              {pageError && <p role="alert" className="mb-3 rounded-lg border border-[var(--danger-border)] bg-[var(--danger-soft)] p-3 text-sm text-[var(--danger)]">{pageError}</p>}
              {pageLoading && filtered.length === 0 ? (
                <EmptyState>Đang tải kiến thức...</EmptyState>
              ) : filtered.length === 0 ? (
                <EmptyState>Chưa có kiến thức phù hợp.</EmptyState>
              ) : (
                <div className="space-y-3">
                  {filtered.map((item) => {
                    const isItemEditing = editing === item.id;
                    return (
                      <KnowledgeItem
                        key={item.id}
                        item={item}
                        isEditing={isItemEditing}
                        editQuestion={isItemEditing ? question : ''}
                        editAnswer={isItemEditing ? answer : ''}
                        showEditPreview={isItemEditing ? showEditPreview : false}
                        previewKeywords={isItemEditing ? previewKeywords : EMPTY_KEYWORDS}
                        versions={versionRecords[item.id] ?? null}
                        isVersionLoading={Boolean(versionLoading[item.id])}
                        versionError={versionErrors[item.id] || ''}
                        canLoadVersions={Boolean(onLoadVersions)}
                        canRestoreVersion={Boolean(onRestoreVersion)}
                        onStartEdit={startEdit}
                        onCancelEdit={cancelEdit}
                        onEditQuestionChange={setQuestion}
                        onEditAnswerChange={setAnswer}
                        onToggleEditPreview={toggleEditPreview}
                        onSaveEdit={saveEdit}
                        onDelete={deleteItem}
                        onToggleVersions={toggleVersions}
                        onRestoreVersionItem={handleRestoreVersionItem}
                      />
                    );
                  })}
                </div>
              )}
              {onLoadPage && pageHasMore && (
                <div className="mt-4 flex justify-center">
                  <button type="button" onClick={loadMore} disabled={pageLoading} className={`rounded-lg border border-[var(--border)] bg-[var(--surface-panel)] px-4 py-2 text-sm font-semibold text-[var(--text-secondary)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:opacity-50`}>
                    {pageLoading ? 'Đang tải...' : 'Tải thêm kiến thức'}
                  </button>
                </div>
              )}

              <div className="mt-5 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={onExport}
                  disabled={Boolean(exportProgress?.active || backupProgress?.active)}
                  className={`inline-flex items-center gap-2 rounded-lg bg-[var(--accent-strong)] px-4 py-2.5 text-sm font-semibold text-white hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-60`}
                >
                  <Download size={16} />
                  {exportProgress?.active ? 'Đang xuất JSON...' : 'Export JSON'}
                </button>
                <button type="button" onClick={onExportBackup} disabled={Boolean(backupProgress?.active)} className={`inline-flex items-center gap-2 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-4 py-2.5 text-sm font-semibold text-[var(--text-primary)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:opacity-60`}>Export Backup</button>
                <button type="button" onClick={onImportBackup} disabled={Boolean(backupProgress?.active)} className={`inline-flex items-center gap-2 rounded-lg border border-[var(--accent-border)] bg-[var(--surface-panel)] px-4 py-2.5 text-sm font-semibold text-[var(--text-secondary)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:opacity-60`}>Import Backup</button>
                <button type="button" onClick={onExportStreamingBackup} disabled={Boolean(backupProgress?.active)} className={`inline-flex items-center gap-2 rounded-lg border border-[var(--success-border)] bg-[var(--success-soft)] px-4 py-2.5 text-sm font-semibold text-[var(--success)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--success)] disabled:opacity-60`}>Export Streaming</button>
                <button type="button" onClick={onImportStreamingBackup} disabled={Boolean(backupProgress?.active)} className={`inline-flex items-center gap-2 rounded-lg border border-[var(--success-border)] bg-[var(--surface-panel)] px-4 py-2.5 text-sm font-semibold text-[var(--success)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--success)] disabled:opacity-60`}>Import Streaming</button>
                <button
                  type="button"
                  onClick={clearAll}
                  className={`inline-flex items-center gap-2 rounded-lg border border-[var(--danger-border)] bg-[var(--surface-panel)] px-4 py-2.5 text-sm font-semibold text-[var(--danger)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)]`}
                >
                  <Trash2 size={16} />
                  Xóa toàn bộ
                </button>
              </div>

              {backupNotice && (
                <section
                  role="status"
                  aria-live="polite"
                  aria-label="Thông báo cảnh báo backup"
                  className="mt-4 flex items-start gap-2.5 rounded-xl border border-[var(--warning-border)] bg-[var(--warning-soft)] px-3.5 py-3 text-xs text-[var(--text-primary)]"
                >
                  <AlertTriangle size={16} className="mt-0.5 shrink-0 text-[var(--warning)]" aria-hidden="true" />
                  <div className="min-w-0 flex-1">
                    <p className="font-semibold text-[var(--warning)]">
                      {backupNotice.title || 'Lưu ý nhẹ khi xuất backup'}
                    </p>
                    <p className="mt-0.5 leading-relaxed text-[var(--text-secondary)]">
                      {backupNotice.message}
                    </p>
                  </div>
                  {onDismissBackupNotice && (
                    <button
                      type="button"
                      onClick={onDismissBackupNotice}
                      aria-label="Đóng thông báo backup"
                      className={`rounded p-1 text-[var(--text-muted)] hover:opacity-90 ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]`}
                    >
                      <X size={14} />
                    </button>
                  )}
                </section>
              )}
            </>
          )}

          {tab === 'review' && (
            <div className="space-y-3">
              {reviewProposals.length ? reviewProposals.map((proposal) => (
                <ReviewProposalCard
                  key={proposal.proposalId}
                  proposal={proposal}
                  onResolve={handleResolveReviewProposal}
                />
              )) : <EmptyState>Không có đề xuất nào đang chờ rà soát.</EmptyState>}
            </div>
          )}

          {tab === 'unknown' && (
            <div className="space-y-3">
              {unknown.length ? (
                unknown.map((item) => (
                  <UnknownQuestionCard
                    key={getStableItemKey(item, 'unknown')}
                    item={item}
                  />
                ))
              ) : (
                <EmptyState>Chưa ghi nhận câu hỏi chưa biết.</EmptyState>
              )}
            </div>
          )}

          {tab === 'history' && (
            <div className="space-y-3">
              {history.length > 0 && (
                <div className="flex justify-end">
                  <button
                    type="button"
                    onClick={handleClearHistoryClick}
                    className={`inline-flex items-center gap-2 rounded-lg border border-[var(--danger-border)] bg-[var(--surface-panel)] px-3 py-2 text-xs font-semibold text-[var(--danger)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)]`}
                  >
                    <Trash2 size={14} />
                    Xóa toàn bộ lịch sử
                  </button>
                </div>
              )}
              {history.length ? (
                history.map((item, index) => (
                  <HistoryItemCard
                    key={getStableItemKey(item, 'history')}
                    item={item}
                    index={index}
                    onDeleteHistoryItem={handleDeleteHistoryItem}
                    onRestoreHistorySnapshot={handleRestoreHistorySnapshot}
                  />
                ))
              ) : (
                <EmptyState>Lịch sử học đã được xóa hoặc chưa có thao tác nào.</EmptyState>
              )}
            </div>
          )}

          {(exportProgress?.active || backupProgress?.active) && (
            <ExportProgressBanner
              progress={exportProgress?.active ? exportProgress : backupProgress}
              onCancel={exportProgress?.active ? onCancelExportJob : undefined}
            />
          )}

          {pendingBackupConfirm && (
            <PendingBackupConfirmCard
              pending={pendingBackupConfirm}
              busy={Boolean(backupProgress?.active)}
              onConfirm={onConfirmPendingBackup}
              onCancel={onCancelPendingBackup}
            />
          )}

          {pendingExportConfirm && !exportReview && (
            <PendingExportConfirmCard
              pending={pendingExportConfirm}
              busy={Boolean(exportProgress?.active)}
              onConfirm={onConfirmPendingExport}
              onCancel={onCancelPendingExport}
            />
          )}

          {exportReview && (
            <ExportConflictReview
              key={String(exportReview.reviewSessionId || 'default')}
              review={exportReview}
              busy={Boolean(exportProgress?.active)}
              onResolve={onResolveExport}
              onCancel={onCancelExport}
            />
          )}
        </div>
      </div>
    </section>
  );
});

export { LearningManager };

// ---------------------------------------------------------------------------
// Learning state snapshot helpers & useLearningManagement hook
// ---------------------------------------------------------------------------

async function loadLearnedKnowledgeOverview() {
  const [page, total] = await Promise.all([
    getLearnedKnowledgePage({ limit: 50 }),
    getLearnedKnowledgeCount(),
  ]);
  return { records: page.records, total };
}

function getStoredLearningCount() {
  const count = Number(loadLearningSettings().learningCount);
  return Number.isSafeInteger(count) && count >= 0 ? count : 0;
}

const COMPACT_SNAPSHOT_IGNORED_FIELDS = [
  'normalizedQuestion',
  'normalizedAliases',
  'vectorKeys',
  'pretrainedVector',
  'pretrainedEmbedding',
];

function toCompactSnapshotEntries(records: GenerationKnowledgeRecord[] = []) {
  return records.map((record) => stripDerivedRecordFields(record, COMPACT_SNAPSHOT_IGNORED_FIELDS));
}

async function createAuthoritativeLearningSnapshot() {
  const baseSnapshot = createLearningSnapshot();
  try {
    const records = await getAllLearnedKnowledge();
    return {
      ...baseSnapshot,
      learned: toCompactSnapshotEntries(records),
    };
  } catch {
    return baseSnapshot;
  }
}

export function useLearningManagement({ appendBotReply, clearExportReview }: {
  appendBotReply: (text: string) => void;
  clearExportReview: () => void;
}) {
  const [learnedKnowledge, setLearnedKnowledge] = useState<GenerationKnowledgeRecord[]>([]);
  const [learnedTotal, setLearnedTotal] = useState(0);
  const [reviewProposals, setReviewProposals] = useState<ReviewProposalItem[]>([]);
  const [unknownQuestions, setUnknownQuestions] = useState(() => loadUnknownQuestions());
  const [learningHistory, setLearningHistory] = useState(() => loadLearningHistory());
  const [learningCount, setLearningCount] = useState(getStoredLearningCount);
  const learnedKnowledgeRef = useRef(learnedKnowledge);
  learnedKnowledgeRef.current = learnedKnowledge;

  const handleBootstrapInitialized = useCallback((result: UnknownRecord) => {
    setLearnedKnowledge(Array.isArray(result?.learnedRecords) ? result.learnedRecords as GenerationKnowledgeRecord[] : []);
    setLearnedTotal(Number(result?.learnedTotal) || 0);
    setReviewProposals(Array.isArray(result?.reviewProposals) ? result.reviewProposals as ReviewProposalItem[] : []);
  }, []);

  const handleBootstrapFailure = useCallback(() => {
    setLearnedKnowledge([]);
    setLearnedTotal(0);
  }, []);

  const refreshLearnedKnowledge = useCallback(async () => {
    const { records, total } = await loadLearnedKnowledgeOverview();
    const safeRecords = Array.isArray(records) ? records : [];
    const safeTotal = Number(total) || 0;
    setLearnedKnowledge(safeRecords);
    setLearnedTotal(safeTotal);
    return { records: safeRecords, total: safeTotal };
  }, []);

  const refreshReviewProposals = useCallback(async () => {
    const proposals = await getPendingLearnedKnowledgeReviews();
    setReviewProposals(proposals);
    return proposals;
  }, []);

  const refreshAfterFullRestore = useCallback(async () => {
    await refreshLearnedKnowledge();
    await refreshReviewProposals();
    setUnknownQuestions(loadUnknownQuestions());
    setLearningHistory(loadLearningHistory());
    setLearningCount(getStoredLearningCount());
  }, [refreshLearnedKnowledge, refreshReviewProposals]);

  const commitLearningHistoryAndRefresh = useCallback(async ({ action, id, question, before }: {
    action: string;
    id?: string;
    question?: string;
    before?: unknown;
  }) => {
    await refreshLearnedKnowledge();
    const historySaved = recordLearningHistory({ action, id, question, before });
    setLearningHistory(loadLearningHistory());
    return { historySaved };
  }, [refreshLearnedKnowledge]);

  const incrementPersistedLearningCount = useCallback(() => {
    const nextLearningCount = getStoredLearningCount() + 1;
    const countSaved = saveLearningSettings({
      ...loadLearningSettings(),
      learningCount: nextLearningCount,
    });
    setLearningCount(nextLearningCount);
    return countSaved;
  }, []);

  const handleLearnCommand = useCallback(async (payload: string) => {
    const parsed = parseLearnCommandPayload(payload);
    if (!parsed.ok) {
      appendBotReply(parsed.error);
      return;
    }

    let candidates;
    try {
      candidates = await getLearnedKnowledgeCandidates(parsed.question);
    } catch (error) {
      appendBotReply(`Không thể kiểm tra kiến thức trùng lặp: ${formatErrorMessage(error)}`);
      return;
    }
    const result = learnFromCommand(payload, candidates);

    if (!result.ok) {
      appendBotReply((result as { error: string }).error);
      return;
    }

    if (result.reviewRequired) {
      try {
        const { id: _proposalId, targetId: _targetId, ...proposalFields } = result.entry;
        await createLearnedKnowledgeReviewProposal({
          recordId: (result.duplicate as { id: string }).id,
          proposedRecord: {
            ...proposalFields,
            id: (result.duplicate as { id: string }).id,
            source: 'learned',
          },
          similarity: result.similarity as number,
        });
        await refreshReviewProposals();
        appendBotReply('Đã tạo đề xuất rà soát vì nội dung gần trùng. Kiến thức hiện tại vẫn được giữ nguyên; hãy mở Quản lý học tập để chấp thuận hoặc từ chối.');
      } catch (error) {
        appendBotReply(`Không tạo được đề xuất rà soát: ${formatErrorMessage(error)}`);
      }
      return;
    }

    const before = await createAuthoritativeLearningSnapshot();
    try {
      await saveLearnedKnowledgeRecord(result.entry);
    } catch (error) {
      appendBotReply(`Không lưu được kiến thức vào kho lưu trữ: ${formatErrorMessage(error)}`);
      return;
    }

    const { historySaved } = await commitLearningHistoryAndRefresh({
      action: 'learn',
      id: result.entry.id,
      question: result.entry.question,
      before,
    });
    const countSaved = incrementPersistedLearningCount();
    const successMessage = 'Đã học câu hỏi mới thành công! Kiến thức được sử dụng ngay.';
    const persistenceWarnings: string[] = [];
    if (!historySaved) persistenceWarnings.push('không lưu được lịch sử thao tác');
    if (!countSaved) persistenceWarnings.push('không lưu được bộ đếm lượt học');
    appendBotReply(
      persistenceWarnings.length
        ? `${successMessage} Lưu ý: ${persistenceWarnings.join(' và ')}.`
        : successMessage
    );
  }, [appendBotReply, commitLearningHistoryAndRefresh, incrementPersistedLearningCount, refreshReviewProposals]);

  const handleResolveReviewProposal = useCallback(async (proposalId: string, decision: string) => {
    const before = decision === 'accept' ? await createAuthoritativeLearningSnapshot() : null;
    try {
      const result = await resolveLearnedKnowledgeReview(proposalId, decision);
      await refreshReviewProposals();
      if (result?.status === 'stale') {
        appendBotReply('Đề xuất đã cũ vì kiến thức gốc thay đổi. Không có dữ liệu nào bị ghi đè; hãy tạo đề xuất mới.');
        return false;
      }
      if (result?.status === 'rejected') {
        appendBotReply('Đã từ chối đề xuất. Kiến thức hiện tại không thay đổi.');
        return true;
      }
      if (result?.status !== 'accepted') {
        appendBotReply('Không thể hoàn tất rà soát đề xuất.');
        return false;
      }

      const { historySaved } = await commitLearningHistoryAndRefresh({
        action: 'update',
        id: result.record.id,
        question: result.record.question,
        before,
      });
      const countSaved = incrementPersistedLearningCount();
      appendBotReply(
        historySaved && countSaved
          ? 'Đã chấp thuận đề xuất. Phiên bản cũ vẫn được giữ trong lịch sử.'
          : 'Đã chấp thuận và lưu phiên bản mới. Bộ đếm lượt học hoặc lịch sử thao tác chưa được cập nhật.'
      );
      return true;
    } catch (error) {
      appendBotReply(`Không thể xử lý đề xuất: ${formatErrorMessage(error)}`);
      return false;
    }
  }, [appendBotReply, commitLearningHistoryAndRefresh, incrementPersistedLearningCount, refreshReviewProposals]);

  const handleRestoreLearnedVersion = useCallback(async (version: GenerationVersionRecord) => {
    const before = await createAuthoritativeLearningSnapshot();
    try {
      await saveLearnedKnowledgeRecord({
        ...version.content,
        id: version.recordId,
        status: 'approved',
        updatedAt: new Date().toISOString(),
      });
      const { historySaved } = await commitLearningHistoryAndRefresh({
        action: 'restore',
        id: version.recordId,
        question: version.content.question,
        before,
      });
      if (!historySaved) {
        appendBotReply('Đã khôi phục thành phiên bản mới; lịch sử thao tác chưa được cập nhật.');
      }
      return true;
    } catch (error) {
      appendBotReply(`Không thể khôi phục phiên bản: ${formatErrorMessage(error)}`);
      return false;
    }
  }, [appendBotReply, commitLearningHistoryAndRefresh]);

  const handleRestoreLearning = useCallback(async (snapshot: unknown) => {
    if (!validateLearningRestoreSnapshot(snapshot)) {
      appendBotReply('Không thể khôi phục dữ liệu học.');
      return;
    }
    const before = await createAuthoritativeLearningSnapshot();
    try {
      await replaceAllLearnedKnowledge((snapshot as { learned: Parameters<typeof replaceAllLearnedKnowledge>[0] }).learned);
    } catch (error) {
      appendBotReply(`Không thể khôi phục kho kiến thức: ${formatErrorMessage(error)}`);
      return;
    }

    const localRestored = restoreLearningSnapshot(snapshot);
    await refreshLearnedKnowledge();
    setUnknownQuestions(loadUnknownQuestions());
    if (!localRestored) {
      appendBotReply('Đã khôi phục kho kiến thức nhưng không cập nhật được lịch sử/câu hỏi chưa biết trong localStorage.');
      return;
    }
    recordLearningHistory({
      action: 'restore',
      question: 'Khôi phục bản sao lưu học tập',
      before,
    });
    setLearningHistory(loadLearningHistory());
  }, [appendBotReply, refreshLearnedKnowledge]);

  const handleDeleteHistoryEntry = useCallback((index: number) => {
    if (!deleteLearningHistoryEntry(index)) {
      appendBotReply('Không thể xóa mục lịch sử. Dữ liệu lưu trữ có thể không hợp lệ.');
      return false;
    }
    setLearningHistory(loadLearningHistory());
    return true;
  }, [appendBotReply]);

  const handleClearLearningHistory = useCallback(() => {
    if (!clearLearningHistory()) {
      appendBotReply('Không thể xóa lịch sử học. Dữ liệu lưu trữ có thể không hợp lệ.');
      return false;
    }
    setLearningHistory([]);
    appendBotReply('Đã xóa toàn bộ lịch sử thao tác. Kiến thức đã học và câu hỏi chưa biết vẫn được giữ nguyên.');
    return true;
  }, [appendBotReply]);

  const handleEditLearned = useCallback(async (id: string, patch: UnknownRecord) => {
    const question = typeof patch?.question === 'string' ? patch.question.trim() : '';
    const answer = typeof patch?.answer === 'string' ? patch.answer.trim() : '';
    const validation = validateLearnedKnowledge({ question, answer });
    if (!validation.valid) {
      appendBotReply(validation.error);
      return false;
    }

    let updatedEntry;
    let candidates;
    try {
      updatedEntry = await getLearnedKnowledgeRecord(id);
      if (!updatedEntry) return false;
      candidates = await getLearnedKnowledgeCandidates(question);
    } catch (error) {
      appendBotReply(`Không thể đọc dữ liệu kiến thức để chỉnh sửa: ${formatErrorMessage(error)}`);
      return false;
    }
    const duplicate = findNearDuplicateKnowledge(question, candidates, { excludeId: id })?.item;
    if (duplicate) {
      appendBotReply(`Câu hỏi này gần trùng với kiến thức “${duplicate.question}”. Hãy chỉnh sửa mục đã có để tránh tạo hai câu trả lời cạnh tranh.`);
      return false;
    }

    const before = await createAuthoritativeLearningSnapshot();
    const nextEntry = {
      ...updatedEntry,
      question,
      answer,
      keywords: normalizeRecordKeywords([], { fallbackText: question }),
      updatedAt: new Date().toISOString(),
    };
    try {
      await saveLearnedKnowledgeRecord(nextEntry);
    } catch (error) {
      appendBotReply(`Không lưu được thay đổi vào kho lưu trữ: ${formatErrorMessage(error)}`);
      return false;
    }
    const { historySaved } = await commitLearningHistoryAndRefresh({
      action: 'edit',
      id,
      question,
      before,
    });
    if (!historySaved) appendBotReply('Đã lưu kiến thức nhưng không ghi được lịch sử thao tác.');
    return true;
  }, [appendBotReply, commitLearningHistoryAndRefresh]);

  const handleDeleteLearned = useCallback(async (id: string) => {
    const item = (await getLearnedKnowledgeRecord(id).catch(() => null))
      || learnedKnowledgeRef.current.find((entry) => entry.id === id);
    const before = await createAuthoritativeLearningSnapshot();

    try {
      await removeLearnedKnowledgeRecord(id);
    } catch (error) {
      appendBotReply(`Không thể xóa kiến thức khỏi kho lưu trữ: ${formatErrorMessage(error)}`);
      return;
    }

    const { historySaved } = await commitLearningHistoryAndRefresh({
      action: 'delete',
      id,
      question: item?.question,
      before,
    });
    if (!historySaved) appendBotReply('Đã xóa kiến thức nhưng không ghi được lịch sử thao tác.');
  }, [appendBotReply, commitLearningHistoryAndRefresh]);

  const handleClearLearned = useCallback(async () => {
    const before = await createAuthoritativeLearningSnapshot();
    try {
      await replaceAllLearnedKnowledge([]);
    } catch (error) {
      appendBotReply(`Không thể xóa kho kiến thức: ${formatErrorMessage(error)}`);
      return;
    }

    clearUnknownQuestions();
    setLearnedKnowledge([]);
    setLearnedTotal(0);
    setUnknownQuestions([]);
    clearExportReview();
    const historySaved = recordLearningHistory({
      action: 'clear',
      question: 'Xóa toàn bộ dữ liệu học',
      before,
    });
    setLearningHistory(loadLearningHistory());
    appendBotReply(
      historySaved
        ? 'Đã xóa toàn bộ dữ liệu học trên trình duyệt.'
        : 'Đã xóa dữ liệu học nhưng không lưu được lịch sử thao tác.'
    );
  }, [appendBotReply, clearExportReview]);

  const loadLearnedKnowledgePage = useCallback(
    (options: UnknownRecord = {}) => getKnowledgeBrowserPage({ source: 'learned', ...options }),
    [],
  );

  return {
    learnedKnowledge,
    learnedTotal,
    reviewProposals,
    unknownQuestions,
    setUnknownQuestions,
    learningHistory,
    learningCount,
    setLearningCount,
    handleBootstrapInitialized,
    handleBootstrapFailure,
    refreshLearnedKnowledge,
    refreshReviewProposals,
    refreshAfterFullRestore,
    handleLearnCommand,
    handleResolveReviewProposal,
    handleLoadLearnedVersions: getLearnedKnowledgeVersions,
    handleRestoreLearnedVersion,
    handleRestoreLearning,
    handleDeleteHistoryEntry,
    handleClearLearningHistory,
    handleEditLearned,
    handleDeleteLearned,
    handleClearLearned,
    loadLearnedKnowledgePage,
  };
}

// ---------------------------------------------------------------------------
// Knowledge list & review cards
// ---------------------------------------------------------------------------

const ProgressBar = memo(function ProgressBar({ value, fillClassName = 'bg-[var(--accent)]' }: {
  value: unknown;
  fillClassName?: string;
}) {
  const width = Math.max(0, Math.min(100, Number(value) || 0));
  return (
    <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--surface-panel)]">
      <div
        className={`h-full w-full origin-left rounded-full ${fillClassName}`}
        style={{ transform: `scaleX(${width / 100})` }}
      />
    </div>
  );
});

const StatCard = memo(function StatCard({ label, value }: {
  label: string;
  value: ReactNode;
}) {
  return (
    <div className="demi-learning-card rounded-xl border p-3">
      <p className="text-xs text-[var(--text-muted)]">{label}</p>
      <strong className="font-mono-num mt-1 block text-xl font-bold text-[var(--text-primary)]">{value}</strong>
    </div>
  );
});

const KnowledgeItem = memo(function KnowledgeItem({
  item,
  isEditing,
  editQuestion,
  editAnswer,
  showEditPreview,
  previewKeywords,
  versions,
  isVersionLoading,
  versionError,
  canLoadVersions,
  canRestoreVersion,
  onStartEdit,
  onCancelEdit,
  onEditQuestionChange,
  onEditAnswerChange,
  onToggleEditPreview,
  onSaveEdit,
  onDelete,
  onToggleVersions,
  onRestoreVersionItem,
}: {
  item: GenerationKnowledgeRecord;
  isEditing: boolean;
  editQuestion: string;
  editAnswer: string;
  showEditPreview: boolean;
  previewKeywords: string[];
  versions?: GenerationVersionRecord[] | null;
  isVersionLoading: boolean;
  versionError: string;
  canLoadVersions: boolean;
  canRestoreVersion: boolean;
  onStartEdit: (item: GenerationKnowledgeRecord) => void;
  onCancelEdit: () => void;
  onEditQuestionChange: (value: string) => void;
  onEditAnswerChange: (value: string) => void;
  onToggleEditPreview: () => void;
  onSaveEdit: () => void;
  onDelete: (id: string) => void;
  onToggleVersions: (recordId: string) => void;
  onRestoreVersionItem: (recordId: string, version: GenerationVersionRecord) => void;
}) {
  const editable = isRecordEditable(item);
  const categoryLabel = formatCategoryLabel(getRecordCategory(item));
  const sourceLabel = formatSourceLabel(item.source);
  const activeVersionContent = versions?.find((v) => v.status === 'active')?.content || {
    question: item.question,
    answer: item.answer,
  };
  const editValidationError = isEditing
    ? (!editQuestion.trim() ? 'Câu hỏi không được để trống.' : !editAnswer.trim() ? 'Câu trả lời không được để trống.' : '')
    : '';

  return (
    <article className="demi-learning-card demi-list-card rounded-xl border p-4">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="font-semibold text-[var(--text-primary)]">
            {getRecordDisplayQuestion(item)}
          </h3>
          <p className="mt-2 whitespace-pre-wrap text-sm text-[var(--text-secondary)]">
            {item.answer}
          </p>
          <p className="mt-2 break-words text-[11px] text-[var(--text-muted)]">
            {sourceLabel} · {categoryLabel}
            {(item.keywords || []).length > 0 ? ` · ${(item.keywords || []).join(', ')}` : ''}
            {` · ${item.status || 'approved'}`}
            {item.source === 'user_learning' ? ' · Người dùng dạy' : ''}
          </p>
        </div>

        {editable && (
          <div className="flex shrink-0 gap-1">
            <button
              type="button"
              onClick={() => onStartEdit(item)}
              title="Sửa"
              aria-label={`Sửa: ${item.question}`}
              className={`rounded-lg p-2 text-[var(--accent)] hover:opacity-85 active:scale-[0.96] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]`}
            >
              <Pencil size={16} />
            </button>
            <button
              type="button"
              onClick={() => onDelete(item.id)}
              title="Xóa"
              aria-label={`Xóa: ${item.question}`}
              className={`rounded-lg p-2 text-[var(--danger)] hover:opacity-85 active:scale-[0.96] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)]`}
            >
              <Trash2 size={16} />
            </button>
          </div>
        )}
      </div>

      {isEditing && (
        <div className="mt-3 space-y-2.5 border-t border-[var(--border)] pt-3">
          <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
            <span className="font-semibold text-[var(--text-secondary)]">Chỉnh sửa kiến thức</span>
            <button
              type="button"
              onClick={onToggleEditPreview}
              aria-expanded={showEditPreview}
              className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-xs font-medium text-[var(--accent-light)] hover:opacity-85 ${GPU_TRANSITION_CLASS}`}
            >
              <Eye size={13} />
              <span>{showEditPreview ? 'Ẩn xem trước' : 'Xem trước trực tiếp'}</span>
            </button>
          </div>
          <label htmlFor="learning-edit-question" className="block">
            <span className="sr-only">Câu hỏi</span>
            <input
              id="learning-edit-question"
              name="learningEditQuestion"
              type="text"
              value={editQuestion}
              onChange={(event) => onEditQuestionChange(event.target.value)}
              aria-label="Câu hỏi"
              maxLength={500}
              className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--surface-main)] px-3 py-2 text-sm text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/20"
            />
            <span className="font-mono-num mt-1 block text-right text-[11px] text-[var(--text-muted)]">
              {editQuestion.trim().length}/500 ký tự
            </span>
          </label>
          <label htmlFor="learning-edit-answer" className="block">
            <span className="sr-only">Câu trả lời</span>
            <textarea
              id="learning-edit-answer"
              name="learningEditAnswer"
              value={editAnswer}
              onChange={(event) => onEditAnswerChange(event.target.value)}
              aria-label="Câu trả lời"
              maxLength={10000}
              rows={4}
              className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--surface-main)] px-3 py-2 text-sm text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/20"
            />
            <span className="font-mono-num mt-1 block text-right text-[11px] text-[var(--text-muted)]">
              {editAnswer.trim().length}/10.000 ký tự
            </span>
          </label>
          {showEditPreview && (
            <div
              role="region"
              aria-label="Xem trước bản ghi đang sửa"
              className="rounded-lg border border-[var(--accent-border)] bg-[var(--surface-raised)] p-3 text-xs"
            >
              <p className="font-semibold text-[var(--accent-light)]">Xem trước hiển thị</p>
              <p className="mt-1.5 text-sm font-semibold text-[var(--text-primary)]">
                {editQuestion.trim() || '(Chưa có câu hỏi)'}
              </p>
              <p className="mt-1 whitespace-pre-wrap text-sm text-[var(--text-secondary)]">
                {editAnswer.trim() || '(Chưa có câu trả lời)'}
              </p>
              {previewKeywords.length > 0 && (
                <p className="mt-2 text-[11px] text-[var(--text-muted)]">
                  Từ khóa gợi ý: {previewKeywords.join(' · ')}
                </p>
              )}
            </div>
          )}
          {editValidationError && (
            <p className="text-xs text-[var(--warning)]">{editValidationError}</p>
          )}
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={onCancelEdit}
              className={`rounded-lg border border-[var(--border)] px-3 py-2 text-sm text-[var(--text-secondary)] hover:opacity-85 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]`}
            >
              Hủy
            </button>
            <button
              type="button"
              onClick={onSaveEdit}
              disabled={Boolean(editValidationError)}
              className={`rounded-lg bg-[var(--accent-strong)] px-3 py-2 text-sm font-semibold text-white hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-50`}
            >
              Lưu thay đổi
            </button>
          </div>
        </div>
      )}
      {editable && (
        <div className="mt-3 border-t border-[var(--border)] pt-3">
          <button
            type="button"
            onClick={() => onToggleVersions(item.id)}
            disabled={!canLoadVersions || isVersionLoading}
            className={`rounded-lg border border-[var(--border)] bg-[var(--surface-raised)] px-3 py-1.5 text-xs font-semibold text-[var(--text-secondary)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:opacity-50`}
          >
            {isVersionLoading
              ? 'Đang tải phiên bản…'
              : versions
                ? 'Ẩn lịch sử phiên bản'
                : 'Lịch sử phiên bản'}
          </button>
          {versionError && <p role="alert" className="mt-2 text-xs text-[var(--danger)]">{versionError}</p>}
          {versions && (
            <ol className="mt-3 space-y-2">
              {versions.map((version) => {
                const isActive = version.status === 'active';
                const hasAnswerChange = !isActive &&
                  (version.content.answer || '') !== (activeVersionContent.answer || '');
                const unifiedAnswerDiff = hasAnswerChange
                  ? buildUnifiedDiffSegments(version.content.answer || '', activeVersionContent.answer || '')
                  : null;
                return (
                  <li key={version.versionId} className="rounded-lg border border-[var(--border)] bg-[var(--surface-raised)] p-3">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="font-semibold text-[var(--text-secondary)]">
                        {isActive ? 'Phiên bản hiện hành' : 'Phiên bản cũ'}
                      </span>
                      <time className="font-mono-num text-[var(--text-muted)]">{formatDate(version.createdAt)}</time>
                    </div>
                    <p className="mt-2 text-sm font-medium text-[var(--text-primary)]">{version.content.question}</p>
                    <p className="mt-1 whitespace-pre-wrap text-sm text-[var(--text-secondary)]">{version.content.answer}</p>
                    {unifiedAnswerDiff && (
                      <div className="mt-2 rounded-md border border-[var(--border)] bg-[var(--surface-main)]/65 px-2.5 py-1.5 text-xs text-[var(--text-secondary)]">
                        <span className="font-semibold text-[var(--text-muted)]">Thay đổi so với hiện hành: </span>
                        <DiffTextSegments segments={unifiedAnswerDiff} mode="unified" />
                      </div>
                    )}
                    {!isActive && canRestoreVersion && (
                      <button
                        type="button"
                        onClick={() => onRestoreVersionItem(item.id, version)}
                        className={`mt-2 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-1.5 text-xs font-semibold text-[var(--text-primary)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]`}
                      >
                        Khôi phục phiên bản này
                      </button>
                    )}
                  </li>
                );
              })}
            </ol>
          )}
        </div>
      )}
    </article>
  );
});

const ReviewProposalCard = memo(function ReviewProposalCard({ proposal, onResolve }: {
  proposal: ReviewProposalItem;
  onResolve: (proposalId: string, decision: string) => unknown;
}) {
  const originalQuestion = String((proposal.originalRecord as { question?: unknown } | undefined)?.question || '');
  const proposedQuestion = String((proposal.proposedRecord as { question?: unknown } | undefined)?.question || '');
  const originalAnswer = String((proposal.originalRecord as { answer?: unknown } | undefined)?.answer || '');
  const proposedAnswer = String((proposal.proposedRecord as { answer?: unknown } | undefined)?.answer || '');

  const unifiedQuestionDiff = useMemo(
    () => (originalQuestion !== proposedQuestion
      ? buildUnifiedDiffSegments(originalQuestion, proposedQuestion)
      : null),
    [originalQuestion, proposedQuestion],
  );
  const unifiedAnswerDiff = useMemo(
    () => (originalAnswer !== proposedAnswer
      ? buildUnifiedDiffSegments(originalAnswer, proposedAnswer)
      : null),
    [originalAnswer, proposedAnswer],
  );
  const similarityPercent = Number.isFinite(proposal.similarity)
    ? Math.round((proposal.similarity as number) * 100)
    : null;

  return (
    <article className="demi-learning-card demi-list-card rounded-xl border p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-semibold text-[var(--text-primary)]">Đề xuất cập nhật knowledge</h3>
        <span className="font-mono-num text-xs text-[var(--text-muted)]">{formatDate(proposal.createdAt)}</span>
      </div>
      <div className="mt-1.5 flex items-center gap-3">
        <p className="font-mono-num text-xs text-[var(--text-muted)]">
          Mức tương đồng: {similarityPercent !== null ? `${similarityPercent}%` : 'chưa xác định'}
        </p>
        {similarityPercent !== null && (
          <div className="h-1.5 w-24 overflow-hidden rounded-full bg-[var(--surface-panel)]">
            <div className="h-full rounded-full bg-[var(--warning)]" style={{ width: `${similarityPercent}%` }} />
          </div>
        )}
      </div>
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        <section className="rounded-lg border border-[var(--border)] bg-[var(--surface-raised)] p-3">
          <h4 className="text-xs font-semibold text-[var(--text-muted)]">Đang lưu</h4>
          <p className="mt-2 text-sm font-semibold text-[var(--text-primary)]">{originalQuestion}</p>
          <p className="mt-1 whitespace-pre-wrap text-sm text-[var(--text-secondary)]">{originalAnswer}</p>
        </section>
        <section className="rounded-lg border border-[var(--warning-border)] bg-[var(--warning-soft)] p-3">
          <h4 className="text-xs font-semibold text-[var(--warning)]">Đề xuất</h4>
          <p className="mt-2 text-sm font-semibold text-[var(--text-primary)]">{proposedQuestion}</p>
          <p className="mt-1 whitespace-pre-wrap text-sm text-[var(--text-secondary)]">{proposedAnswer}</p>
        </section>
      </div>
      {(unifiedQuestionDiff || unifiedAnswerDiff) && (
        <div
          aria-label="So sánh thay đổi đề xuất"
          className="mt-3 rounded-lg border border-[var(--border)] bg-[var(--surface-raised)] px-3 py-2 text-xs text-[var(--text-secondary)]"
        >
          <p className="font-semibold text-[var(--text-muted)]">So sánh thay đổi</p>
          {unifiedQuestionDiff && (
            <p className="mt-1 font-medium text-[var(--text-primary)]">
              <DiffTextSegments segments={unifiedQuestionDiff} mode="unified" />
            </p>
          )}
          {unifiedAnswerDiff && (
            <p className="mt-1 whitespace-pre-wrap">
              <DiffTextSegments segments={unifiedAnswerDiff} mode="unified" />
            </p>
          )}
        </div>
      )}
      <div className="mt-3 flex justify-end gap-2">
        <button
          type="button"
          onClick={() => onResolve(proposal.proposalId, 'reject')}
          className={`rounded-lg border border-[var(--border)] px-3 py-2 text-xs font-semibold text-[var(--text-secondary)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]`}
        >
          Từ chối
        </button>
        <button
          type="button"
          onClick={() => onResolve(proposal.proposalId, 'accept')}
          className={`inline-flex items-center gap-1 rounded-lg bg-[var(--accent-strong)] px-3 py-2 text-xs font-semibold text-white hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]`}
        >
          <Check size={14} />
          Chấp thuận phiên bản mới
        </button>
      </div>
    </article>
  );
});

const UnknownQuestionCard = memo(function UnknownQuestionCard({ item }: {
  item: UnknownQuestionItem;
}) {
  return (
    <article className="demi-learning-card demi-list-card rounded-xl border p-4">
      <p className="font-medium text-[var(--text-primary)]">{item.question}</p>
      <p className="font-mono-num mt-1 text-xs text-[var(--text-muted)]">
        {formatDate(item.createdAt)}
      </p>
    </article>
  );
});

const HistoryItemCard = memo(function HistoryItemCard({
  item,
  index,
  onDeleteHistoryItem,
  onRestoreHistorySnapshot,
}: {
  item: LearningHistoryItem;
  index: number;
  onDeleteHistoryItem: (index: number) => void;
  onRestoreHistorySnapshot: (snapshot: unknown) => void;
}) {
  return (
    <article className="demi-learning-card demi-list-card rounded-xl border p-4">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs font-semibold text-[var(--accent)]">
          <Clock3 size={14} />
          {historyActionLabel(item.action)}
        </div>
        <button
          type="button"
          aria-label={`Xóa lịch sử: ${item.question || item.id || index + 1}`}
          onClick={() => onDeleteHistoryItem(index)}
          className={`rounded-lg p-1.5 text-[var(--danger)] hover:opacity-85 active:scale-[0.96] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)]`}
          title="Xóa mục lịch sử"
        >
          <Trash2 size={15} />
        </button>
      </div>
      <p className="mt-1 text-sm text-[var(--text-primary)]">
        {String(item.question || item.id || 'Thay đổi dữ liệu')}
      </p>
      <p className="font-mono-num mt-1 text-xs text-[var(--text-muted)]">
        {formatDate(item.at)}
      </p>
      {Boolean(item.before) && (
        <button
          type="button"
          onClick={() => onRestoreHistorySnapshot(item.before)}
          className={`mt-2 inline-flex items-center gap-1 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-1.5 text-xs font-semibold text-[var(--text-primary)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]`}
        >
          <RotateCcw size={13} />
          Khôi phục trước thay đổi
        </button>
      )}
    </article>
  );
});

const ConflictCard = memo(function ConflictCard({
  conflict,
  conflictIndex,
  action,
  deleteOld,
  onActionChange,
  onDeleteOldChange,
}: {
  conflict: ExportConflictItem;
  conflictIndex: number;
  action: string;
  deleteOld: boolean;
  onActionChange: (conflictIndex: number, action: string) => void;
  onDeleteOldChange: (conflictIndex: number, checked: boolean) => void;
}) {
  const canDeleteOld = canActionDeleteOld(action);
  const entryQuestion = getRecordDisplayQuestion(conflict.entry);
  const existingQuestion = getRecordDisplayQuestion(conflict.existing);
  const answerDiff = useMemo(
    () => getCachedConflictDiff(conflict),
    [conflict],
  );

  return (
    <div className="demi-learning-card demi-list-card rounded-xl border p-3">
      <p className="text-xs font-semibold text-[var(--text-muted)]">
        #{conflictIndex + 1} · {conflict.reason}
      </p>
      <p className="mt-2 text-sm font-semibold text-[var(--text-primary)]">
        {entryQuestion || '(Câu hỏi rỗng)'}
      </p>
      {existingQuestion && !areQuestionsEquivalent(existingQuestion, entryQuestion) && (
        <p className="mt-1 text-xs text-[var(--text-muted)]">
          Câu hỏi đang lưu: {existingQuestion}
        </p>
      )}
      <p className="mt-1 text-xs text-[var(--text-secondary)]">
        Đã có:{' '}
        {conflict.existing?.answer
          ? <DiffTextSegments segments={answerDiff.beforeSegments} mode="before" />
          : '(Không có bản ghi hiện tại)'}
      </p>
      <p className="mt-1 text-xs text-[var(--text-secondary)]">
        Đã học:{' '}
        {conflict.entry?.answer
          ? <DiffTextSegments segments={answerDiff.afterSegments} mode="after" />
          : '(Trống)'}
      </p>
      <label htmlFor={`learning-conflict-action-${conflictIndex}`} className="mt-3 block">
        <span className="sr-only">Cách xử lý xung đột {conflictIndex + 1}</span>
        <select
          id={`learning-conflict-action-${conflictIndex}`}
          name={`learningConflictAction-${conflictIndex}`}
          data-conflict-index={conflictIndex}
          value={action}
          onChange={(event) => onActionChange(conflictIndex, event.target.value)}
          className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--surface-main)] px-3 py-2 text-sm text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/20"
        >
          <option value="" disabled>
            Chọn cách xử lý xung đột
          </option>
          {CONFLICT_ACTION_OPTIONS.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      </label>
      <label
        htmlFor={`learning-conflict-delete-old-${conflictIndex}`}
        className={
          'mt-2.5 flex items-start gap-2 rounded-lg border border-[var(--border)] px-3 py-2 text-xs ' +
          (canDeleteOld
            ? 'cursor-pointer bg-[var(--surface-raised)] text-[var(--text-secondary)]'
            : 'cursor-not-allowed opacity-60 text-[var(--text-muted)]')
        }
      >
        <input
          id={`learning-conflict-delete-old-${conflictIndex}`}
          name={`learningConflictDeleteOld-${conflictIndex}`}
          type="checkbox"
          data-conflict-delete-old={conflictIndex}
          checked={deleteOld}
          disabled={!canDeleteOld}
          onChange={(event) => onDeleteOldChange(conflictIndex, event.target.checked)}
          className="mt-0.5 h-4 w-4 rounded border-[var(--border-strong)] accent-[var(--danger)]"
        />
        <span>{deleteOldDescription(action)}</span>
      </label>
    </div>
  );
});

const EmptyState = memo(function EmptyState({ children }: {
  children: ReactNode;
}) {
  return (
    <p className="py-10 text-center text-sm text-[var(--text-muted)]">{children}</p>
  );
});

// ---------------------------------------------------------------------------
// Export resolution helpers
// ---------------------------------------------------------------------------

function deleteOldDescription(action: string) {
  switch (action) {
    case 'replace':
      return 'Xóa bản ghi cũ khỏi tệp JSON và kho lưu trữ cục bộ sau khi ghi đè câu trả lời mới';
    case 'keep_separate':
      return 'Xóa bản ghi cũ ("Đã có") khỏi tệp xuất và kho lưu trữ cục bộ';
    case 'keep_existing':
      return 'Xóa câu hỏi đã học ("Đã học") khỏi kho Học tập sau khi áp dụng';
    case 'skip':
      return 'Bỏ qua mục này (không xóa dữ liệu cũ)';
    default:
      return 'Chọn cách xử lý trước để bật tùy chọn xóa câu hỏi cũ';
  }
}

const EXPORT_CONFLICTS_PER_PAGE = 20;

const CONFLICT_ACTION_OPTIONS = Object.freeze([
  { value: 'replace', label: 'Thay thế bản ghi cũ bằng câu trả lời đã học' },
  { value: 'keep_separate', label: 'Giữ riêng thành bản ghi mới (khác phạm vi)' },
  { value: 'keep_existing', label: 'Giữ bản ghi cũ' },
  { value: 'skip', label: 'Bỏ qua mục này' },
]);

function canActionDeleteOld(action: unknown) {
  return action === 'replace' || action === 'keep_separate' || action === 'keep_existing';
}

function buildExportResolutionNotice(conflicts: readonly unknown[], decisions: Record<string, ExportConflictDecision>) {
  const counts = {
    replaceDelete: 0,
    replaceKeep: 0,
    separateDelete: 0,
    separateKeep: 0,
    existingDelete: 0,
    existingKeep: 0,
    skip: 0,
  };

  for (let idx = 0; idx < conflicts.length; idx += 1) {
    const decision = decisions[idx];
    const action = decision?.action;
    if (!action) continue;
    const deleteOld = canActionDeleteOld(action) && Boolean(decision?.deleteOld);
    if (action === 'replace') {
      if (deleteOld) counts.replaceDelete += 1;
      else counts.replaceKeep += 1;
    } else if (action === 'keep_separate') {
      if (deleteOld) counts.separateDelete += 1;
      else counts.separateKeep += 1;
    } else if (action === 'keep_existing') {
      if (deleteOld) counts.existingDelete += 1;
      else counts.existingKeep += 1;
    } else if (action === 'skip') {
      counts.skip += 1;
    }
  }

  const activeGroups = Object.entries(counts).filter(([, count]) => count > 0);
  if (activeGroups.length === 0) return null;

  const isDestructive =
    counts.replaceDelete > 0 || counts.separateDelete > 0 || counts.existingDelete > 0;

  if (activeGroups.length === 1) {
    const [onlyGroup] = activeGroups[0];
    const singleGroupNotices: Record<string, { isDestructive: boolean; summaryText: string }> = {
      replaceDelete: {
        isDestructive: true,
        summaryText:
          'Lưu ý: Khi xuất tệp, dữ liệu sẽ được ghi đè trực tiếp bằng câu trả lời mới và loại bỏ hoàn toàn bản ghi cũ khỏi cả tệp JSON xuất ra lẫn kho lưu trữ cục bộ.',
      },
      replaceKeep: {
        isDestructive: false,
        summaryText:
          'Lưu ý: Khi xuất tệp, bản ghi trong tệp JSON sẽ được cập nhật bằng câu trả lời mới; dữ liệu trong kho lưu trữ cục bộ vẫn được giữ nguyên.',
      },
      separateDelete: {
        isDestructive: true,
        summaryText:
          'Lưu ý: Khi xuất tệp, câu trả lời đã học sẽ được lưu thành bản ghi mới và bản ghi cũ sẽ bị xóa khỏi cả tệp JSON xuất ra lẫn kho lưu trữ cục bộ.',
      },
      separateKeep: {
        isDestructive: false,
        summaryText:
          'Lưu ý: Khi xuất tệp, câu trả lời đã học sẽ được thêm thành bản ghi mới trong tệp JSON; bản ghi cũ vẫn được giữ nguyên.',
      },
      existingDelete: {
        isDestructive: true,
        summaryText:
          'Lưu ý: Khi xuất tệp, bản ghi cũ trong tệp JSON được giữ nguyên; câu trả lời đã học sẽ bị xóa khỏi kho Học tập cục bộ.',
      },
      existingKeep: {
        isDestructive: false,
        summaryText:
          'Lưu ý: Khi xuất tệp, bản ghi cũ trong tệp JSON được giữ nguyên; câu trả lời đã học vẫn được lưu trong kho cục bộ.',
      },
      skip: {
        isDestructive: false,
        summaryText:
          'Lưu ý: Các mục được chọn bỏ qua sẽ không đưa thay đổi vào tệp JSON xuất ra và giữ nguyên toàn bộ dữ liệu cục bộ.',
      },
    };
    const notice = singleGroupNotices[onlyGroup];
    return notice ? { ...notice, items: null } : null;
  }

  const groupLabels: Record<string, (count: number) => string> = {
    replaceDelete: (count) =>
      `${count} mục Thay thế + xóa bản ghi cũ: ghi đè trực tiếp bằng câu trả lời mới và loại bỏ hoàn toàn bản ghi cũ khỏi tệp JSON lẫn kho cục bộ.`,
    replaceKeep: (count) =>
      `${count} mục Thay thế (không xóa bản ghi cục bộ): ghi đè câu trả lời mới trong tệp JSON, giữ nguyên dữ liệu cục bộ.`,
    separateDelete: (count) =>
      `${count} mục Giữ riêng + xóa bản ghi cũ: thêm bản ghi mới vào tệp JSON và xóa bản ghi cũ khỏi tệp xuất lẫn kho cục bộ.`,
    separateKeep: (count) =>
      `${count} mục Giữ riêng: thêm thành bản ghi mới trong tệp JSON, giữ nguyên bản ghi cũ.`,
    existingDelete: (count) =>
      `${count} mục Giữ bản ghi cũ + xóa câu trả lời đã học: giữ bản ghi cũ trong tệp JSON và xóa mục đã học khỏi kho Học tập.`,
    existingKeep: (count) =>
      `${count} mục Giữ bản ghi cũ: giữ nguyên bản ghi cũ trong tệp JSON và kho cục bộ.`,
    skip: (count) =>
      `${count} mục Bỏ qua: không thay đổi tệp JSON và giữ nguyên dữ liệu cục bộ.`,
  };

  return {
    isDestructive,
    summaryText: 'Lưu ý tổng hợp theo các lựa chọn hiện tại:',
    items: activeGroups.map(([key, count]) => groupLabels[key](count)),
  };
}

// ---------------------------------------------------------------------------
// Export, backup & restore confirmation UI
// ---------------------------------------------------------------------------

const ExportProgressBanner = memo(function ExportProgressBanner({ progress, onCancel }: {
  progress: UnknownRecord | null;
  onCancel?: () => void;
}) {
  const total = Number(progress?.total) || 0;
  const processed = Number(progress?.processed) || 0;
  const percent = total > 0 ? Math.min(100, Math.round((processed / total) * 100)) : 0;

  return (
    <section
      aria-label="Tiến trình xuất JSON"
      role="status"
      aria-live="polite"
      className="mt-5 rounded-2xl border border-[var(--accent-border)] bg-[var(--accent-soft)] p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm font-semibold text-[var(--text-primary)]">
          {String(progress?.label || 'Đang xử lý xuất dữ liệu...')}
        </p>
        {onCancel && (
          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg border border-[var(--border)] bg-[var(--surface-panel)] px-3 py-1 text-xs font-semibold text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
          >
            Hủy
          </button>
        )}
      </div>
      {total > 0 && (
        <div className="mt-2.5">
          <ProgressBar value={percent} fillClassName="bg-[var(--accent)] transition-transform duration-150" />
          <p className="font-mono-num mt-1 text-right text-xs text-[var(--text-muted)]">
            {percent}% ({formatLocaleCount(processed)}/{formatLocaleCount(total)})
          </p>
        </div>
      )}
    </section>
  );
});

const PendingBackupConfirmCard = memo(function PendingBackupConfirmCard({ pending, busy, onConfirm, onCancel }: {
  pending: PendingBackup | null;
  busy: boolean;
  onConfirm?: (() => unknown) | null;
  onCancel?: (() => void) | null;
}) {
  const isStreaming = pending?.kind === 'streaming-backup';
  const summary = ((pending as { summary?: Record<string, unknown> } | null)?.summary || {}) as Record<string, unknown>;
  const staged = (pending as { staged?: { records?: number; chunks?: number; rootChecksum?: string } } | null)?.staged;
  const stats: [string, unknown][] = isStreaming
    ? [
      ['Bản ghi & lịch sử', staged?.records ?? 0],
      ['Số chunk', staged?.chunks ?? 0],
    ]
    : [
      ['Kiến thức gốc', summary.original ?? 0],
      ['Đã học', summary.learned ?? 0],
      ['Chưa biết', summary.unknown ?? 0],
      ['Hội thoại', summary.chat ?? 0],
      ['Phiên bản', summary.versions ?? 0],
      ['Rà soát', summary.reviews ?? 0],
    ];

  return (
    <section
      aria-label="Xác nhận khôi phục Backup"
      className="mt-5 rounded-2xl border border-[var(--warning-border)] bg-[var(--warning-soft)] p-4"
    >
      <div className="flex items-start gap-2.5">
        <ShieldAlert size={18} className="mt-0.5 shrink-0 text-[var(--warning)]" aria-hidden="true" />
        <div className="min-w-0 flex-1">
          <h3 className="font-bold text-[var(--text-primary)]">
            {isStreaming ? 'Xác nhận khôi phục Backup Streaming' : `Xác nhận khôi phục Backup v${summary.schemaVersion || 1}`}
          </h3>
          {pending?.fileName && (
            <p className="font-mono-num mt-0.5 truncate text-xs text-[var(--text-muted)]">
              Tệp: {pending.fileName}
            </p>
          )}
          <p className="mt-1.5 text-xs leading-relaxed text-[var(--warning)]">
            {isStreaming
              ? 'Bản ghi kiến thức hiện tại sẽ được thay thế nguyên tử bằng dữ liệu từ backup; lịch sử phiên bản và rà soát hiện có được giữ lại và bổ sung.'
              : 'Xung đột dữ liệu sẽ được ghi đè theo bản backup (kiến thức gốc, đã học, tùy chỉnh, hội thoại); lịch sử phiên bản và rà soát hiện có được giữ và gộp.'}
          </p>
        </div>
      </div>

      {isStreaming && staged?.rootChecksum && (
        <p className="font-mono-num mt-2.5 break-all rounded-lg border border-[var(--border)] bg-[var(--surface-panel)] px-2.5 py-1.5 text-[11px] text-[var(--text-secondary)]">
          SHA-256 root: {staged.rootChecksum}
        </p>
      )}

      <div className="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
        {stats.map(([label, value]) => (
          <div key={label} className="demi-learning-card rounded-lg border p-2">
            <span className="block text-[var(--text-muted)]">{label}</span>
            <strong className="font-mono-num text-base text-[var(--text-primary)]">
              {formatLocaleCount(value)}
            </strong>
          </div>
        ))}
      </div>

      <div className="mt-4 flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => onConfirm?.()}
          disabled={busy}
          className="inline-flex items-center gap-2 rounded-lg bg-[var(--accent-strong)] px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[var(--accent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-60"
        >
          <Check size={16} />
          {busy ? 'Đang khôi phục...' : 'Xác nhận khôi phục'}
        </button>
        <button
          type="button"
          onClick={() => onCancel?.()}
          disabled={busy}
          className="rounded-lg border border-[var(--border)] bg-[var(--surface-panel)] px-4 py-2.5 text-sm text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:opacity-50"
        >
          Hủy
        </button>
      </div>
    </section>
  );
});

const PendingExportConfirmCard = memo(function PendingExportConfirmCard({ pending, busy, onConfirm, onCancel }: {
  pending: UnknownRecord | null;
  busy: boolean;
  onConfirm?: (() => unknown) | null;
  onCancel?: (() => void) | null;
}) {
  const stats = (pending?.stats || {}) as Record<string, unknown>;
  return (
    <section
      aria-label="Xác nhận tải JSON Export"
      className="mt-5 rounded-2xl border border-[var(--success-border)] bg-[var(--success-soft)] p-4"
    >
      <h3 className="font-bold text-[var(--text-primary)]">
        Sẵn sàng tải tệp demi-knowledge.json
      </h3>
      <p className="mt-1 text-xs text-[var(--text-secondary)]">
        Sẵn sàng xuất {formatLocaleCount(stats.added ?? 0)} bản ghi mới (tổng {formatLocaleCount(stats.total ?? 0)} bản ghi sau hợp nhất; {formatLocaleCount(stats.conflicts ?? 0)} bản ghi nghi ngờ trùng lặp đang chờ duyệt). Dữ liệu đã được ký xác minh SHA-256.
      </p>
      <div className="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
        {EXPORT_STAT_LABELS.map(([label, key]) => (
          <div key={key} className="demi-learning-card rounded-lg border p-2">
            <span className="block text-[var(--text-muted)]">{label}</span>
            <strong className="font-mono-num text-base text-[var(--text-primary)]">
              {formatLocaleCount(stats[key])}
            </strong>
          </div>
        ))}
      </div>
      <div className="mt-4 flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => onConfirm?.()}
          disabled={busy}
          className="inline-flex items-center gap-2 rounded-lg bg-[var(--accent-strong)] px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[var(--accent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-60"
        >
          <Download size={16} />
          Tải demi-knowledge.json
        </button>
        <button
          type="button"
          onClick={() => onCancel?.()}
          disabled={busy}
          className="rounded-lg border border-[var(--border)] bg-[var(--surface-panel)] px-4 py-2.5 text-sm text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:opacity-50"
        >
          Hủy
        </button>
      </div>
    </section>
  );
});

const ExportConflictReview = memo(function ExportConflictReview({ review, busy = false, onResolve, onCancel }: {
  review: UnknownRecord | null;
  busy?: boolean;
  onResolve?: (choices: unknown) => void;
  onCancel?: () => void;
}) {
  const [decisions, setDecisions] = useState<Record<string, ExportConflictDecision>>({});
  const decisionsRef = useRef<Record<string, ExportConflictDecision>>({});
  const [page, setPage] = useState(0);
  const [bulkAction, setBulkAction] = useState('replace');
  const [bulkDeleteOld, setBulkDeleteOld] = useState(false);

  const conflicts = useMemo<ExportConflictItem[]>(
    () => (review?.conflicts as ExportConflictItem[] | undefined) ?? [],
    [review],
  );
  const reviewStats = (review?.stats || {}) as Record<string, unknown>;
  const totalConflicts = conflicts.length;
  const totalPages = Math.max(1, Math.ceil(totalConflicts / EXPORT_CONFLICTS_PER_PAGE));
  const safePage = Math.min(page, totalPages - 1);
  const pageStart = safePage * EXPORT_CONFLICTS_PER_PAGE;
  const pageEnd = Math.min(totalConflicts, pageStart + EXPORT_CONFLICTS_PER_PAGE);

  const visibleConflicts = useMemo(
    () => conflicts.slice(pageStart, pageEnd),
    [conflicts, pageStart, pageEnd],
  );

  const resolvedCount = useMemo(
    () => conflicts.reduce((count, _conflict, index) => (decisions[index]?.action ? count + 1 : count), 0),
    [conflicts, decisions],
  );

  const resolutionNotice = useMemo(
    () => buildExportResolutionNotice(conflicts, decisions),
    [conflicts, decisions],
  );

  const canBulkDeleteOld = canActionDeleteOld(bulkAction);

  const handleActionChange = useCallback((conflictIndex: number, nextAction: string) => {
    setDecisions((current) => {
      const prevEntry = current[conflictIndex];
      const next = {
        ...current,
        [conflictIndex]: {
          action: nextAction,
          deleteOld: nextAction === 'skip' || !nextAction ? false : Boolean(prevEntry?.deleteOld),
        },
      };
      decisionsRef.current = next;
      return next;
    });
  }, []);

  const handleDeleteOldChange = useCallback((conflictIndex: number, checked: boolean) => {
    setDecisions((current) => {
      const prevEntry = current[conflictIndex];
      const next = {
        ...current,
        [conflictIndex]: {
          action: prevEntry?.action ?? '',
          deleteOld: Boolean(checked),
        },
      };
      decisionsRef.current = next;
      return next;
    });
  }, []);

  const applyBulkChoice = useCallback((onlyUnselected: boolean) => {
    const current = decisionsRef.current;
    const next = { ...current };
    const applyDelete = canBulkDeleteOld && bulkDeleteOld;
    for (let index = 0; index < totalConflicts; index += 1) {
      if (onlyUnselected && current[index]?.action) continue;
      next[index] = { action: bulkAction, deleteOld: applyDelete };
    }
    decisionsRef.current = next;
    startTransition(() => {
      setDecisions(next);
    });
  }, [bulkAction, bulkDeleteOld, canBulkDeleteOld, totalConflicts]);

  const handlePrevPage = useCallback(() => {
    setPage((p) => Math.max(0, p - 1));
  }, []);

  const handleNextPage = useCallback(() => {
    setPage((p) => Math.min(totalPages - 1, p + 1));
  }, [totalPages]);

  const handleResolveClick = useCallback(() => {
    const latest = decisionsRef.current;
    const choices = conflicts.map((_conflict, conflictIndex) => {
      const entry = latest[conflictIndex];
      const action = entry?.action ?? '';
      const deleteOld = canActionDeleteOld(action) && Boolean(entry?.deleteOld);
      return deleteOld ? { action, deleteOld: true } : action;
    });
    onResolve?.(choices);
  }, [onResolve, conflicts]);

  return (
    <section
      aria-label="Giải quyết xung đột Export"
      className="mt-5 rounded-2xl border border-[var(--warning-border)] bg-[var(--warning-soft)] p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-bold text-[var(--text-primary)]">
          Kiểm tra xung đột trước khi Export
        </h3>
        <span className="font-mono-num text-xs font-semibold text-[var(--text-secondary)]">
          Đã chọn {resolvedCount}/{totalConflicts}
        </span>
      </div>
      <p className="mt-1 text-xs text-[var(--warning)]">
        {formatLocaleCount(reviewStats.added ?? 0)} bản ghi mới sẵn sàng xuất thẳng; {formatLocaleCount(totalConflicts)} bản ghi nghi ngờ trùng lặp đang chờ duyệt (không có dữ liệu nào bị xóa mất). Chọn thay thế, giữ riêng, giữ bản ghi cũ hoặc xóa cũ theo quyết định của bạn.
      </p>

      <div className="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
        {EXPORT_STAT_LABELS.map(([label, key]) => (
          <div key={key} className="demi-learning-card rounded-lg border p-2">
            <span className="block text-[var(--text-muted)]">{label}</span>
            <strong className="font-mono-num text-base text-[var(--text-primary)]">
              {String(reviewStats[key] ?? 0)}
            </strong>
          </div>
        ))}
      </div>

      {totalConflicts > 1 && (
        <div className="demi-learning-card mt-3 rounded-xl border p-3">
          <p className="text-xs font-semibold text-[var(--text-primary)]">
            Áp dụng nhanh hàng loạt ({totalConflicts} xung đột)
          </p>
          <div className="mt-2 flex flex-col gap-2 sm:flex-row sm:items-center">
            <select
              id="learning-bulk-conflict-action"
              name="learningBulkConflictAction"
              aria-label="Chọn cách xử lý hàng loạt"
              value={bulkAction}
              onChange={(event) => {
                const next = event.target.value;
                setBulkAction(next);
                if (next === 'skip') setBulkDeleteOld(false);
              }}
              className="flex-1 rounded-lg border border-[var(--border-strong)] bg-[var(--surface-main)] px-3 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
            >
              {CONFLICT_ACTION_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
            <label
              htmlFor="learning-bulk-delete-old"
              className="inline-flex items-center gap-1.5 text-xs text-[var(--text-secondary)]"
            >
              <input
                id="learning-bulk-delete-old"
                name="learningBulkDeleteOld"
                type="checkbox"
                checked={canBulkDeleteOld && bulkDeleteOld}
                disabled={!canBulkDeleteOld}
                onChange={(event) => setBulkDeleteOld(event.target.checked)}
                className="h-4 w-4 rounded border-[var(--border-strong)] accent-[var(--danger)]"
              />
              <span>Xóa cũ</span>
            </label>
          </div>
          <div className="mt-2 flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => applyBulkChoice(true)}
              className={`rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-1.5 text-xs font-semibold text-[var(--text-primary)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS}`}
            >
              Áp dụng cho mục chưa chọn
            </button>
            <button
              type="button"
              onClick={() => applyBulkChoice(false)}
              className={`rounded-lg border border-[var(--border)] bg-[var(--surface-panel)] px-3 py-1.5 text-xs font-semibold text-[var(--text-secondary)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS}`}
            >
              Áp dụng cho tất cả
            </button>
          </div>
        </div>
      )}

      {totalPages > 1 && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-secondary)]">
          <span className="font-mono-num">
            Trang {safePage + 1}/{totalPages} · Mục {pageStart + 1}–{pageEnd} / {totalConflicts}
          </span>
          <div className="flex gap-1.5">
            <button
              type="button"
              disabled={safePage === 0}
              onClick={handlePrevPage}
              className={`rounded-lg border border-[var(--border)] bg-[var(--surface-panel)] px-2.5 py-1 font-semibold hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} disabled:cursor-not-allowed disabled:opacity-45`}
            >
              Trang trước
            </button>
            <button
              type="button"
              disabled={safePage >= totalPages - 1}
              onClick={handleNextPage}
              className={`rounded-lg border border-[var(--border)] bg-[var(--surface-panel)] px-2.5 py-1 font-semibold hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} disabled:cursor-not-allowed disabled:opacity-45`}
            >
              Trang sau
            </button>
          </div>
        </div>
      )}

      <div className="mt-3 space-y-3">
        {visibleConflicts.map((conflict, localIndex) => {
          const conflictIndex = pageStart + localIndex;
          const decision = decisions[conflictIndex];
          const action = decision?.action ?? '';
          const deleteOld = canActionDeleteOld(action) && Boolean(decision?.deleteOld);
          return (
            <ConflictCard
              key={`${conflict.learnedIndex ?? conflictIndex}-${conflict.entry?.id || conflict.entry?.question || 'conflict'}`}
              conflict={conflict}
              conflictIndex={conflictIndex}
              action={action}
              deleteOld={deleteOld}
              onActionChange={handleActionChange}
              onDeleteOldChange={handleDeleteOldChange}
            />
          );
        })}
      </div>

      {resolutionNotice && (
        <div
          role="note"
          className={
            'mt-3 rounded-lg border px-3 py-2 text-xs ' +
            (resolutionNotice.isDestructive
              ? 'border-[var(--danger-border)] bg-[var(--danger-soft)] text-[var(--danger)]'
              : 'border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--text-primary)]')
          }
        >
          <p className="leading-relaxed">{resolutionNotice.summaryText}</p>
          {resolutionNotice.items && (
            <ul className="mt-1 list-disc space-y-0.5 pl-4">
              {resolutionNotice.items.map((itemText) => (
                <li key={itemText}>{itemText}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {Boolean(review?.validationError) && (
        <p role="alert" className="mt-3 rounded-lg border border-[var(--danger-border)] bg-[var(--danger-soft)] px-3 py-2 text-xs text-[var(--danger)]">
          {String(review?.validationError)}
        </p>
      )}

      <div className="mt-4 flex flex-wrap gap-2">
        <button
          type="button"
          onClick={handleResolveClick}
          disabled={busy}
          className={`inline-flex items-center gap-2 rounded-lg bg-[var(--accent-strong)] px-4 py-2.5 text-sm font-semibold text-white hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-60`}
        >
          <Check size={16} />
          {busy ? 'Đang tạo JSON...' : 'Áp dụng và tải JSON'}
        </button>
        <button
          type="button"
          onClick={onCancel}
          className={`rounded-lg border border-[var(--border)] bg-[var(--surface-panel)] px-4 py-2.5 text-sm text-[var(--text-secondary)] hover:opacity-90 active:scale-[0.98] ${GPU_TRANSITION_CLASS} focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]`}
        >
          Hủy Export
        </button>
      </div>
    </section>
  );
});

