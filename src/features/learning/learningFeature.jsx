import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  extractKeywords,
  formatErrorMessage,
  normalizeSearchText,
} from '../../utils/textNormalization.js';
import { LLM_MODEL_CATALOG } from '../../engines/llm/modelCatalog.js';
import {
  getAllLearnedKnowledge,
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
} from '../../infrastructure/database/repositories.js';
import {
  clearLearnedKnowledge,
  clearLearningHistory,
  createLearningSnapshot,
  deleteLearningHistoryEntry,
  loadLearnedKnowledge,
  loadLearningHistory,
  loadLearningSettings,
  loadUnknownQuestions,
  recordLearningHistory,
  restoreLearningSnapshot,
  saveLearnedKnowledge,
  saveLearningSettings,
} from '../../utils/chatStorage.js';
import {
  findNearDuplicateKnowledge,
  learnFromCommand,
  parseLearnCommandPayload,
  validateLearnedKnowledge,
} from '../../engines/learning/learningEngine.js';
import {
  AlertTriangle,
  BookOpen,
  Check,
  Clock3,
  Download,
  HelpCircle,
  Loader2,
  Pencil,
  RotateCcw,
  Search,
  Trash2,
  X,
} from 'lucide-react';

const TABS = [
  { id: 'knowledge', label: 'Kiến thức', Icon: BookOpen },
  { id: 'review', label: 'Rà soát', Icon: AlertTriangle },
  { id: 'unknown', label: 'Chưa biết', Icon: HelpCircle },
  { id: 'history', label: 'Lịch sử', Icon: Clock3 },
];

const EMPTY_PAGE_RECORDS = [];

const EXPORT_STAT_LABELS = [
  ['Gốc', 'original'],
  ['Đã học', 'learned'],
  ['Mới thêm', 'added'],
  ['Trùng xử lý', 'duplicates'],
  ['Xung đột', 'conflicts'],
  ['Bỏ qua', 'skipped'],
  ['Tổng hợp nhất', 'total'],
];

function formatDate(value) {
  if (!value) return '';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleString('vi-VN');
}

function historyActionLabel(action) {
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

export default function LearningManager({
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
  onEdit,
  onDelete,
  onClearAll,
  onExport,
  onResolveExport,
  onCancelExport,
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
  llmState = { status: 'not-loaded', progress: null, error: '' },
  onLoadLLM,
  onUnloadLLM,
  onRemoveLLM,
}) {
  const [tab, setTab] = useState('knowledge');
  const [query, setQuery] = useState('');
  const [editing, setEditing] = useState(null);
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState('');
  const [pageState, setPageState] = useState({
    query: null,
    records: [],
    nextCursor: null,
    hasMore: false,
    loading: false,
    error: '',
  });
  const pageRequestRef = useRef(0);
  const legacyItemKeysRef = useRef(new WeakMap());
  const legacyItemKeySequenceRef = useRef(0);
  const getLegacyItemKey = (item, prefix) => {
    if (!item || typeof item !== 'object') return `${prefix}-${String(item)}`;
    let key = legacyItemKeysRef.current.get(item);
    if (!key) {
      key = `${prefix}-${++legacyItemKeySequenceRef.current}`;
      legacyItemKeysRef.current.set(item, key);
    }
    return key;
  };
  const [versionRecords, setVersionRecords] = useState({});
  const [versionLoading, setVersionLoading] = useState({});
  const [versionErrors, setVersionErrors] = useState({});
  const PAGE_SIZE = 50;

  const pageStateMatchesQuery = pageState.query === query;
  const pageRecords = pageStateMatchesQuery ? pageState.records : EMPTY_PAGE_RECORDS;
  const pageCursor = pageStateMatchesQuery ? pageState.nextCursor : null;
  const pageHasMore = pageStateMatchesQuery && pageState.hasMore;
  const pageLoading = Boolean(onLoadPage) &&
    (!pageStateMatchesQuery || pageState.loading);
  const pageError = pageStateMatchesQuery ? pageState.error : '';

  useEffect(() => {
    if (!onLoadPage) return undefined;
    const requestId = ++pageRequestRef.current;

    onLoadPage({ query, limit: PAGE_SIZE, afterId: null })
      .then((page) => {
        if (pageRequestRef.current !== requestId) return;
        setPageState({
          query,
          records: page.records || [],
          nextCursor: page.nextCursor || null,
          hasMore: Boolean(page.hasMore),
          loading: false,
          error: '',
        });
      })
      .catch((error) => {
        if (pageRequestRef.current !== requestId) return;
        setPageState({
          query,
          records: [],
          nextCursor: null,
          hasMore: false,
          loading: false,
          error: formatErrorMessage(error, 'Không tải được kiến thức.'),
        });
      });

    return () => { pageRequestRef.current += 1; };
  }, [query, onLoadPage]);

  const loadMore = async () => {
    if (!onLoadPage || !pageHasMore || pageLoading || !pageCursor) return;
    const requestId = pageRequestRef.current;
    setPageState((current) => current.query === query
      ? { ...current, loading: true, error: '' }
      : current);
    try {
      const page = await onLoadPage({ query, limit: PAGE_SIZE, afterId: pageCursor });
      if (pageRequestRef.current !== requestId) return;
      setPageState((current) => {
        if (current.query !== query) return current;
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
      if (pageRequestRef.current !== requestId) return;
      setPageState((current) => current.query === query
        ? {
          ...current,
          loading: false,
          error: formatErrorMessage(error, 'Không tải thêm được kiến thức.'),
        }
        : current);
    }
  };

  const filtered = useMemo(() => {
    if (onLoadPage) return pageRecords;

    const normalizedQuery = normalizeSearchText(query);
    if (!normalizedQuery) return learned;

    return learned.filter((item) => {
      const searchableText = [
        item.question,
        item.answer,
        ...(Array.isArray(item.keywords) ? item.keywords : []),
      ].join(' ');

      return normalizeSearchText(searchableText).includes(normalizedQuery);
    });
  }, [learned, query, onLoadPage, pageRecords]);

  const startEdit = (item) => {
    setEditing(item.id);
    setQuestion(item.question);
    setAnswer(item.answer);
  };

  const saveEdit = async () => {
    if (!question.trim() || !answer.trim()) return;

    const saved = await onEdit(editing, {
      question: question.trim(),
      answer: answer.trim(),
    });

    if (saved === false) return;
    setEditing(null);
  };

  const deleteItem = async (id) => {
    if (window.confirm('Xóa kiến thức này?')) await onDelete(id);
  };

  const clearAll = async () => {
    if (window.confirm('Xóa toàn bộ kiến thức đã học và câu hỏi chưa biết? Lịch sử học được giữ lại để có thể xem và khôi phục.')) {
      await onClearAll();
    }
  };

  const removeEmbeddingModel = async () => {
    if (window.confirm('Gỡ mô hình embedding và chỉ mục vector pretrained? Kiến thức của bạn vẫn được giữ nguyên.')) {
      await onRemoveEmbeddingModel?.();
    }
  };

  const toggleVersions = async (recordId) => {
    if (versionRecords[recordId]) {
      setVersionRecords((current) => ({ ...current, [recordId]: null }));
      return;
    }
    if (!onLoadVersions) return;
    setVersionLoading((current) => ({ ...current, [recordId]: true }));
    setVersionErrors((current) => ({ ...current, [recordId]: '' }));
    try {
      const versions = await onLoadVersions(recordId);
      setVersionRecords((current) => ({ ...current, [recordId]: versions }));
    } catch (error) {
      setVersionErrors((current) => ({
        ...current,
        [recordId]: formatErrorMessage(error, 'Không tải được lịch sử phiên bản.'),
      }));
    } finally {
      setVersionLoading((current) => ({ ...current, [recordId]: false }));
    }
  };

  useEffect(() => {
    if (!onCancelExport) return undefined;
    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onCancelExport();
      }
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [onCancelExport]);

  const resolveExport = () => {
    const choices = [...document.querySelectorAll('[data-conflict-index]')]
      .map((element) => element.value);
    onResolveExport(choices);
  };

  return (
    <section
      className="demi-learning-overlay fixed inset-0 z-[60] flex items-stretch justify-end"
      role="dialog"
      aria-modal="true"
      aria-label="Quản lý kiến thức học được"
      onClick={(event) => {
        if (event.target === event.currentTarget) onCancelExport?.();
      }}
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
              onClick={() => {
                setTab(id);
                setEditing(null);
              }}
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
                    <button type="button" onClick={() => { if (window.confirm('Gỡ cache Qwen3-0.6B cũ cùng mô hình hội thoại hiện tại? Mô hình tìm kiếm và kho kiến thức sẽ được giữ nguyên.')) onRemoveLLM?.(); }} disabled={!onRemoveLLM || ['loading', 'generating', 'removing'].includes(llmState.status)} className="rounded-lg border border-[var(--danger-border)] bg-[var(--surface-panel)] px-3 py-2 text-xs font-semibold text-[var(--danger)] transition-colors hover:bg-[var(--danger-soft)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)] disabled:cursor-not-allowed disabled:opacity-50">Gỡ model + cache Qwen3 cũ</button>
                  </div>
                </div>
                <p className="mt-2.5 text-xs leading-relaxed text-[var(--text-muted)]">{LLM_MODEL_CATALOG[0].description} Model chỉ được nạp khi bạn yêu cầu. Gỡ model không xóa kho kiến thức hay mô hình tìm kiếm.</p>
                <div className="mt-2.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[var(--text-secondary)]">
                  <span>Trạng thái: {({ 'not-loaded': 'Chưa nạp', loading: 'Đang nạp', loaded: 'Sẵn sàng', generating: 'Đang trả lời', removing: 'Đang gỡ', error: 'Có lỗi' })[llmState.status] || llmState.status}</span>
                  {llmState.device && <span>Backend: {llmState.device === 'webgpu' ? 'WebGPU' : 'WASM'}</span>}
                  {llmState.dtype && <span>Định dạng: {llmState.dtype}</span>}
                  {llmState.cached !== null && <span>{llmState.cached ? 'Nguồn: cache trình duyệt' : 'Nguồn: tải mới'}</span>}
                </div>
                {llmState.progress && (
                  <div className="mt-3">
                    <div className="mb-1 flex justify-between text-xs text-[var(--text-secondary)]">
                      <span>{llmState.progress.status || 'Đang xử lý model'}</span>
                      <span className="font-mono-num">{Number.isFinite(llmState.progress.progress) ? Math.round(llmState.progress.progress) + '%' : '…'}</span>
                    </div>
                    {Number.isFinite(llmState.progress.progress) && <div className="h-2 overflow-hidden rounded-full bg-[var(--surface-panel)]"><div className="h-full rounded-full bg-[var(--accent)] transition-all duration-200" style={{ width: Math.max(0, Math.min(100, llmState.progress.progress)) + '%' }} /></div>}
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
                      <span className="font-mono-num">{Math.round(embeddingState.progress.progress)}%</span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-[var(--surface-panel)]">
                      <div className="h-full rounded-full bg-[var(--accent-alt)]" style={{ width: Math.max(0, Math.min(100, embeddingState.progress.progress)) + '%' }} />
                    </div>
                  </div>
                )}
                {embeddingState.progress?.stage === 'index' && (
                  <p className="font-mono-num mt-2 text-xs text-[var(--text-secondary)]">
                    Đã lập chỉ mục {embeddingState.progress.processed.toLocaleString('vi-VN')} / {embeddingState.progress.total.toLocaleString('vi-VN')} bản ghi
                  </p>
                )}
                {embeddingState.progress?.stage === 'remove-index' && (
                  <p className="font-mono-num mt-2 text-xs text-[var(--text-secondary)]">
                    Đang gỡ chỉ mục {embeddingState.progress.processed.toLocaleString('vi-VN')} / {embeddingState.progress.total.toLocaleString('vi-VN')} bản ghi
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

              <label htmlFor="learning-knowledge-search" className="demi-learning-card mb-3 flex items-center gap-2 rounded-xl border px-3 transition-colors focus-within:border-[var(--accent-border)] focus-within:ring-2 focus-within:ring-[var(--accent)]/20">
                <Search size={16} className="text-[var(--accent-light)]" />
                <input
                  id="learning-knowledge-search"
                  name="learningKnowledgeSearch"
                  type="search"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="Tìm câu hỏi, câu trả lời, từ khóa..."
                  aria-label="Tìm kiếm kiến thức"
                  className="h-10 min-w-0 flex-1 bg-transparent text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] outline-none"
                />
              </label>

              {pageError && <p role="alert" className="mb-3 rounded-lg border border-[var(--danger-border)] bg-[var(--danger-soft)] p-3 text-sm text-[var(--danger)]">{pageError}</p>}
              {pageLoading && filtered.length === 0 ? (
                <EmptyState>Đang tải kiến thức...</EmptyState>
              ) : filtered.length === 0 ? (
                <EmptyState>Chưa có kiến thức phù hợp.</EmptyState>
              ) : (
                <div className="space-y-3">
                  {filtered.map((item) => (
                    <article
                      key={item.id}
                      className="demi-learning-card rounded-xl border p-4"
                    >
                      <div className="flex items-start justify-between gap-3">
                        <div className="min-w-0">
                          <h3 className="font-semibold text-[var(--text-primary)]">
                            {item.question}
                          </h3>
                          <p className="mt-2 whitespace-pre-wrap text-sm text-[var(--text-secondary)]">
                            {item.answer}
                          </p>
                          <p className="mt-2 break-words text-[11px] text-[var(--text-muted)]">
                            {(item.keywords || []).join(' · ')} · {item.status || 'approved'}{item.source === 'user_learning' ? ' · Người dùng dạy' : ''}
                          </p>
                        </div>

                        <div className="flex shrink-0 gap-1">
                          <button
                            type="button"
                            onClick={() => startEdit(item)}
                            title="Sửa"
                            aria-label={`Sửa: ${item.question}`}
                            className="rounded-lg p-2 text-[var(--accent)] transition-colors hover:bg-[var(--accent-soft)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                          >
                            <Pencil size={16} />
                          </button>
                          <button
                            type="button"
                            onClick={() => deleteItem(item.id)}
                            title="Xóa"
                            aria-label={`Xóa: ${item.question}`}
                            className="rounded-lg p-2 text-[var(--danger)] transition-colors hover:bg-[var(--danger-soft)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)]"
                          >
                            <Trash2 size={16} />
                          </button>
                        </div>
                      </div>

                      {editing === item.id && (
                        <div className="mt-3 space-y-2 border-t border-[var(--border)] pt-3">
                          <label htmlFor="learning-edit-question" className="block">
                            <span className="sr-only">Câu hỏi</span>
                            <input
                              id="learning-edit-question"
                              name="learningEditQuestion"
                              type="text"
                              value={question}
                              onChange={(event) => setQuestion(event.target.value)}
                              aria-label="Câu hỏi"
                              maxLength={500}
                              className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--surface-main)] px-3 py-2 text-sm text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/20"
                            />
                          </label>
                          <label htmlFor="learning-edit-answer" className="block">
                            <span className="sr-only">Câu trả lời</span>
                            <textarea
                              id="learning-edit-answer"
                              name="learningEditAnswer"
                              value={answer}
                              onChange={(event) => setAnswer(event.target.value)}
                              aria-label="Câu trả lời"
                              maxLength={10000}
                              rows={4}
                              className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--surface-main)] px-3 py-2 text-sm text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/20"
                            />
                          </label>
                          <div className="flex justify-end gap-2">
                            <button
                              type="button"
                              onClick={() => setEditing(null)}
                              className="rounded-lg border border-[var(--border)] px-3 py-2 text-sm text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                            >
                              Hủy
                            </button>
                            <button
                              type="button"
                              onClick={saveEdit}
                              className="rounded-lg bg-[var(--accent-strong)] px-3 py-2 text-sm font-semibold text-white hover:bg-[var(--accent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                            >
                              Lưu thay đổi
                            </button>
                          </div>
                        </div>
                      )}
                      <div className="mt-3 border-t border-[var(--border)] pt-3">
                        <button
                          type="button"
                          onClick={() => toggleVersions(item.id)}
                          disabled={!onLoadVersions || versionLoading[item.id]}
                          className="rounded-lg border border-[var(--border)] bg-[var(--surface-raised)] px-3 py-1.5 text-xs font-semibold text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-hover)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:opacity-50"
                        >
                          {versionLoading[item.id]
                            ? 'Đang tải phiên bản…'
                            : versionRecords[item.id]
                              ? 'Ẩn lịch sử phiên bản'
                              : 'Lịch sử phiên bản'}
                        </button>
                        {versionErrors[item.id] && <p role="alert" className="mt-2 text-xs text-[var(--danger)]">{versionErrors[item.id]}</p>}
                        {versionRecords[item.id] && (
                          <ol className="mt-3 space-y-2">
                            {versionRecords[item.id].map((version) => (
                              <li key={version.versionId} className="rounded-lg border border-[var(--border)] bg-[var(--surface-raised)] p-3">
                                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                                  <span className="font-semibold text-[var(--text-secondary)]">
                                    {version.status === 'active' ? 'Phiên bản hiện hành' : 'Phiên bản cũ'}
                                  </span>
                                  <time className="font-mono-num text-[var(--text-muted)]">{formatDate(version.createdAt)}</time>
                                </div>
                                <p className="mt-2 text-sm font-medium text-[var(--text-primary)]">{version.content.question}</p>
                                <p className="mt-1 whitespace-pre-wrap text-sm text-[var(--text-secondary)]">{version.content.answer}</p>
                                {version.status !== 'active' && onRestoreVersion && (
                                  <button
                                    type="button"
                                    onClick={async () => {
                                      if (window.confirm('Khôi phục nội dung này thành một phiên bản mới? Các phiên bản hiện có vẫn được giữ lại.')) {
                                        const restored = await onRestoreVersion(version);
                                        if (restored) {
                                          const versions = await onLoadVersions(item.id);
                                          setVersionRecords((current) => ({ ...current, [item.id]: versions }));
                                        }
                                      }
                                    }}
                                    className="mt-2 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-1.5 text-xs font-semibold text-[var(--text-primary)] hover:brightness-110 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                                  >
                                    Khôi phục phiên bản này
                                  </button>
                                )}
                              </li>
                            ))}
                          </ol>
                        )}
                      </div>
                    </article>
                  ))}
                </div>
              )}
              {onLoadPage && pageHasMore && (
                <div className="mt-4 flex justify-center">
                  <button type="button" onClick={loadMore} disabled={pageLoading} className="rounded-lg border border-[var(--border)] bg-[var(--surface-panel)] px-4 py-2 text-sm font-semibold text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:opacity-50">
                    {pageLoading ? 'Đang tải...' : 'Tải thêm kiến thức'}
                  </button>
                </div>
              )}

              <div className="mt-5 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={onExport}
                  className="inline-flex items-center gap-2 rounded-lg bg-[var(--accent-strong)] px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[var(--accent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                >
                  <Download size={16} />
                  Export JSON
                </button>
                <button type="button" onClick={onExportBackup} className="inline-flex items-center gap-2 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-4 py-2.5 text-sm font-semibold text-[var(--text-primary)] transition-colors hover:brightness-110 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]">Export Backup</button>
                <button type="button" onClick={onImportBackup} className="inline-flex items-center gap-2 rounded-lg border border-[var(--accent-border)] bg-[var(--surface-panel)] px-4 py-2.5 text-sm font-semibold text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]">Import Backup</button>
                <button type="button" onClick={onExportStreamingBackup} className="inline-flex items-center gap-2 rounded-lg border border-[var(--success-border)] bg-[var(--success-soft)] px-4 py-2.5 text-sm font-semibold text-[var(--success)] transition-colors hover:brightness-110 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--success)]">Export Streaming</button>
                <button type="button" onClick={onImportStreamingBackup} className="inline-flex items-center gap-2 rounded-lg border border-[var(--success-border)] bg-[var(--surface-panel)] px-4 py-2.5 text-sm font-semibold text-[var(--success)] transition-colors hover:bg-[var(--success-soft)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--success)]">Import Streaming</button>
                <button
                  type="button"
                  onClick={clearAll}
                  className="inline-flex items-center gap-2 rounded-lg border border-[var(--danger-border)] bg-[var(--surface-panel)] px-4 py-2.5 text-sm font-semibold text-[var(--danger)] transition-colors hover:bg-[var(--danger-soft)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)]"
                >
                  <Trash2 size={16} />
                  Xóa toàn bộ
                </button>
              </div>
            </>
          )}

          {tab === 'review' && (
            <div className="space-y-3">
              {reviewProposals.length ? reviewProposals.map((proposal) => (
                <article key={proposal.proposalId} className="demi-learning-card rounded-xl border p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="font-semibold text-[var(--text-primary)]">Đề xuất cập nhật knowledge</h3>
                    <span className="font-mono-num text-xs text-[var(--text-muted)]">{formatDate(proposal.createdAt)}</span>
                  </div>
                  <p className="font-mono-num mt-1 text-xs text-[var(--text-muted)]">
                    Mức tương đồng: {Number.isFinite(proposal.similarity) ? Math.round(proposal.similarity * 100) + '%' : 'chưa xác định'}
                  </p>
                  <div className="mt-3 grid gap-3 sm:grid-cols-2">
                    <section className="rounded-lg border border-[var(--border)] bg-[var(--surface-raised)] p-3">
                      <h4 className="text-xs font-semibold text-[var(--text-muted)]">Đang lưu</h4>
                      <p className="mt-2 text-sm font-semibold text-[var(--text-primary)]">{proposal.originalRecord.question}</p>
                      <p className="mt-1 whitespace-pre-wrap text-sm text-[var(--text-secondary)]">{proposal.originalRecord.answer}</p>
                    </section>
                    <section className="rounded-lg border border-[var(--warning-border)] bg-[var(--warning-soft)] p-3">
                      <h4 className="text-xs font-semibold text-[var(--warning)]">Đề xuất</h4>
                      <p className="mt-2 text-sm font-semibold text-[var(--text-primary)]">{proposal.proposedRecord.question}</p>
                      <p className="mt-1 whitespace-pre-wrap text-sm text-[var(--text-secondary)]">{proposal.proposedRecord.answer}</p>
                    </section>
                  </div>
                  <div className="mt-3 flex justify-end gap-2">
                    <button
                      type="button"
                      onClick={() => onResolveReview?.(proposal.proposalId, 'reject')}
                      className="rounded-lg border border-[var(--border)] px-3 py-2 text-xs font-semibold text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                    >
                      Từ chối
                    </button>
                    <button
                      type="button"
                      onClick={() => onResolveReview?.(proposal.proposalId, 'accept')}
                      className="inline-flex items-center gap-1 rounded-lg bg-[var(--accent-strong)] px-3 py-2 text-xs font-semibold text-white hover:bg-[var(--accent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                    >
                      <Check size={14} />
                      Chấp thuận phiên bản mới
                    </button>
                  </div>
                </article>
              )) : <EmptyState>Không có đề xuất nào đang chờ rà soát.</EmptyState>}
            </div>
          )}

          {tab === 'unknown' && (
            <div className="space-y-3">
              {unknown.length ? (
                unknown.map((item) => (
                  <article
                    key={getLegacyItemKey(item, 'unknown')}
                    className="demi-learning-card rounded-xl border p-4"
                  >
                    <p className="font-medium text-[var(--text-primary)]">{item.question}</p>
                    <p className="font-mono-num mt-1 text-xs text-[var(--text-muted)]">
                      {formatDate(item.createdAt)}
                    </p>
                  </article>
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
                    onClick={() => {
                      if (window.confirm('Xóa toàn bộ lịch sử học? Kiến thức đã học và câu hỏi chưa biết sẽ không bị ảnh hưởng.')) {
                        onClearHistory?.();
                      }
                    }}
                    className="inline-flex items-center gap-2 rounded-lg border border-[var(--danger-border)] bg-[var(--surface-panel)] px-3 py-2 text-xs font-semibold text-[var(--danger)] hover:bg-[var(--danger-soft)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)]"
                  >
                    <Trash2 size={14} />
                    Xóa toàn bộ lịch sử
                  </button>
                </div>
              )}
              {history.length ? (
                history.map((item, index) => (
                  <article
                    key={getLegacyItemKey(item, 'history')}
                    className="demi-learning-card rounded-xl border p-4"
                  >
                    <div className="flex items-center justify-between gap-3">
                      <div className="flex items-center gap-2 text-xs font-semibold text-[var(--accent)]">
                        <Clock3 size={14} />
                        {historyActionLabel(item.action)}
                      </div>
                      <button
                        type="button"
                        aria-label={`Xóa lịch sử: ${item.question || item.id || index + 1}`}
                        onClick={() => {
                          if (window.confirm('Xóa mục lịch sử này? Dữ liệu kiến thức hiện tại không bị ảnh hưởng.')) {
                            onDeleteHistoryEntry?.(index);
                          }
                        }}
                        className="rounded-lg p-1.5 text-[var(--danger)] hover:bg-[var(--danger-soft)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--danger)]"
                        title="Xóa mục lịch sử"
                      >
                        <Trash2 size={15} />
                      </button>
                    </div>
                    <p className="mt-1 text-sm text-[var(--text-primary)]">
                      {item.question || item.id || 'Thay đổi dữ liệu'}
                    </p>
                    <p className="font-mono-num mt-1 text-xs text-[var(--text-muted)]">
                      {formatDate(item.at)}
                    </p>
                    {item.before && (
                      <button
                        type="button"
                        onClick={() => {
                          if (window.confirm('Khôi phục trạng thái kiến thức trước thay đổi này?')) {
                            onRestore(item.before);
                          }
                        }}
                        className="mt-2 inline-flex items-center gap-1 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-1.5 text-xs font-semibold text-[var(--text-primary)] hover:brightness-110 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                      >
                        <RotateCcw size={13} />
                        Khôi phục trước thay đổi
                      </button>
                    )}
                  </article>
                ))
              ) : (
                <EmptyState>Lịch sử học đã được xóa hoặc chưa có thao tác nào.</EmptyState>
              )}
            </div>
          )}

          {exportReview && (
            <ExportConflictReview
              review={exportReview}
              onResolve={resolveExport}
              onCancel={onCancelExport}
            />
          )}
        </div>
      </div>
    </section>
  );
}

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

export function useLearningManagement({ appendBotReply, clearExportReview }) {
  const [learnedKnowledge, setLearnedKnowledge] = useState([]);
  const [learnedTotal, setLearnedTotal] = useState(0);
  const [reviewProposals, setReviewProposals] = useState([]);
  const [unknownQuestions, setUnknownQuestions] = useState(() => loadUnknownQuestions());
  const [learningHistory, setLearningHistory] = useState(() => loadLearningHistory());
  const [learningCount, setLearningCount] = useState(getStoredLearningCount);

  const handleBootstrapInitialized = useCallback((result) => {
    setLearnedKnowledge(result.learnedRecords);
    setLearnedTotal(result.learnedTotal);
    setReviewProposals(result.reviewProposals);
  }, []);

  const handleBootstrapFailure = useCallback(() => {
    setLearnedKnowledge([]);
    setLearnedTotal(0);
  }, []);

  const refreshLearnedKnowledge = async () => {
    const { records, total } = await loadLearnedKnowledgeOverview();
    setLearnedKnowledge(records);
    setLearnedTotal(total);
    return { records, total };
  };

  const refreshReviewProposals = async () => {
    const proposals = await getPendingLearnedKnowledgeReviews();
    setReviewProposals(proposals);
    return proposals;
  };

  const refreshAfterFullRestore = async () => {
    await refreshLearnedKnowledge();
    await refreshReviewProposals();
    setUnknownQuestions(loadUnknownQuestions());
    setLearningHistory(loadLearningHistory());
    setLearningCount(getStoredLearningCount());
  };

  const commitLearningMirrorAndHistory = async ({ action, id, question, before, mirrorEntries }) => {
    const legacyMirrorSaved = saveLearnedKnowledge(mirrorEntries);
    await refreshLearnedKnowledge();
    const historySaved = recordLearningHistory({ action, id, question, before });
    setLearningHistory(loadLearningHistory());
    return { legacyMirrorSaved, historySaved };
  };

  const handleLearnCommand = async (payload) => {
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
      appendBotReply(result.error);
      return;
    }

    if (result.reviewRequired) {
      try {
        await createLearnedKnowledgeReviewProposal({
          recordId: result.duplicate.id,
          proposedRecord: result.entry,
          similarity: result.similarity,
        });
        await refreshReviewProposals();
        appendBotReply('Đã tạo đề xuất rà soát vì nội dung gần trùng. Kiến thức hiện tại vẫn được giữ nguyên; hãy mở Quản lý học tập để chấp thuận hoặc từ chối.');
      } catch (error) {
        appendBotReply(`Không tạo được đề xuất rà soát: ${formatErrorMessage(error)}`);
      }
      return;
    }

    const before = createLearningSnapshot();
    try {
      await saveLearnedKnowledgeRecord(result.entry);
    } catch (error) {
      appendBotReply(`Không lưu được kiến thức vào IndexedDB: ${formatErrorMessage(error)}`);
      return;
    }

    const legacyLearned = loadLearnedKnowledge();
    const { legacyMirrorSaved, historySaved } = await commitLearningMirrorAndHistory({
      action: 'learn',
      id: result.entry.id,
      question: result.entry.question,
      before,
      mirrorEntries: [result.entry, ...legacyLearned.filter((item) => item.id !== result.entry.id)],
    });
    const nextLearningCount = getStoredLearningCount() + 1;
    const countSaved = saveLearningSettings({
      ...loadLearningSettings(),
      learningCount: nextLearningCount,
    });
    setLearningCount(nextLearningCount);
    const successMessage = 'Đã học câu hỏi mới thành công! Kiến thức được sử dụng ngay.';
    const persistenceWarnings = [];
    if (!legacyMirrorSaved) persistenceWarnings.push('bản sao tương thích localStorage chưa cập nhật');
    if (!historySaved) persistenceWarnings.push('không lưu được lịch sử thao tác');
    if (!countSaved) persistenceWarnings.push('không lưu được bộ đếm lượt học');
    appendBotReply(
      persistenceWarnings.length
        ? `${successMessage} Lưu ý: ${persistenceWarnings.join(' và ')}.`
        : successMessage
    );
  };

  const handleResolveReviewProposal = async (proposalId, decision) => {
    const before = createLearningSnapshot();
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

      const nextLearned = await getAllLearnedKnowledge();
      const { legacyMirrorSaved, historySaved } = await commitLearningMirrorAndHistory({
        action: 'update',
        id: result.record.id,
        question: result.record.question,
        before,
        mirrorEntries: nextLearned,
      });
      const nextLearningCount = learningCount + 1;
      saveLearningSettings({ ...loadLearningSettings(), learningCount: nextLearningCount });
      setLearningCount(nextLearningCount);
      appendBotReply(
        legacyMirrorSaved && historySaved
          ? 'Đã chấp thuận đề xuất. Phiên bản cũ vẫn được giữ trong lịch sử.'
          : 'Đã chấp thuận và lưu phiên bản mới. Một bản sao tương thích hoặc lịch sử thao tác chưa được cập nhật.'
      );
      return true;
    } catch (error) {
      appendBotReply(`Không thể xử lý đề xuất: ${formatErrorMessage(error)}`);
      return false;
    }
  };

  const handleRestoreLearnedVersion = async (version) => {
    const before = createLearningSnapshot();
    try {
      await saveLearnedKnowledgeRecord({
        ...version.content,
        id: version.recordId,
        status: 'approved',
        updatedAt: new Date().toISOString(),
      });
      const nextLearned = await getAllLearnedKnowledge();
      const { legacyMirrorSaved, historySaved } = await commitLearningMirrorAndHistory({
        action: 'restore',
        id: version.recordId,
        question: version.content.question,
        before,
        mirrorEntries: nextLearned,
      });
      if (!legacyMirrorSaved || !historySaved) {
        appendBotReply('Đã khôi phục thành phiên bản mới; một bản sao tương thích hoặc lịch sử thao tác chưa được cập nhật.');
      }
      return true;
    } catch (error) {
      appendBotReply(`Không thể khôi phục phiên bản: ${formatErrorMessage(error)}`);
      return false;
    }
  };

  const handleRestoreLearning = async (snapshot) => {
    const before = createLearningSnapshot();
    if (!restoreLearningSnapshot(snapshot)) {
      appendBotReply('Không thể khôi phục dữ liệu học.');
      return;
    }

    const restoredLearned = loadLearnedKnowledge();
    try {
      await replaceAllLearnedKnowledge(restoredLearned);
    } catch (error) {
      appendBotReply(`Khôi phục localStorage thành công nhưng không đồng bộ được IndexedDB: ${formatErrorMessage(error)}`);
      return;
    }
    await refreshLearnedKnowledge();
    setUnknownQuestions(loadUnknownQuestions());
    recordLearningHistory({
      action: 'restore',
      question: 'Khôi phục bản sao lưu học tập',
      before,
    });
    setLearningHistory(loadLearningHistory());
  };

  const handleDeleteHistoryEntry = (index) => {
    if (!deleteLearningHistoryEntry(index)) {
      appendBotReply('Không thể xóa mục lịch sử. Dữ liệu lưu trữ có thể không hợp lệ.');
      return false;
    }
    setLearningHistory(loadLearningHistory());
    return true;
  };

  const handleClearLearningHistory = () => {
    if (!clearLearningHistory()) {
      appendBotReply('Không thể xóa lịch sử học. Dữ liệu lưu trữ có thể không hợp lệ.');
      return false;
    }
    setLearningHistory([]);
    appendBotReply('Đã xóa toàn bộ lịch sử thao tác. Kiến thức đã học và câu hỏi chưa biết vẫn được giữ nguyên.');
    return true;
  };

  const handleEditLearned = async (id, patch) => {
    const question = typeof patch?.question === 'string' ? patch.question.trim() : '';
    const answer = typeof patch?.answer === 'string' ? patch.answer.trim() : '';
    const validation = validateLearnedKnowledge({ question, answer });
    if (!validation.valid) {
      appendBotReply(validation.error);
      return false;
    }

    const updatedEntry = await getLearnedKnowledgeRecord(id);
    if (!updatedEntry) return false;
    const candidates = await getLearnedKnowledgeCandidates(question);
    const duplicate = findNearDuplicateKnowledge(question, candidates, { excludeId: id })?.item;
    if (duplicate) {
      appendBotReply(`Câu hỏi này gần trùng với kiến thức “${duplicate.question}”. Hãy chỉnh sửa mục đã có để tránh tạo hai câu trả lời cạnh tranh.`);
      return false;
    }

    const before = createLearningSnapshot();
    const nextEntry = {
      ...updatedEntry,
      question,
      answer,
      keywords: extractKeywords(question),
      updatedAt: new Date().toISOString(),
    };
    try {
      await saveLearnedKnowledgeRecord(nextEntry);
    } catch (error) {
      appendBotReply(`Không lưu được thay đổi vào IndexedDB: ${formatErrorMessage(error)}`);
      return false;
    }
    const legacyLearned = loadLearnedKnowledge();
    const nextLearned = legacyLearned.some((item) => item.id === id)
      ? legacyLearned.map((item) => item.id === id ? nextEntry : item)
      : [...legacyLearned, nextEntry];
    const { legacyMirrorSaved, historySaved } = await commitLearningMirrorAndHistory({
      action: 'edit',
      id,
      question,
      before,
      mirrorEntries: nextLearned,
    });
    if (!legacyMirrorSaved) appendBotReply('Đã lưu kiến thức trong IndexedDB nhưng bản sao tương thích localStorage chưa cập nhật.');
    if (!historySaved) appendBotReply('Đã lưu kiến thức nhưng không ghi được lịch sử thao tác.');
    return true;
  };

  const handleDeleteLearned = async (id) => {
    const item = learnedKnowledge.find((entry) => entry.id === id);
    const before = createLearningSnapshot();

    try {
      await removeLearnedKnowledgeRecord(id);
    } catch (error) {
      appendBotReply(`Không thể xóa kiến thức khỏi IndexedDB: ${formatErrorMessage(error)}`);
      return;
    }

    const remainingLearned = loadLearnedKnowledge().filter((entry) => entry.id !== id);
    const { legacyMirrorSaved, historySaved } = await commitLearningMirrorAndHistory({
      action: 'delete',
      id,
      question: item?.question,
      before,
      mirrorEntries: remainingLearned,
    });
    if (!legacyMirrorSaved) appendBotReply('Đã xóa kiến thức trong IndexedDB nhưng bản sao tương thích localStorage chưa cập nhật.');
    if (!historySaved) appendBotReply('Đã xóa kiến thức nhưng không ghi được lịch sử thao tác.');
  };

  const handleClearLearned = async () => {
    const before = createLearningSnapshot();
    try {
      await replaceAllLearnedKnowledge([]);
    } catch (error) {
      appendBotReply(`Không thể xóa kho kiến thức trong IndexedDB: ${formatErrorMessage(error)}`);
      return;
    }

    clearLearnedKnowledge();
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
  };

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
    loadLearnedKnowledgePage: getLearnedKnowledgePage,
  };
}

function StatCard({ label, value }) {
  return (
    <div className="demi-learning-card rounded-xl border p-3">
      <p className="text-xs text-[var(--text-muted)]">{label}</p>
      <strong className="font-mono-num mt-1 block text-xl font-bold text-[var(--text-primary)]">{value}</strong>
    </div>
  );
}

function EmptyState({ children }) {
  return (
    <p className="py-10 text-center text-sm text-[var(--text-muted)]">{children}</p>
  );
}

function ExportConflictReview({ review, onResolve, onCancel }) {
  return (
    <section
      aria-label="Giải quyết xung đột Export"
      className="mt-5 rounded-2xl border border-[var(--warning-border)] bg-[var(--warning-soft)] p-4"
    >
      <h3 className="font-bold text-[var(--text-primary)]">
        Kiểm tra xung đột trước khi Export
      </h3>
      <p className="mt-1 text-xs text-[var(--warning)]">
        Chọn cách xử lý cho từng trường hợp. Không có câu trả lời khác nhau nào
        bị ghi đè tự động.
      </p>

      <div className="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
        {EXPORT_STAT_LABELS.map(([label, key]) => (
          <div key={key} className="demi-learning-card rounded-lg border p-2">
            <span className="block text-[var(--text-muted)]">{label}</span>
            <strong className="font-mono-num text-base text-[var(--text-primary)]">
              {review.stats[key] ?? 0}
            </strong>
          </div>
        ))}
      </div>

      <div className="mt-3 space-y-3">
        {review.conflicts.map((conflict, conflictIndex) => (
          <div
            key={conflict.entry?.id || `${conflict.entry?.question || 'conflict'}-${conflict.reason || 'unknown'}`}
            className="demi-learning-card rounded-xl border p-3"
          >
            <p className="text-xs font-semibold text-[var(--text-muted)]">
              {conflict.reason}
            </p>
            <p className="mt-2 text-sm font-semibold text-[var(--text-primary)]">
              {conflict.entry?.question || '(Câu hỏi rỗng)'}
            </p>
            <p className="mt-1 text-xs text-[var(--text-secondary)]">
              Đã có: {conflict.existing?.answer || '(Không có bản ghi hiện tại)'}
            </p>
            <p className="mt-1 text-xs text-[var(--text-secondary)]">
              Đã học: {conflict.entry?.answer || '(Trống)'}
            </p>
            <label htmlFor={`learning-conflict-action-${conflictIndex}`} className="mt-3 block">
              <span className="sr-only">Cách xử lý xung đột {conflictIndex + 1}</span>
              <select
                id={`learning-conflict-action-${conflictIndex}`}
                name={`learningConflictAction-${conflictIndex}`}
                data-conflict-index={conflictIndex}
                defaultValue=""
                className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--surface-main)] px-3 py-2 text-sm text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/20"
              >
                <option value="" disabled>
                  Chọn cách xử lý xung đột
                </option>
                <option value="keep_existing">Giữ bản ghi hiện tại</option>
                <option value="keep_learned">Dùng câu trả lời đã học (giữ riêng nếu khác phạm vi)</option>
                <option value="skip">Bỏ qua mục này</option>
              </select>
            </label>
          </div>
        ))}
      </div>

      <div className="mt-4 flex flex-wrap gap-2">
        <button
          type="button"
          onClick={onResolve}
          className="inline-flex items-center gap-2 rounded-lg bg-[var(--accent-strong)] px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[var(--accent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
        >
          <Check size={16} />
          Áp dụng và tải JSON
        </button>
        <button
          type="button"
          onClick={onCancel}
          className="rounded-lg border border-[var(--border)] bg-[var(--surface-panel)] px-4 py-2.5 text-sm text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
        >
          Hủy Export
        </button>
      </div>
    </section>
  );
}
