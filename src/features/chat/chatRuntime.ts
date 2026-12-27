import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  calculateSimilarity,
  findBestAnswer,
} from './../../engines/retrieval/chatbotEngine.ts';
import {
  getCustomKnowledgeCount,
  getGenerationCutoverStatus,
  getKnowledgeMetadata,
  getLearnedKnowledgeCount,
  getLearnedKnowledgePage,
  getPendingLearnedKnowledgeReviews,
  openKnowledgeDatabase,
  replaceKnowledgeSource,
  rollbackActiveGeneration,
  searchKnowledgeCandidates,
  searchKnowledgeHybridCandidates,
  setKnowledgeMetadata,
} from './../../infrastructure/database/knowledgeDatabase.ts';
import {
  clearChatHistory,
  loadChatHistory,
  loadUnknownQuestions,
  purgeDeprecatedKnowledgeLocalStorage,
  recordUnknownQuestion,
  saveChatHistory,
} from './../../utils/chatStorage.ts';
import {
  DEFAULT_LLM_MODEL,
  DEFAULT_LLM_MODEL_ID,
  LLM_ERROR_PREFIX,
  LLM_IDLE_UNLOAD_MS,
  normalizeConversationHistory,
} from './../../engines/llm/modelCatalog.ts';
import {
  computeQueryCoverage,
  createAbortError,
  extractDocumentIdentifiers,
  extractKeywords,
  foldVietnameseText,
  formatErrorMessage,
  formatKnowledgeSourceLabel,
  getSurrogateSafeSliceIndex,
  normalizeSearchText,
  sliceTextHeadSafe,
  tokenizeDemfText,
  KNOWLEDGE_SOURCES,
} from './../../utils/textNormalization.ts';
import { createKnowledgeSearchClient, createLLMClient, recycleKnowledgeWorker } from './../../infrastructure/workers/workerClients.ts';
import { cleanupIncompleteKnowledgeRestores } from './../../infrastructure/backup/knowledgeBackup.ts';
import { SQLITE_SCHEMA_VERSION } from './../../infrastructure/database/generationIndexing.ts';
import type { GenerationKnowledgeRecord } from './../../infrastructure/database/generationIndexing.ts';
import type { KnowledgeEntry } from './../../engines/retrieval/chatbotEngine.ts';

let messageIdSequence = 0;

export const TIER1_DIRECT_THRESHOLD = 0.85;
export const TIER2_LLM_THRESHOLD = 0.55;
export const TIER3_INSUFFICIENT_DATA_MESSAGE =
  'Chưa tìm thấy dữ liệu chính xác cho câu hỏi này trong kho tri thức. Bạn có thể bấm "Dạy bot câu này" hoặc dùng lệnh /learn [câu hỏi] | [câu trả lời] để bổ sung kiến thức mới.';
export const LLM_LOCAL_FALLBACK_NOTE =
  'Lưu ý: Câu trả lời từ mô hình AI cục bộ (Gemma 3 270M), không nằm trong kho tri thức.';

export type ChatAnswerResult = ReturnType<typeof findBestAnswer> & {
  questionCoverage?: number;
  vectorScore?: number;
  lexicalScore?: number;
  bm25Raw?: number;
  matchedIdentifiers?: string[];
};
type ChatContextEntry = GenerationKnowledgeRecord;
export type ChatCitation = {
  id?: string;
  question: string;
  answer?: string;
  source?: string;
  categoryId?: string;
  score?: unknown;
};

type LLMGenerateResult = {
  workerReset?: boolean;
  device?: string | null;
  dtype?: string | null;
  [key: string]: unknown;
};

export interface ChatMessage {
  id?: string;
  sender?: string;
  role?: string;
  text?: string;
  content?: string;
  time?: string;
  isStreaming?: boolean;
  isTyping?: boolean;
  aiMode?: string;
  citations?: ChatCitation[];
  tokensPerSec?: unknown;
  tokenCount?: unknown;
  knowledgeSource?: string;
  knowledgeOrigin?: string;
  unknownQuestion?: string;
  llmFallback?: boolean;
  llmFallbackNote?: string;
  [key: string]: unknown;
}

type SearchClientLike = ReturnType<typeof createKnowledgeSearchClient>;
type LLMClientLike = ReturnType<typeof createLLMClient>;

interface BootstrapProgress {
  name: string;
  label: string;
  status: string;
}

interface BootstrapProgressState {
  key: string;
  status: string;
  progress: BootstrapProgress | null;
  error: string;
}

interface BootstrapOptions {
  knowledgeData: { qaData: unknown[] };
  baseDataSignature: string;
  searchClient: SearchClientLike;
  onProgress?: (progress: BootstrapProgress) => void;
  timeoutMs?: number;
  signal?: AbortSignal;
}

interface ChatOrchestratorDeps {
  getSearchClient: () => SearchClientLike | null;
  isIndexReady: () => boolean;
  getBundledKnowledge: () => KnowledgeEntry[];
  onSearchError?: (error: unknown) => void;
  hybridSearch?: (question: string) => Promise<GenerationKnowledgeRecord[]>;
  lexicalSearch?: (question: string) => Promise<GenerationKnowledgeRecord[]>;
}

interface ChatControllerConfig {
  isTyping?: boolean;
  isStreaming?: boolean;
  isDataLoading?: boolean;
  isTypingRef?: { current: boolean } | null;
  isStreamingRef?: { current: boolean } | null;
  isDataLoadingRef?: { current: boolean } | null;
  setMessages: (updater: ChatMessage[] | ((prev: ChatMessage[]) => ChatMessage[])) => void;
  messages?: ChatMessage[];
  getMessages?: (() => ChatMessage[]) | undefined;
  knowledgeData: { qaData: KnowledgeEntry[] };
  searchClientRef: { current: SearchClientLike | null };
  indexReadyRef: { current: boolean };
  clearAllTimers: () => void;
  setIsTyping: (value: boolean) => void;
  setIsStreaming: (value: boolean) => void;
  appendBotReply: (text: string) => void;
  handleLearnCommand: (args: string) => void;
  handleImportButtonClick: () => void;
  handleExportButtonClick: () => void;
  clearLLMIdleUnload: () => void;
  thinkingTimerRef: { current: ReturnType<typeof setTimeout> | null };
  llmState?: LLMRuntimeState | null;
  llmStatusRef?: { current: string } | null;
  llmClientRef: { current: LLMClientLike | null };
  setUnknownQuestions: (items: ReturnType<typeof loadUnknownQuestions>) => void;
  startTypewriterReply: (text: string, metadata?: Record<string, unknown>) => void;
  scheduleLLMIdleUnload: () => void;
  beginLLMGeneration: () => number;
  activeBotIdRef: { current: string | null };
  setLLMState: (updater: LLMRuntimeState | ((prev: LLMRuntimeState) => LLMRuntimeState)) => void;
  isCurrentLLMGeneration: (generationId: number) => boolean;
  stopStreamingCleanly: () => void;
  clearConversation: () => void;
  beginConversationTurn?: () => number;
  isCurrentConversationTurn?: (turnId: number) => boolean;
  streamFlushRef?: { current: (() => void) | null } | null;
  streamRafCancelRef?: { current: (() => void) | null } | null;
}

interface UseChatConversationDeps {
  llmState: { status: string };
  llmClientRef: { current: LLMClientLike | null };
  invalidateLLMGeneration: () => void;
  clearLLMIdleUnload: () => void;
  stopLLMGeneration: () => Promise<void>;
  scheduleLLMIdleUnload: () => void;
}

interface UseDemiBootstrapOptions {
  knowledgeData: { qaData: unknown[] };
  baseDataSignature: string;
  searchClientRef: { current: SearchClientLike | null };
  indexReadyRef: { current: boolean };
  onInitialized: (result: unknown) => void;
  onFailure: (error: unknown) => void;
}

export interface LLMRuntimeState {
  status: string;
  progress: { status?: string; progress?: number; [key: string]: unknown } | null;
  error: string;
  modelId: string;
  device: string | null;
  dtype: string | null;
  cached: boolean | null;
}

export interface EmbeddingRuntimeState {
  status: string;
  progress: { stage?: string; progress?: number; processed?: number; total?: number; [key: string]: unknown } | null;
  error: string;
}

export function createMessageId(prefix = 'msg') {
  messageIdSequence += 1;
  return `${prefix}-${Date.now().toString(36)}-${messageIdSequence}`;
}

export function formatMessageTime(date = new Date()) {
  const value = date instanceof Date ? date : new Date(date);
  if (Number.isNaN(value.getTime())) return '00:00';
  return `${String(value.getHours()).padStart(2, '0')}:${String(value.getMinutes()).padStart(2, '0')}`;
}

export function getNextStreamIndex(total: number, current: number, step = 3) {
  if (typeof total !== 'number' || total <= 0) return 0;
  return Math.min(total, Math.max(0, current || 0) + Math.max(1, step || 1));
}

export function parseSlashCommand(rawText: string) {
  if (typeof rawText !== 'string') return null;
  const trimmed = rawText.trim();
  const match = trimmed.match(/^\/([a-z]+)(?:\s+([\s\S]*))?$/i);
  if (!match) return null;
  return {
    name: match[1].toLowerCase(),
    args: (match[2] ?? '').trim(),
  };
}

export const HELP_COMMAND_MESSAGE =
  'Lệnh hỗ trợ:\n' +
  '/learn [câu hỏi] | [câu trả lời] — dạy kiến thức mới\n' +
  '/import — chọn demi-knowledge.json; đồng bộ kho kiến thức\n' +
  '/export — tải dữ liệu kiến thức đã hợp nhất\n' +
  '/clear — xóa cuộc trò chuyện hiện tại\n' +
  '/help — xem hướng dẫn\n\n' +
  'Phím tắt tiện lợi:\n' +
  'Ctrl/Cmd + K — mở Quản lý học tập và tìm nhanh tri thức\n' +
  'Esc — dừng phản hồi ngay hoặc đóng hộp thoại đang mở\n' +
  'Mũi tên lên / xuống (↑/↓) — gọi lại câu hỏi gần nhất khi ô nhập trống\n\n' +
  'Dùng mục Học tập để lọc nguồn/danh mục, xem trước, sao lưu hoặc khôi phục dữ liệu.\n' +
  'Dữ liệu /learn được lưu trong trình duyệt hiện tại. Muốn cập nhật dữ liệu đóng gói, hãy /export, kiểm tra nội dung rồi cập nhật dự án.';

const CONVERSATIONAL_FILLER_TOKENS = new Set([
  'ban', 'minh', 'toi', 'em', 'anh', 'chi',
  'cua', 'la', 'co', 'khong', 'the', 'vay', 'nao', 'gi', 'sao',
  'nhu', 'voi', 'cho', 'duoc', 'hay', 'va', 'nay', 'kia', 'do', 'thi', 'ma',
  'o', 'trong', 'ra', 'vao', 've', 'de', 'khi', 'neu', 'ai', 'dau',
  'nha', 'nhe', 'roi',
  'is', 'are', 'am', 'i', 'me', 'my', 'you', 'it', 'this', 'that',
  'how', 'what', 'why', 'when', 'where', 'who', 'please',
  'a', 'an', 'and', 'or', 'to', 'of', 'in', 'on', 'for', 'with',
]);

function extractSignificantTokens(text: string) {
  return extractKeywords(normalizeSearchText(text)).filter(
    (token) => token.length >= 2 && !CONVERSATIONAL_FILLER_TOKENS.has(token)
  );
}

const GREETING_OR_ACK_PHRASES = new Set([
  'xin chao', 'xin chao demi', 'xin chao ban', 'chao', 'chao ban', 'chao demi',
  'chao em', 'chao anh', 'chao chi', 'hello', 'hi', 'hey', 'hi demi', 'hello demi',
  'chao buoi sang', 'chao buoi chieu', 'chao buoi toi', 'cam on', 'cam on ban',
  'cam on demi', 'cam on nhe', 'cam on nha', 'cam on nhieu', 'thanks', 'thank you',
  'ok', 'oke', 'okay', 'ok ban', 'ok nhe', 'vang', 'vang a', 'da', 'da vang',
  'u', 'um', 'uh', 'tam biet', 'bye', 'goodbye', 'ban khoe khong', 'khoe khong',
  'rat vui duoc gap ban', 'tot lam', 'hay qua', 'duoc roi', 'hieu roi',
]);

const FOLLOW_UP_START_PATTERN =
  /^(?:vay|the|con|the con|vay thi|ngoai ra|them nua|chi tiet|cu the|giai thich them|noi them|ro hon|vi du|tai sao vay|vi sao the|nhu the nao|ra sao|bao nhieu|la sao|nghia la gi)\b/i;

const FOLLOW_UP_DEICTIC_PATTERN =
  /\b(?:kia|ay|no|cai do|viec do|truong hop do|truong hop kia|van de do|quy dinh do|dieu do|chu de do|muc do|khoan do|truong hop nay|van de nay|quy dinh nay|dieu nay|cai nay|viec nay|chi tiet hon|cu the hon|the nao)\b/i;

function normalizeForGreetingCheck(text: string): string {
  return foldVietnameseText(text)
    .replace(/[^\p{L}\p{N}\s]+/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function isSocialGreetingOrFiller(text: unknown): boolean {
  if (typeof text !== 'string') return true;
  const trimmed = text.trim();
  if (!trimmed) return true;
  const normalized = normalizeForGreetingCheck(trimmed);
  if (!normalized) return true;
  if (GREETING_OR_ACK_PHRASES.has(normalized)) return true;

  const strippedGreetingPrefix = normalized
    .replace(/^(?:xin chao|chao|hello|hi|hey|cam on|thanks|thank you|ok|oke|okay|vang|da)\b\s*/i, '')
    .replace(/\b(?:demi|ban|em|anh|chi|nhe|nha|a|oi|nhieu|rat nhieu)\b/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!strippedGreetingPrefix || GREETING_OR_ACK_PHRASES.has(strippedGreetingPrefix)) {
    return true;
  }
  return false;
}

function isValidExpansionCandidateMessage(message: ChatMessage | null | undefined): string | null {
  if (!message || message.isError || message.isStreaming) return null;
  const isUser = message.sender === 'user' || message.role === 'user';
  if (!isUser) return null;
  const rawText = typeof message.text === 'string'
    ? message.text
    : (typeof message.content === 'string' ? message.content : '');
  const trimmed = rawText.trim();
  if (!trimmed) return null;
  if (trimmed.startsWith('/') || parseSlashCommand(trimmed) !== null) return null;
  if (isSocialGreetingOrFiller(trimmed)) return null;
  return trimmed;
}

function needsConversationalExpansion(query: string): boolean {
  const trimmed = query.trim();
  if (!trimmed) return false;
  if (trimmed.startsWith('/') || parseSlashCommand(trimmed) !== null) return false;
  if (isSocialGreetingOrFiller(trimmed)) return false;

  const folded = normalizeForGreetingCheck(trimmed);
  if (FOLLOW_UP_START_PATTERN.test(folded) || FOLLOW_UP_DEICTIC_PATTERN.test(folded)) {
    return true;
  }

  const tokens = tokenizeDemfText(trimmed);
  const identifiers = extractDocumentIdentifiers(trimmed);
  if (tokens.length <= 4 && identifiers.length === 0) {
    const meaningful = extractSignificantTokens(trimmed);
    return meaningful.length <= 2;
  }
  return false;
}

export function expandConversationalQuery(
  currentQuery: string,
  rawMessages: ChatMessage[] = [],
  excludeIds: string[] = [],
): { expandedQuery: string; contextQuestions: string[]; wasExpanded: boolean } {
  const cleanQuery = typeof currentQuery === 'string' ? currentQuery.trim() : '';
  if (!cleanQuery || !needsConversationalExpansion(cleanQuery)) {
    return {
      expandedQuery: cleanQuery,
      contextQuestions: [],
      wasExpanded: false,
    };
  }

  const excluded = new Set(excludeIds.filter(Boolean));
  const history = Array.isArray(rawMessages) ? rawMessages : [];
  const validPriorQuestions: string[] = [];

  for (let i = history.length - 1; i >= 0; i -= 1) {
    const item = history[i];
    if (item?.id && excluded.has(item.id)) continue;
    const candidateText = isValidExpansionCandidateMessage(item);
    if (!candidateText) continue;
    validPriorQuestions.push(candidateText);
    if (validPriorQuestions.length === 1 && !needsConversationalExpansion(candidateText)) {
      break;
    }
    if (validPriorQuestions.length >= 2) {
      break;
    }
  }

  if (validPriorQuestions.length === 0) {
    return {
      expandedQuery: cleanQuery,
      contextQuestions: [],
      wasExpanded: false,
    };
  }

  const contextQuestions = validPriorQuestions.reverse();
  const expandedQuery = sliceTextHeadSafe(`${contextQuestions.join(' ')} ${cleanQuery}`, 600);
  return {
    expandedQuery,
    contextQuestions,
    wasExpanded: true,
  };
}

export function isValidKnowledgeSourceLabel(source: unknown): boolean {
  if (typeof source !== 'string') return false;
  const trimmed = source.trim();
  if (!trimmed) return false;
  return (KNOWLEDGE_SOURCES as readonly string[]).includes(trimmed) || trimmed === 'user_learning';
}

function getCoverageMeaningfulTokenCount(query: string): number {
  const tokens = tokenizeDemfText(query);
  const seen = new Set<string>();
  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i];
    const folded = foldVietnameseText(tok);
    if (CONVERSATIONAL_FILLER_TOKENS.has(folded)) continue;
    if (!/\d/.test(tok) && tok.length < 2) continue;
    seen.add(folded);
  }
  return seen.size;
}

export function evaluateDirectAnswerCoverage(
  query: string,
  entry: KnowledgeEntry | ChatContextEntry | null | undefined,
  precomputedCoverage?: number,
  matchedIdentifiers?: string[],
): boolean {
  if (!entry || typeof entry.answer !== 'string' || !entry.answer.trim()) return false;
  const cleanQuery = typeof query === 'string' ? query.trim() : '';
  if (!cleanQuery) return false;

  const normalizedQuery = normalizeSearchText(cleanQuery);
  const normalizedEntryQuestion = typeof entry.question === 'string'
    ? normalizeSearchText(entry.question)
    : '';
  if (normalizedQuery && normalizedEntryQuestion && normalizedQuery === normalizedEntryQuestion) {
    return true;
  }

  const coverage = typeof precomputedCoverage === 'number' && Number.isFinite(precomputedCoverage)
    ? precomputedCoverage
    : computeQueryCoverage(
        cleanQuery,
        typeof entry.question === 'string' ? entry.question : '',
        entry.answer,
        entry.keywords,
      );

  const meaningfulCount = getCoverageMeaningfulTokenCount(cleanQuery);
  if (meaningfulCount >= 6) {
    const matchedApprox = Math.round(coverage * meaningfulCount);
    if ((matchedIdentifiers?.length ?? 0) > 0 && matchedApprox <= 2) {
      return false;
    }
    return coverage >= 0.58;
  }
  if (meaningfulCount >= 3) {
    return coverage >= 0.5;
  }
  if (meaningfulCount >= 1) {
    return coverage >= 0.5;
  }
  return Boolean(normalizedEntryQuestion && normalizedQuery && normalizedEntryQuestion === normalizedQuery);
}

export function formatTier1DirectAnswer(entry: KnowledgeEntry | ChatContextEntry): string {
  const answerText = typeof entry.answer === 'string' ? entry.answer.trim() : '';
  const sourceLabel = formatKnowledgeSourceLabel(entry.source, 'origin');
  if (!answerText) return '';
  if (/(?:^|\n)Nguồn:\s*/u.test(answerText)) {
    return answerText;
  }
  return `${answerText}\n\nNguồn: ${sourceLabel}`;
}

export interface AnswerTierEvaluation {
  tier: 1 | 2 | 3;
  score: number;
  directAnswerEligible: boolean;
  useLLM: boolean;
  reason: string;
}

export function evaluateAnswerTier(
  result: ChatAnswerResult | null | undefined,
  query = '',
): AnswerTierEvaluation {
  const rawScore = typeof result?.score === 'number' && Number.isFinite(result.score)
    ? Math.min(1, Math.max(0, result.score))
    : 0;
  const entry = result?.entry ?? null;
  const hasValidAnswer = Boolean(entry && typeof entry.answer === 'string' && entry.answer.trim());
  const hasValidSource = Boolean(entry && isValidKnowledgeSourceLabel(entry.source));

  if (!result || rawScore < TIER2_LLM_THRESHOLD || !hasValidAnswer) {
    return {
      tier: 3,
      score: rawScore,
      directAnswerEligible: false,
      useLLM: false,
      reason: 'insufficient_score',
    };
  }

  if (rawScore >= TIER1_DIRECT_THRESHOLD) {
    const coverageOk = evaluateDirectAnswerCoverage(
      query || (typeof result.question === 'string' ? result.question : ''),
      entry,
      result.questionCoverage,
      result.matchedIdentifiers,
    );
    if (hasValidSource && coverageOk) {
      return {
        tier: 1,
        score: rawScore,
        directAnswerEligible: true,
        useLLM: false,
        reason: 'direct_high_confidence',
      };
    }
    return {
      tier: 2,
      score: rawScore,
      directAnswerEligible: false,
      useLLM: true,
      reason: !hasValidSource ? 'invalid_source' : 'insufficient_coverage',
    };
  }

  return {
    tier: 2,
    score: rawScore,
    directAnswerEligible: false,
    useLLM: true,
    reason: 'medium_confidence_synthesis',
  };
}

function isCandidateRelevantToQuery(
  item: KnowledgeEntry | ChatContextEntry | null | undefined,
  query: string,
  querySignificantTokens: string[],
) {
  if (!item || typeof item.answer !== 'string' || !item.answer.trim()) return false;
  const score = (item as { score?: unknown }).score;
  if (typeof score === 'number' && Number.isFinite(score) && score >= 0.45) {
    return true;
  }
  const lexicalScore = (item as { lexicalScore?: unknown }).lexicalScore;
  if (typeof lexicalScore === 'number' && Number.isFinite(lexicalScore) && lexicalScore >= 0.45) {
    return true;
  }

  const phrases = [
    item.question,
    ...(Array.isArray(item.keywords) ? item.keywords : []),
  ].filter((phrase): phrase is string => typeof phrase === 'string' && Boolean(phrase.trim()));

  if (!phrases.length) return false;
  if (phrases.some((phrase) => calculateSimilarity(query, phrase) >= 0.30)) {
    return true;
  }

  const queryIdents = new Set(extractDocumentIdentifiers(query));
  if (queryIdents.size > 0) {
    const itemIdents = extractDocumentIdentifiers([phrases.join(' '), item.answer].join(' '));
    if (itemIdents.some((ident) => queryIdents.has(ident))) {
      return true;
    }
  }

  if (querySignificantTokens.length < 1) {
    return false;
  }

  const candidateTokens = new Set(extractSignificantTokens(phrases.join(' ')));
  let matchedCount = 0;
  for (const token of querySignificantTokens) {
    if (candidateTokens.has(token)) matchedCount += 1;
  }
  if (matchedCount >= 2) {
    return true;
  }
  // Cho phép khớp 1 từ khóa đặc trưng (ví dụ tên riêng "demi") khi nó xuất hiện ở câu hỏi.
  if (matchedCount === 1) {
    const foldedQueryTokens = new Set(querySignificantTokens.map(foldVietnameseText));
    const questionTokens = extractSignificantTokens(String(item.question || '')).map(foldVietnameseText);
    return questionTokens.some((token) => token.length >= 3 && foldedQueryTokens.has(token));
  }
  return false;
}

function selectRelevantContextEntries(
  result: ChatAnswerResult | null | undefined,
  retrievedContext: ChatContextEntry[] = [],
  query = '',
) {
  const candidates = Array.isArray(retrievedContext) ? retrievedContext : [];
  const hasPrimaryEntry = (result?.status === 'matched' || result?.status === 'ambiguous') && Boolean(result?.entry);
  const matchedEntryId = result?.entry?.id;
  const matchedEntrySource = result?.entry?.source;
  const querySignificantTokens = query ? extractSignificantTokens(query) : [];

  const relevantSecondary = candidates.filter((item) => {
    if (hasPrimaryEntry && item.id === matchedEntryId && (!matchedEntrySource || !item.source || item.source === matchedEntrySource)) {
      return false;
    }
    return isCandidateRelevantToQuery(item, query, querySignificantTokens);
  });

  return [
    ...(hasPrimaryEntry && result?.entry ? [result.entry as KnowledgeEntry] : []),
    ...relevantSecondary,
  ].slice(0, 3) as Array<KnowledgeEntry | ChatContextEntry>;
}

export function buildLLMContext(
  result: ChatAnswerResult | null | undefined,
  retrievedContext: ChatContextEntry[] = [],
  query = '',
  { includeSource = false }: { includeSource?: boolean } = {},
) {
  return selectRelevantContextEntries(result, retrievedContext, query).map((item, index) => ({
    title: item.question || item.id || `Tài liệu ${index + 1}`,
    content: item.answer || (Array.isArray(item.keywords) ? item.keywords.join(', ') : ''),
    ...(includeSource && typeof item.source === 'string' && item.source.trim()
      ? { source: item.source.trim() }
      : {}),
  }));
}

export function buildMessageCitations(
  result: ChatAnswerResult | null | undefined,
  retrievedContext: ChatContextEntry[] = [],
  query = '',
) {
  const seen = new Set<string>();
  const citations: ChatCitation[] = [];
  const pushItem = (
    item: KnowledgeEntry | ChatContextEntry | null | undefined,
    score: number | null | undefined = null,
  ) => {
    if (!item || typeof item !== 'object') return;
    const question = typeof item.question === 'string' && item.question.trim()
      ? item.question.trim()
      : (typeof item.title === 'string' && item.title.trim() ? item.title.trim() : '');
    const answer = typeof item.answer === 'string' ? item.answer.trim() : '';
    if (!question || !answer) return;
    const key = `${item.id || ''}::${question}`;
    if (seen.has(key)) return;
    seen.add(key);
    citations.push({
      ...(typeof item.id === 'string' && item.id ? { id: item.id } : {}),
      question,
      answer: sliceTextHeadSafe(answer, 320),
      source: (item.source || 'bundled') as string,
      categoryId: (item.categoryId || item.category || 'general') as string,
      ...(typeof score === 'number' && Number.isFinite(score) ? { score } : {}),
    });
  };

  if ((result?.status === 'matched' || result?.status === 'ambiguous') && result?.entry) {
    pushItem(result.entry, result.score);
  }
  for (const item of selectRelevantContextEntries(result, retrievedContext, query)) {
    if (citations.length >= 3) break;
    pushItem(item, item?.id && item.id === result?.entry?.id ? result.score : null);
  }
  return citations.slice(0, 3);
}

export function createChatOrchestrator({
  getSearchClient,
  isIndexReady,
  getBundledKnowledge,
  onSearchError = () => {},
  hybridSearch = searchKnowledgeHybridCandidates,
  lexicalSearch = searchKnowledgeCandidates,
}: ChatOrchestratorDeps) {
  return {
    async retrieve(question: string) {
      try {
        const searchClient = getSearchClient();
        if (isIndexReady() && searchClient) {
          const searchResult = await searchClient.searchDetailed(question) as {
            result: ChatAnswerResult;
            candidates?: ChatContextEntry[];
          };
          return {
            result: searchResult.result,
            retrievedContext: searchResult.candidates || [],
          };
        }

        const candidates = await hybridSearch(question);
        return {
          result: findBestAnswer(question, candidates) as ChatAnswerResult,
          retrievedContext: candidates.slice(0, 3),
        };
      } catch (error) {
        onSearchError(error);
        try {
          const candidates = await lexicalSearch(question);
          return {
            result: findBestAnswer(question, candidates) as ChatAnswerResult,
            retrievedContext: candidates.slice(0, 3),
          };
        } catch (fallbackError) {
          onSearchError(fallbackError);
          const bundled = getBundledKnowledge().map((item) => (
            item && typeof item === 'object' && !item.source
              ? { ...item, source: 'bundled' }
              : item
          ));
          return {
            result: findBestAnswer(question, bundled) as ChatAnswerResult,
            retrievedContext: [],
          };
        }
      }
    },

    shouldUseLLM(result: ChatAnswerResult, llmStatus: string, query = '') {
      if (llmStatus !== 'loaded') return false;
      const evaluation = evaluateAnswerTier(result, query);
      return evaluation.tier === 2 && evaluation.useLLM;
    },
  };
}

export function createChatController({
  isTyping = false,
  isStreaming = false,
  isDataLoading = false,
  isTypingRef = null,
  isStreamingRef = null,
  isDataLoadingRef = null,
  setMessages,
  messages = [],
  getMessages = undefined,
  knowledgeData,
  searchClientRef,
  indexReadyRef,
  clearAllTimers,
  setIsTyping,
  setIsStreaming,
  appendBotReply,
  handleLearnCommand,
  handleImportButtonClick,
  handleExportButtonClick,
  clearLLMIdleUnload,
  thinkingTimerRef,
  llmState = null,
  llmStatusRef = null,
  llmClientRef,
  setUnknownQuestions,
  startTypewriterReply,
  scheduleLLMIdleUnload,
  beginLLMGeneration,
  activeBotIdRef,
  setLLMState,
  isCurrentLLMGeneration,
  stopStreamingCleanly,
  clearConversation,
  beginConversationTurn = () => 1,
  isCurrentConversationTurn = () => true,
  streamFlushRef = null,
  streamRafCancelRef = null,
}: ChatControllerConfig) {
  const getLiveLLMStatus = () => llmStatusRef?.current ?? llmState?.status ?? 'not-loaded';
  const isBusy = () => Boolean(
    (isTypingRef ? isTypingRef.current : isTyping) ||
    (isStreamingRef ? isStreamingRef.current : isStreaming) ||
    (isDataLoadingRef ? isDataLoadingRef.current : isDataLoading)
  );
  const orchestrator = createChatOrchestrator({
    getSearchClient: () => searchClientRef.current,
    isIndexReady: () => indexReadyRef.current,
    getBundledKnowledge: () => knowledgeData.qaData,
    onSearchError: (error) => {
      console.warn('Demi: tìm kiếm thất bại; đang dùng phương án dự phòng.', error);
    },
  });

  const handleClearHistory = () => {
    stopStreamingCleanly();
    clearConversation();
  };

  const executeCommand = (command: { name: string; args: string }) => {
    clearAllTimers();
    setIsTyping(false);
    setIsStreaming(false);

    switch (command.name) {
      case 'help':
      case 'lenh':
        appendBotReply(HELP_COMMAND_MESSAGE);
        return;
      case 'learn':
        handleLearnCommand(command.args);
        return;
      case 'import':
        handleImportButtonClick();
        return;
      case 'export':
        handleExportButtonClick();
        return;
      case 'clear':
        handleClearHistory();
        return;
      default:
        appendBotReply('Không nhận diện được lệnh. Gõ /help để xem lệnh hỗ trợ.');
    }
  };

  const handleSendMessage = (rawText: string) => {
    const cleanText = typeof rawText === 'string' ? rawText.trim() : '';
    if (!cleanText || isBusy()) return;

    const command = parseSlashCommand(cleanText);
    if (command && command.name === 'clear') {
      handleClearHistory();
      return;
    }

    const userMsg = {
      id: createMessageId('user'),
      sender: 'user',
      text: cleanText,
      time: formatMessageTime(new Date()),
    };
    setMessages((prev) => [...prev, userMsg]);

    if (command) {
      executeCommand(command);
      return;
    }

    const rawMessagesBeforeTurn = typeof getMessages === 'function' ? getMessages() : messages;
    const { expandedQuery: retrievalQuery } = expandConversationalQuery(
      cleanText,
      rawMessagesBeforeTurn,
      [userMsg.id],
    );

    const turnId = beginConversationTurn();
    clearLLMIdleUnload();
    setIsTyping(true);
    clearAllTimers();
    const startDelayMs = getLiveLLMStatus() === 'loaded' ? 0 : 120;
    thinkingTimerRef.current = setTimeout(async () => {
      thinkingTimerRef.current = null;
      if (!isCurrentConversationTurn(turnId)) return;

      let result: ChatAnswerResult;
      let retrievedContext: ChatContextEntry[];
      try {
        ({ result, retrievedContext } = await orchestrator.retrieve(retrievalQuery));
      } catch (retrieveError) {
        if (!isCurrentConversationTurn(turnId)) return;
        setIsTyping(false);
        setIsStreaming(false);
        appendBotReply(`Không thể tra cứu kiến thức lúc này: ${formatErrorMessage(retrieveError)}`);
        return;
      }
      if (!isCurrentConversationTurn(turnId)) return;

      const tierEval = evaluateAnswerTier(result, cleanText);
      const isTier3Insufficient = tierEval.tier === 3;

      if (isTier3Insufficient) {
        recordUnknownQuestion(cleanText);
        setUnknownQuestions(loadUnknownQuestions());
      }

      const liveStatus = getLiveLLMStatus();
      const shouldUseGroundedLLM = orchestrator.shouldUseLLM(result, liveStatus, cleanText);
      const isLLMFallback = isTier3Insufficient && liveStatus === 'loaded' && Boolean(llmClientRef.current);
      const shouldUseLLM = shouldUseGroundedLLM || isLLMFallback;
      const llmContext = shouldUseLLM
        ? buildLLMContext(result, retrievedContext, retrievalQuery, { includeSource: true })
        : [];
      const citations = isTier3Insufficient && llmContext.length === 0
        ? []
        : buildMessageCitations(result, retrievedContext, retrievalQuery);

      if (!shouldUseLLM || !llmClientRef.current) {
        const entrySource = result.entry?.source || '';
        const isUserLearned = entrySource === 'learned' || entrySource === 'user_learning';
        if (isTier3Insufficient || !result.entry?.answer) {
          startTypewriterReply(
            TIER3_INSUFFICIENT_DATA_MESSAGE,
            { aiMode: 'knowledge', unknownQuestion: cleanText },
          );
        } else {
          const directAnswerText = tierEval.tier === 1 || isValidKnowledgeSourceLabel(entrySource)
            ? formatTier1DirectAnswer(result.entry)
            : String(result.entry.answer || result.answer);
          startTypewriterReply(
            directAnswerText,
            {
              aiMode: 'knowledge',
              ...(entrySource ? { knowledgeSource: entrySource } : {}),
              ...(isUserLearned ? { knowledgeOrigin: 'user_learning' } : {}),
              ...(citations.length ? { citations } : {}),
            },
          );
        }
        if (llmClientRef.current && ['loaded', 'error'].includes(liveStatus)) {
          scheduleLLMIdleUnload();
        }
        return;
      }

      const generationId = beginLLMGeneration();
      const botId = createMessageId('bot-llm');
      activeBotIdRef.current = botId;
      setIsTyping(false);
      setIsStreaming(true);
      setLLMState((current: LLMRuntimeState) => ({ ...current, status: 'generating', error: '' }));
      setMessages((prev) => [
        ...prev,
        {
          id: botId,
          sender: 'bot',
          text: '',
          time: formatMessageTime(new Date()),
          isStreaming: true,
          aiMode: 'llm',
          ...(isLLMFallback
            ? {
                llmFallback: true,
                llmFallbackNote: LLM_LOCAL_FALLBACK_NOTE,
                unknownQuestion: cleanText,
              }
            : {}),
          ...(citations.length ? { citations } : {}),
        },
      ]);

      const nowMs = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
      let streamStartedAt = 0;
      let streamedTokenCount = 0;
      const computeSpeedMeta = () => {
        if (streamedTokenCount <= 0 || !streamStartedAt) return {};
        const elapsedSec = Math.max(0.05, (nowMs() - streamStartedAt) / 1000);
        return {
          tokenCount: streamedTokenCount,
          tokensPerSec: Number((streamedTokenCount / elapsedSec).toFixed(1)),
        };
      };

      let pendingTokenBuffer = '';
      let pendingTokenRaf: number | null = null;
      const cancelPendingTokenFlush = () => {
        if (pendingTokenRaf !== null && typeof cancelAnimationFrame === 'function') {
          cancelAnimationFrame(pendingTokenRaf);
          pendingTokenRaf = null;
        }
      };
      const takePendingTokens = () => {
        const buffered = pendingTokenBuffer;
        pendingTokenBuffer = '';
        return buffered;
      };
      const flushPendingTokens = () => {
        cancelPendingTokenFlush();
        const buffered = takePendingTokens();
        if (!buffered) return;
        const speedMeta = computeSpeedMeta();
        setMessages((prev) => prev.map((message) =>
          message.id === botId
            ? { ...message, text: message.text + buffered, isStreaming: true, ...speedMeta }
            : message
        ));
      };
      const flushStream = () => {
        cancelPendingTokenFlush();
        const buffered = takePendingTokens();
        const speedMeta = computeSpeedMeta();
        setMessages((prev) => prev.map((message) =>
          message.id === botId
            ? {
                ...message,
                text: message.text + buffered,
                isStreaming: false,
                stopped: true,
                ...speedMeta,
              }
            : message
        ));
      };
      if (streamFlushRef) {
        streamFlushRef.current = flushStream;
      }
      if (streamRafCancelRef) {
        streamRafCancelRef.current = cancelPendingTokenFlush;
      }

      try {
        const rawMessages = typeof getMessages === 'function' ? getMessages() : messages;
        const history = normalizeConversationHistory(rawMessages, {
          excludeIds: [userMsg.id, botId],
        });
        const generationResult = await llmClientRef.current.generate({
          prompt: cleanText,
          history,
          context: llmContext,
          ...(isLLMFallback && llmContext.length === 0 ? { fallbackMode: true } : {}),
        }, {
          onToken: (token) => {
            if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId) || !token) return;
            if (!streamStartedAt) streamStartedAt = nowMs();
            streamedTokenCount += 1;
            pendingTokenBuffer += token;
            if (typeof requestAnimationFrame !== 'function') {
              flushPendingTokens();
              return;
            }
            if (pendingTokenRaf === null) {
              pendingTokenRaf = requestAnimationFrame(() => {
                pendingTokenRaf = null;
                if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId)) {
                  pendingTokenBuffer = '';
                  return;
                }
                flushPendingTokens();
              });
            }
          },
          onReset: () => {
            cancelPendingTokenFlush();
            pendingTokenBuffer = '';
            streamStartedAt = 0;
            streamedTokenCount = 0;
            if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId)) return;
            setMessages((prev) => prev.map((message) =>
              message.id === botId ? { ...message, text: '' } : message
            ));
          },
        }) as LLMGenerateResult;

        cancelPendingTokenFlush();
        const remainingTokens = takePendingTokens();
        if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId)) return;
        const finalSpeedMeta = computeSpeedMeta();
        setMessages((prev) => prev.map((message) =>
          message.id === botId
            ? {
                ...message,
                text: message.text + remainingTokens,
                isStreaming: false,
                ...finalSpeedMeta,
              }
            : message
        ));
        activeBotIdRef.current = null;
        setIsStreaming(false);
        setLLMState((current: LLMRuntimeState) => generationResult?.workerReset
          ? {
              ...current,
              status: 'not-loaded',
              device: null,
              dtype: null,
              cached: null,
              error: '',
            }
          : {
              ...current,
              status: 'loaded',
              device: generationResult.device ?? current.device,
              dtype: generationResult.dtype ?? current.dtype,
            });
        scheduleLLMIdleUnload();
      } catch (error) {
        cancelPendingTokenFlush();
        const remainingTokens = takePendingTokens();
        if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId)) return;
        const message = formatErrorMessage(error, 'Lỗi suy luận không xác định.');
        const finalSpeedMeta = computeSpeedMeta();
        setMessages((prev) => prev.map((item) =>
          item.id === botId
            ? {
                ...item,
                text: (item.text + remainingTokens) || `${LLM_ERROR_PREFIX} ${message}`,
                isError: true,
                isStreaming: false,
                ...finalSpeedMeta,
              }
            : item
        ));
        activeBotIdRef.current = null;
        setIsStreaming(false);
        setLLMState((current: LLMRuntimeState) => ({ ...current, status: 'error', error: message }));
        scheduleLLMIdleUnload();
      } finally {
        if (streamFlushRef?.current === flushStream) streamFlushRef.current = null;
        if (streamRafCancelRef?.current === cancelPendingTokenFlush) streamRafCancelRef.current = null;
      }
    }, startDelayMs);
  };

  return { handleSendMessage, handleClearHistory };
}

export function useChatConversation({
  llmState,
  llmClientRef,
  invalidateLLMGeneration,
  clearLLMIdleUnload,
  stopLLMGeneration,
  scheduleLLMIdleUnload,
}: UseChatConversationDeps) {
  const [messages, setMessages] = useState<ChatMessage[]>(() => loadChatHistory());
  const [isTyping, setIsTyping] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const thinkingTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const streamingTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const streamingRafRef = useRef<number | null>(null);
  const activeBotIdRef = useRef<string | null>(null);
  const streamFlushRef = useRef<(() => void) | null>(null);
  const streamRafCancelRef = useRef<(() => void) | null>(null);
  const conversationTurnRef = useRef(0);

  const beginConversationTurn = useCallback(() => {
    conversationTurnRef.current += 1;
    return conversationTurnRef.current;
  }, []);

  const isCurrentConversationTurn = useCallback(
    (turnId: number) => turnId === conversationTurnRef.current,
    []
  );

  const clearAllTimers = useCallback(() => {
    if (thinkingTimerRef.current) {
      clearTimeout(thinkingTimerRef.current);
      thinkingTimerRef.current = null;
    }
    if (streamingTimerRef.current) {
      clearInterval(streamingTimerRef.current);
      streamingTimerRef.current = null;
    }
    if (streamingRafRef.current !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(streamingRafRef.current);
      streamingRafRef.current = null;
    }
    if (streamRafCancelRef.current) {
      streamRafCancelRef.current();
      streamRafCancelRef.current = null;
    }
  }, []);

  useEffect(() => () => clearAllTimers(), [clearAllTimers]);

  useEffect(() => {
    if (isStreaming) return;
    if (messages.length === 0) {
      clearChatHistory();
      return;
    }
    saveChatHistory(messages);
  }, [messages, isStreaming]);

  const llmStatusRef = useRef(llmState.status);
  llmStatusRef.current = llmState.status;

  const stopStreamingCleanly = useCallback(() => {
    beginConversationTurn();
    clearAllTimers();
    invalidateLLMGeneration();
    clearLLMIdleUnload();
    streamFlushRef.current?.();
    streamFlushRef.current = null;
    const status = llmStatusRef.current;
    if (llmClientRef.current && ['loaded', 'generating', 'error'].includes(status)) {
      if (status === 'generating') stopLLMGeneration();
      scheduleLLMIdleUnload();
    }
    const activeId = activeBotIdRef.current;
    if (activeId) {
      setMessages((previous) => previous.map((message) =>
        message.id === activeId ? { ...message, isStreaming: false, stopped: true } : message
      ));
      activeBotIdRef.current = null;
    }
    setIsTyping(false);
    setIsStreaming(false);
  }, [
    beginConversationTurn,
    clearAllTimers,
    clearLLMIdleUnload,
    invalidateLLMGeneration,
    llmClientRef,
    scheduleLLMIdleUnload,
    stopLLMGeneration,
  ]);

  const startTypewriterReply = useCallback((fullText: string, metadata: Record<string, unknown> = {}) => {
    const botId = createMessageId('bot');
    const timestamp = formatMessageTime(new Date());
    activeBotIdRef.current = botId;

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    if (prefersReducedMotion) {
      setMessages((previous) => [
        ...previous,
        { id: botId, sender: 'bot', text: fullText, time: timestamp, isStreaming: false, ...metadata },
      ]);
      activeBotIdRef.current = null;
      setIsTyping(false);
      setIsStreaming(false);
      return;
    }

    setIsTyping(false);
    setIsStreaming(true);

    const streamStep = Math.max(2, Math.ceil(fullText.length / 55));
    let cursor = getSurrogateSafeSliceIndex(
      fullText,
      getNextStreamIndex(fullText.length, 0, streamStep),
    );
    setMessages((previous) => [
      ...previous,
      {
        id: botId,
        sender: 'bot',
        text: fullText.slice(0, cursor),
        time: timestamp,
        isStreaming: cursor < fullText.length,
        ...metadata,
      },
    ]);

    if (cursor >= fullText.length) {
      activeBotIdRef.current = null;
      setIsStreaming(false);
      return;
    }

    const advanceFrame = (stepChars: number) => {
      cursor = getSurrogateSafeSliceIndex(
        fullText,
        getNextStreamIndex(fullText.length, cursor, stepChars),
      );
      const done = cursor >= fullText.length;
      setMessages((previous) => previous.map((message) =>
        message.id === botId
          ? {
              ...message,
              text: fullText.slice(0, cursor),
              isStreaming: !done,
            }
          : message
      ));
      if (done) {
        clearAllTimers();
        activeBotIdRef.current = null;
        setIsStreaming(false);
      }
      return done;
    };

    if (typeof requestAnimationFrame === 'function') {
      let lastTick = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const charsPerMs = Math.max(0.18, fullText.length / 900);
      const tick = (now: number) => {
        if (activeBotIdRef.current !== botId) return;
        const deltaMs = Math.max(12, Math.min(48, (now || Date.now()) - lastTick));
        lastTick = now || Date.now();
        const stepChars = Math.max(2, Math.round(charsPerMs * deltaMs));
        if (!advanceFrame(stepChars)) {
          streamingRafRef.current = requestAnimationFrame(tick);
        }
      };
      streamingRafRef.current = requestAnimationFrame(tick);
      return;
    }

    streamingTimerRef.current = setInterval(() => {
      advanceFrame(streamStep);
    }, 16);
  }, [clearAllTimers]);

  const appendBotReply = useCallback((text: string) => {
    setMessages((previous) => [
      ...previous,
      {
        id: createMessageId('bot'),
        sender: 'bot',
        text,
        time: formatMessageTime(new Date()),
        isStreaming: false,
      },
    ]);
  }, []);

  const clearConversation = useCallback(() => {
    clearChatHistory();
    setMessages([]);
  }, []);

  return {
    messages,
    setMessages,
    isTyping,
    setIsTyping,
    isStreaming,
    setIsStreaming,
    thinkingTimerRef,
    activeBotIdRef,
    streamFlushRef,
    streamRafCancelRef,
    clearAllTimers,
    stopStreamingCleanly,
    startTypewriterReply,
    appendBotReply,
    clearConversation,
    beginConversationTurn,
    isCurrentConversationTurn,
  };
}

// ---- App bootstrap and model runtime hooks (merged from runtimeHooks.js) ----

const DEFAULT_STEP_TIMEOUT_MS = 120_000;
const BOOTSTRAP_ABORT_MESSAGE = 'Tác vụ khởi tạo Demi đã bị hủy.';

let bootstrapOperationDrain: Promise<void> = Promise.resolve();

function registerBootstrapOperationDrain(operation: Promise<unknown>) {
  bootstrapOperationDrain = Promise.all([
    bootstrapOperationDrain,
    operation.then(() => undefined, () => undefined),
  ]).then(() => undefined);
}

function waitForBootstrapOperationDrain(signal?: AbortSignal): Promise<void> {
  if (!signal) return bootstrapOperationDrain;
  if (signal.aborted) return Promise.reject(createAbortError(BOOTSTRAP_ABORT_MESSAGE));

  return new Promise((resolve, reject) => {
    const onAbort = () => {
      cleanup();
      reject(createAbortError(BOOTSTRAP_ABORT_MESSAGE));
    };
    const cleanup = () => signal.removeEventListener('abort', onAbort);
    signal.addEventListener('abort', onAbort, { once: true });
    bootstrapOperationDrain.then(() => {
      cleanup();
      resolve();
    });
  });
}

function throwIfAborted(signal?: AbortSignal) {
  if (signal?.aborted) throw createAbortError(BOOTSTRAP_ABORT_MESSAGE);
}

/**
 * Timeout hoặc abort dừng chuỗi khởi tạo; thao tác lưu trữ đang chạy
 * không thể bị hủy an toàn và phải tự hoàn tất trước khi được giải phóng.
 */
async function runStep<T>(
  name: string,
  label: string,
  operation: (signal: AbortSignal) => T | Promise<T>,
  onProgress: (progress: BootstrapProgress) => void,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<T> {
  throwIfAborted(signal);
  const reportProgress = (progress: BootstrapProgress) => {
    try {
      onProgress(progress);
    } catch (error) {
      console.warn('Demi: không thể cập nhật tiến độ bootstrap.', error);
    }
  };

  const stepController = new AbortController();
  const { signal: stepSignal } = stepController;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let resolveAbort: () => void = () => {};
  const abortPromise = new Promise<void>((resolve) => {
    resolveAbort = () => resolve();
  });
  abortPromise.catch(() => undefined);

  const abortFromParent = () => {
    resolveAbort();
    stepController.abort();
  };

  signal?.addEventListener('abort', abortFromParent, { once: true });
  if (signal?.aborted) abortFromParent();
  reportProgress({ name, label, status: 'running' });

  const operationPromise = Promise.resolve().then(() => {
    throwIfAborted(stepSignal);
    return operation(stepSignal);
  });
  operationPromise.catch(() => undefined);

  const timeoutPromise = new Promise<void>((resolve) => {
    timer = setTimeout(() => {
      resolve();
      // Hủy signal của bước để các đoạn code sau await không tiếp tục ghi dữ liệu.
      stepController.abort();
    }, timeoutMs);
  });
  timeoutPromise.catch(() => undefined);

  try {
    const outcome = await Promise.race([
      operationPromise.then(
        (value) => ({ kind: 'ok', value }),
        (error) => ({ kind: 'error', error })
      ),
      timeoutPromise.then(() => ({ kind: 'timeout' })),
      abortPromise.then(() => ({ kind: 'abort' })),
    ]) as { kind: string; value?: unknown; error?: unknown };

    if (outcome.kind === 'ok') {
      reportProgress({ name, label, status: 'complete' });
      return outcome.value as T;
    }

    let error: Error;
    if (outcome.kind === 'timeout') {
      error = new Error('Quá thời gian khi thực hiện bước: ' + label + '.');
      error.name = 'TimeoutError';
    } else if (outcome.kind === 'abort') {
      error = createAbortError(BOOTSTRAP_ABORT_MESSAGE);
    } else {
      error = outcome.error as Error;
    }

    const interrupted = outcome.kind === 'abort' ||
      outcome.kind === 'timeout' ||
      error?.name === 'AbortError' ||
      error?.name === 'TimeoutError';

    if (interrupted) {
      stepController.abort();
      // Return the timeout/abort to the UI immediately, but keep a drain lock so
      // a later bootstrap attempt cannot overlap a storage operation still in flight.
      registerBootstrapOperationDrain(operationPromise);
      if (name !== 'environment') {
        recycleKnowledgeWorker(new Error(`Bootstrap step "${name}" was interrupted; recycling the shared worker to release pending RPCs.`));
      }
    }

    reportProgress({
      name,
      label,
      status: error?.name === 'AbortError' ? 'cancelled' : 'error',
    });
    throw error;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', abortFromParent);
  }
}

export async function initializeDemi(options: BootstrapOptions) {
  const {
    knowledgeData,
    baseDataSignature,
    searchClient,
    onProgress = () => {},
    timeoutMs = DEFAULT_STEP_TIMEOUT_MS,
    signal,
  } = options;
  if (!Number.isInteger(timeoutMs) || timeoutMs < 1) {
    throw new RangeError('Thời hạn khởi tạo phải là số nguyên dương.');
  }
  if (!knowledgeData || !Array.isArray(knowledgeData.qaData)) {
    throw new TypeError('Dữ liệu kiến thức đóng gói không hợp lệ.');
  }
  if (!searchClient || typeof searchClient.searchDetailed !== 'function') {
    throw new TypeError('Knowledge Search client chưa được khởi tạo.');
  }

  await runStep(
    'environment',
    'Kiểm tra môi trường trình duyệt',
    () => {
      if (typeof window === 'undefined') {
        throw new Error('Demi cần chạy trong trình duyệt.');
      }
    },
    onProgress,
    timeoutMs,
    signal
  );

  await runStep(
    'database',
    'Mở cơ sở dữ liệu kiến thức',
    () => openKnowledgeDatabase(),
    onProgress,
    timeoutMs,
    signal
  );

  let generationRolledBack = false;
  await runStep(
    'generation-verify',
    'Kiểm tra toàn vẹn generation đang hoạt động',
    async (stepSignal) => {
      const status = await getGenerationCutoverStatus({ verifyChecksum: false });
      throwIfAborted(stepSignal);

      // Chỉ xét rollback khi thực sự có generation đang active.
      // Nếu chưa có pointer (lần chạy đầu / DB mới), activeHealth là null
      // nhưng đó KHÔNG phải lỗi — bỏ qua để không gọi rollback vô ích.
      if (!status.pointer?.generationId) {
        return;
      }

      if (status.activeHealth?.ok) {
        return;
      }

      console.warn(
        'Demi: generation đang hoạt động gặp lỗi toàn vẹn; đang tự động khôi phục.',
        status.activeHealth?.reason,
      );

      try {
        await rollbackActiveGeneration();
        generationRolledBack = true;
      } catch (rollbackError) {
        // Không có generation dự phòng hoặc rollback thất bại:
        // log cảnh báo nhưng KHÔNG throw, để bootstrap tiếp tục.
        console.warn(
          'Demi: không thể rollback generation; tiếp tục với generation hiện tại.',
          rollbackError,
        );
        onProgress({
          name: 'generation-verify',
          label: 'Không thể rollback generation; tiếp tục với dữ liệu hiện tại',
          status: 'warning',
        });
      }
    },
    onProgress,
    timeoutMs,
    signal
  );

  await runStep(
    'repositories',
    'Đồng bộ kho gốc và dọn bộ nhớ cục bộ cũ',
    async (stepSignal) => {
      purgeDeprecatedKnowledgeLocalStorage();
      const existingSignature = generationRolledBack
        ? null
        : await getKnowledgeMetadata('bundled-signature');
      throwIfAborted(stepSignal);
      if (!existingSignature || existingSignature !== baseDataSignature) {
        await replaceKnowledgeSource('bundled', knowledgeData.qaData);
        throwIfAborted(stepSignal);
        if (baseDataSignature) {
          await setKnowledgeMetadata('bundled-signature', baseDataSignature);
          throwIfAborted(stepSignal);
        }
      }

      await Promise.all([
        getCustomKnowledgeCount(),
        getLearnedKnowledgeCount(),
      ]);
    },
    onProgress,
    timeoutMs,
    signal
  );

  try {
    await runStep(
      'recovery',
      'Dọn các phiên khôi phục bị gián đoạn',
      () => cleanupIncompleteKnowledgeRestores(),
      onProgress,
      timeoutMs,
      signal
    );
  } catch (error) {
    if (signal?.aborted || (error as { name?: string } | null)?.name === 'TimeoutError') throw error;
    console.warn('Demi: không dọn được phiên restore cũ; dữ liệu đang hoạt động vẫn được giữ nguyên.', error);
    onProgress({
      name: 'recovery',
      label: 'Dọn các phiên khôi phục bị gián đoạn',
      status: 'warning',
    });
  }

  onProgress({
    name: 'search-worker',
    label: 'Khởi tạo client tìm kiếm; worker sẽ chạy khi cần',
    status: 'complete',
  });

  const [learnedPage, learnedTotal, reviewProposals] = await runStep(
    'local-state',
    'Đọc kiến thức và đề xuất rà soát',
    () => Promise.all([
      getLearnedKnowledgePage({ limit: 50 }),
      getLearnedKnowledgeCount(),
      getPendingLearnedKnowledgeReviews(),
    ]),
    onProgress,
    timeoutMs,
    signal
  );

  let embeddingMetadata: unknown;
  try {
    embeddingMetadata = await runStep(
      'embedding-metadata',
      'Đọc metadata embedding tùy chọn',
      () => getKnowledgeMetadata('pretrained-embedding-v1'),
      onProgress,
      timeoutMs,
      signal
    );
  } catch (error) {
    if (signal?.aborted || (error as { name?: string } | null)?.name === 'TimeoutError') throw error;
    console.warn('Demi: không đọc được metadata embedding; tìm kiếm từ khóa vẫn khả dụng.', error);
    onProgress({
      name: 'embedding-metadata',
      label: 'Metadata embedding không khả dụng; tiếp tục với tìm kiếm ngoại tuyến',
      status: 'warning',
    });
  }

  return {
    databaseVersion: SQLITE_SCHEMA_VERSION,
    learnedRecords: learnedPage.records,
    learnedTotal,
    reviewProposals,
    embeddingMetadata,
  };
}

export function useDemiBootstrap({
  knowledgeData,
  baseDataSignature,
  searchClientRef,
  indexReadyRef,
  onInitialized,
  onFailure,
}: UseDemiBootstrapOptions) {
  const [bootstrapProgressState, setBootstrapProgressState] = useState<BootstrapProgressState | null>(null);
  const [externalDataLoading, setExternalDataLoading] = useState(false);
  const [bootstrapAttempt, setBootstrapAttempt] = useState(0);
  const activeBootstrapPromiseRef = useRef<Promise<unknown>>(Promise.resolve());

  const knowledgeDataRef = useRef(knowledgeData);
  knowledgeDataRef.current = knowledgeData;

  // Mỗi bộ đầu vào có một identity riêng để render đầu tiên đã phản ánh trạng thái
  // loading/error chính xác, không cần setState đồng bộ bên trong useEffect.
  const bootstrapKey = useMemo(() => `${baseDataSignature}::${bootstrapAttempt}`, [baseDataSignature, bootstrapAttempt]);
  const currentBootstrapState = bootstrapProgressState?.key === bootstrapKey
    ? bootstrapProgressState
    : { status: 'loading', progress: null, error: '' };

  const isDataLoading = currentBootstrapState.status === 'loading' || externalDataLoading;
  const bootstrapProgress = currentBootstrapState.progress;
  const dataLoadError = currentBootstrapState.error;

  // App cũng dùng setter này cho các thao tác nhập kho kiến thức ngoài bootstrap.
  const setIsDataLoading = useCallback((nextValue: boolean | ((current: boolean) => unknown)) => {
    setExternalDataLoading((currentValue) => (
      typeof nextValue === 'function'
        ? Boolean(nextValue(currentValue))
        : Boolean(nextValue)
    ));
  }, []);

  // Dùng useRef để lưu callback mới nhất, tránh việc useEffect chạy lại do callback thay đổi
  const onInitializedRef = useRef(onInitialized);
  const onFailureRef = useRef(onFailure);

  useEffect(() => {
    onInitializedRef.current = onInitialized;
    onFailureRef.current = onFailure;
  }, [onInitialized, onFailure]);

  useEffect(() => {
    const abortController = new AbortController();
    const { signal } = abortController;
    let cancelled = false;
    let disposed = false;

    const searchClient = createKnowledgeSearchClient();
    const disposeClient = () => {
      if (disposed) return;
      disposed = true;

      if (searchClient && typeof searchClient.dispose === 'function') {
        try {
          searchClient.dispose();
        } catch (disposeError) {
          console.warn('Demi: không thể giải phóng search worker.', disposeError);
        }
      }
    };

    searchClientRef.current = searchClient;

    const runBootstrap = activeBootstrapPromiseRef.current
      .catch(() => undefined)
      .then(async () => {
        if (cancelled || signal.aborted) return null;
        await waitForBootstrapOperationDrain(signal);
        if (cancelled || signal.aborted) return null;
        return initializeDemi({
          knowledgeData: knowledgeDataRef.current,
          baseDataSignature,
          searchClient,
          signal, // Truyền signal vào
          onProgress: (progress) => {
            if (!cancelled && !signal.aborted) {
              setBootstrapProgressState((previous) => ({
                key: bootstrapKey,
                status: previous?.key === bootstrapKey ? previous.status : 'loading',
                progress,
                error: previous?.key === bootstrapKey ? previous.error : '',
              }));
            }
          },
        });
      });

    activeBootstrapPromiseRef.current = runBootstrap;

    runBootstrap
      .then((result) => {
        if (cancelled || signal.aborted || !result) return;
        onInitializedRef.current(result);
        setBootstrapProgressState((previous) => ({
          key: bootstrapKey,
          status: 'ready',
          progress: previous?.key === bootstrapKey ? previous.progress : null,
          error: '',
        }));
        indexReadyRef.current = true;
      })
      .catch((error) => {
        if (cancelled || signal.aborted) return;

        indexReadyRef.current = false;
        if (searchClientRef.current === searchClient) {
          searchClientRef.current = null;
        }
        disposeClient();

        console.warn('Demi: kho kiến thức chưa sẵn sàng. Chỉ sử dụng dữ liệu gốc đã đóng gói; không nạp kho cá nhân vào RAM.', error);

        onFailureRef.current(error);

        // Cải thiện thông báo lỗi
        let errorMessage = 'Không thể khởi tạo kho dữ liệu cục bộ.';
        if (error instanceof Error) {
          if (error.name === 'SecurityError') {
            errorMessage = 'Trình duyệt đang chặn bộ nhớ cục bộ (có thể do chế độ ẩn danh). Vui lòng tắt ẩn danh để lưu dữ liệu.';
          } else {
            errorMessage = error.message;
          }
        }
        setBootstrapProgressState((previous) => ({
          key: bootstrapKey,
          status: 'error',
          progress: previous?.key === bootstrapKey ? previous.progress : null,
          error: errorMessage,
        }));
      });

    return () => {
      cancelled = true;
      abortController.abort(); // Hủy tác vụ khi unmount hoặc re-run
      indexReadyRef.current = false;

      // Đảm bảo dispose an toàn
      disposeClient();
      if (searchClientRef.current === searchClient) {
        searchClientRef.current = null;
      }
    };
    // Loại bỏ onInitialized, onFailure khỏi dependency array vì đã dùng ref
  }, [baseDataSignature, bootstrapKey, indexReadyRef, searchClientRef]);

  const retryBootstrap = useCallback(() => {
    setExternalDataLoading(false);
    setBootstrapAttempt((attempt) => attempt + 1);
  }, []);

  return {
    isDataLoading,
    setIsDataLoading,
    bootstrapProgress,
    dataLoadError,
    retryBootstrap,
  };
}


const EMBEDDING_BUSY_STATES = [
  'downloading',
  'indexing',
  'removing',
];

const LLM_BUSY_STATES = [
  'loading',
  'generating',
  'removing',
];

export function useModelRuntime({ searchClientRef }: { searchClientRef: { current: SearchClientLike | null } }) {
  const [embeddingState, setEmbeddingState] = useState<EmbeddingRuntimeState>({
    status: 'not-installed',
    progress: null,
    error: '',
  });

  const [llmState, setLLMState] = useState<LLMRuntimeState>({
    status: 'not-loaded',
    progress: null,
    error: '',
    modelId: DEFAULT_LLM_MODEL_ID,
    device: null,
    dtype: null,
    cached: null,
  });

  const llmClientRef = useRef<LLMClientLike | null>(null);
  const ownedSearchClientRef = useRef<SearchClientLike | null>(null);

  const llmIdleTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const llmOpSeqRef = useRef(0);
  const embeddingOpSeqRef = useRef(0);

  const generationRef = useRef(0);

  const llmStatusRef = useRef(llmState.status);
  const embeddingStatusRef = useRef(embeddingState.status);

  const mountedRef = useRef(false);

  llmStatusRef.current = llmState.status;
  embeddingStatusRef.current = embeddingState.status;

  // ============================================
  // CLIENT INITIALIZATION AND CLEANUP
  // ============================================

  useEffect(() => {
    mountedRef.current = true;

    const client = createLLMClient({
      onRuntimeChanged: ({ device, dtype }) => {
        if (!mountedRef.current) return;

        setLLMState((current: LLMRuntimeState) => {
          if (
            ['not-loaded', 'removing'].includes(
              current.status
            )
          ) {
            return current;
          }

          return {
            ...current,
            device: device as string | null,
            dtype: dtype as string | null,
          };
        });
      },
    });

    llmClientRef.current = client;

    return () => {
      mountedRef.current = false;

      llmOpSeqRef.current += 1;
      embeddingOpSeqRef.current += 1;
      generationRef.current += 1;

      if (llmIdleTimerRef.current) {
        clearTimeout(llmIdleTimerRef.current);
        llmIdleTimerRef.current = null;
      }

      llmClientRef.current = null;

      try {
        client.dispose();
      } catch (error) {
        console.warn(
          'Demi: không thể dispose LLM client.',
          error
        );
      }

      const ownedClient = ownedSearchClientRef.current;

      if (ownedClient) {
        ownedSearchClientRef.current = null;

        if (searchClientRef.current === ownedClient) {
          searchClientRef.current = null;
        }

        try {
          ownedClient.dispose();
        } catch (error) {
          console.warn(
            'Demi: không thể dispose Search Client.',
            error
          );
        }
      }
    };
  }, [searchClientRef]);

  // ============================================
  // LLM TIMER
  // ============================================

  const clearLLMIdleUnload = useCallback(() => {
    if (llmIdleTimerRef.current !== null) {
      clearTimeout(llmIdleTimerRef.current);
      llmIdleTimerRef.current = null;
    }
  }, []);

  const scheduleLLMIdleUnload = useCallback(() => {
    clearLLMIdleUnload();

    const scheduledSeq = llmOpSeqRef.current;

    llmIdleTimerRef.current = setTimeout(async () => {
      llmIdleTimerRef.current = null;

      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== scheduledSeq ||
        llmStatusRef.current !== 'loaded'
      ) {
        return;
      }

      const client = llmClientRef.current;

      if (!client) return;

      const unloadSeq = ++llmOpSeqRef.current;

      try {
        await client.unload();

        if (
          !mountedRef.current ||
          llmOpSeqRef.current !== unloadSeq
        ) {
          return;
        }

        setLLMState((current: LLMRuntimeState) => {
          if (current.status !== 'loaded') {
            return current;
          }

          return {
            ...current,
            status: 'not-loaded',
            progress: null,
          };
        });
      } catch (error) {
        if (
          mountedRef.current &&
          llmOpSeqRef.current === unloadSeq
        ) {
          console.warn(
            'Demi: không thể tự giải phóng bộ nhớ mô hình.',
            error
          );
        }
      }
    }, LLM_IDLE_UNLOAD_MS);
  }, [clearLLMIdleUnload]);

  // ============================================
  // GENERATION CONTROL
  // ============================================

  const beginLLMGeneration = useCallback(() => {
    generationRef.current += 1;

    return generationRef.current;
  }, []);

  const invalidateLLMGeneration = useCallback(() => {
    generationRef.current += 1;
  }, []);

  const isCurrentLLMGeneration = useCallback(
    (generation: number) => {
      return generation === generationRef.current;
    },
    []
  );

  const stopLLMGeneration = useCallback(async () => {
    const client = llmClientRef.current;

    if (
      !client ||
      llmStatusRef.current !== 'generating'
    ) {
      return;
    }

    try {
      await client.stop();
    } catch (error) {
      console.warn(
        'Demi: không thể dừng generation.',
        error
      );
    } finally {
      if (mountedRef.current) {
        setLLMState((current: LLMRuntimeState) => {
          if (current.status !== 'generating') {
            return current;
          }

          return {
            ...current,
            status: 'loaded',
            progress: null,
          };
        });
      }
    }
  }, []);

  // ============================================
  // ERROR HANDLERS
  // ============================================

  const setLLMError = useCallback((error: unknown, fallback: string) => {
    if (!mountedRef.current) return;

    setLLMState((current: LLMRuntimeState) => ({
      ...current,
      status: 'error',
      progress: null,
      error: formatErrorMessage(error, fallback),
    }));
  }, []);

  const setEmbeddingError = useCallback(
    (error: unknown, fallback: string) => {
      if (!mountedRef.current) return;

      setEmbeddingState((current) => ({
        ...current,
        status: 'error',
        progress: null,
        error: formatErrorMessage(error, fallback),
      }));
    },
    []
  );

  // ============================================
  // LLM LOAD
  // ============================================

  const loadLLM = useCallback(async () => {
    const client = llmClientRef.current;

    if (
      !client ||
      !mountedRef.current ||
      LLM_BUSY_STATES.includes(llmStatusRef.current)
    ) {
      return;
    }

    clearLLMIdleUnload();

    const opSeq = ++llmOpSeqRef.current;

    setLLMState((current: LLMRuntimeState) => ({
      ...current,
      status: 'loading',
      progress: null,
      error: '',
    }));

    try {
      const result = await client.load(
        DEFAULT_LLM_MODEL,
        {
          onProgress: (progress: unknown) => {
            if (
              !mountedRef.current ||
              llmOpSeqRef.current !== opSeq
            ) {
              return;
            }

            setLLMState((current: LLMRuntimeState) => ({
              ...current,
              status: 'loading',
              progress: progress as LLMRuntimeState['progress'],
              error: '',
            }));
          },
        }
      ) as { modelId: string; device: string | null; dtype: string | null; cached: boolean | null };

      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setLLMState({
        status: 'loaded',
        progress: null,
        error: '',
        modelId: result.modelId,
        device: result.device,
        dtype: result.dtype,
        cached: result.cached,
      });

      scheduleLLMIdleUnload();
    } catch (error) {
      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setLLMError(
        error,
        'Không thể nạp mô hình AI.'
      );
    }
  }, [
    clearLLMIdleUnload,
    scheduleLLMIdleUnload,
    setLLMError,
  ]);

  // ============================================
  // LLM UNLOAD
  // ============================================

  const unloadLLM = useCallback(async () => {
    const client = llmClientRef.current;

    if (
      !client ||
      !mountedRef.current ||
      ['loading', 'removing'].includes(
        llmStatusRef.current
      )
    ) {
      return;
    }

    clearLLMIdleUnload();
    invalidateLLMGeneration();

    const opSeq = ++llmOpSeqRef.current;

    try {
      await client.unload();

      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setLLMState((current: LLMRuntimeState) => ({
        ...current,
        status: 'not-loaded',
        progress: null,
        error: '',
      }));
    } catch (error) {
      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setLLMError(
        error,
        'Không thể giải phóng mô hình.'
      );
    }
  }, [
    clearLLMIdleUnload,
    invalidateLLMGeneration,
    setLLMError,
  ]);

  // ============================================
  // LLM REMOVE
  // ============================================

  const removeLLM = useCallback(async () => {
    const client = llmClientRef.current;

    if (
      !client ||
      !mountedRef.current ||
      llmStatusRef.current === 'removing'
    ) {
      return;
    }

    clearLLMIdleUnload();
    invalidateLLMGeneration();

    const opSeq = ++llmOpSeqRef.current;

    setLLMState((current: LLMRuntimeState) => ({
      ...current,
      status: 'removing',
      error: '',
      progress: null,
    }));

    try {
      await client.unload();

      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      await client.removeCache(DEFAULT_LLM_MODEL);

      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setLLMState({
        status: 'not-loaded',
        progress: null,
        error: '',
        modelId: DEFAULT_LLM_MODEL_ID,
        device: null,
        dtype: null,
        cached: null,
      });
    } catch (error) {
      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setLLMError(
        error,
        'Không thể gỡ dữ liệu mô hình.'
      );
    }
  }, [
    clearLLMIdleUnload,
    invalidateLLMGeneration,
    setLLMError,
  ]);

  // ============================================
  // EMBEDDING INSTALL
  // ============================================

  const installEmbeddingModel = useCallback(async () => {
    const client = searchClientRef.current;

    if (
      !client ||
      !mountedRef.current ||
      EMBEDDING_BUSY_STATES.includes(
        embeddingStatusRef.current
      )
    ) {
      return;
    }

    const opSeq = ++embeddingOpSeqRef.current;

    setEmbeddingState({
      status: 'downloading',
      progress: null,
      error: '',
    });

    try {
      const result = await client.installEmbeddingModel(
        (progress: unknown) => {
          if (
            !mountedRef.current ||
            embeddingOpSeqRef.current !== opSeq
          ) {
            return;
          }

          setEmbeddingState({
            status:
              (progress as { stage?: unknown } | null)?.stage === 'index'
                ? 'indexing'
                : 'downloading',
            progress: progress as EmbeddingRuntimeState['progress'],
            error: '',
          });
        }
      ) as { index?: { processed?: unknown; total?: unknown } | null } | null;

      if (
        !mountedRef.current ||
        embeddingOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setEmbeddingState({
        status: 'ready',
        progress: {
          stage: 'complete',
          processed:
            Number(result?.index?.processed) || 0,
          total:
            Number(result?.index?.total) || 0,
        },
        error: '',
      });
    } catch (error) {
      if (
        !mountedRef.current ||
        embeddingOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setEmbeddingError(
        error,
        'Không thể cài đặt mô hình embedding.'
      );
    }
  }, [
    searchClientRef,
    setEmbeddingError,
  ]);

  // ============================================
  // EMBEDDING REMOVE
  // ============================================

  const removeEmbeddingModel = useCallback(async () => {
    const client = searchClientRef.current;

    if (
      !client ||
      !mountedRef.current ||
      EMBEDDING_BUSY_STATES.includes(
        embeddingStatusRef.current
      )
    ) {
      return;
    }

    const opSeq = ++embeddingOpSeqRef.current;

    setEmbeddingState({
      status: 'removing',
      progress: null,
      error: '',
    });

    let removed = false;

    try {
      await client.removeEmbeddingModel(
        (progress: unknown) => {
          if (
            !mountedRef.current ||
            embeddingOpSeqRef.current !== opSeq
          ) {
            return;
          }

          setEmbeddingState({
            status: 'removing',
            progress: progress as EmbeddingRuntimeState['progress'],
            error: '',
          });
        }
      );

      if (
        !mountedRef.current ||
        embeddingOpSeqRef.current !== opSeq
      ) {
        return;
      }

      removed = true;

      setEmbeddingState({
        status: 'not-installed',
        progress: null,
        error: '',
      });
    } catch (error) {
      if (
        !mountedRef.current ||
        embeddingOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setEmbeddingError(
        error,
        'Không thể gỡ mô hình embedding.'
      );
    } finally {
      if (
        removed &&
        mountedRef.current &&
        embeddingOpSeqRef.current === opSeq
      ) {
        // Only dispose clients owned by this hook.
        if (ownedSearchClientRef.current === client) {
          ownedSearchClientRef.current = null;

          if (searchClientRef.current === client) {
            searchClientRef.current = null;
          }

          try {
            client.dispose();
          } catch (error) {
            console.warn(
              'Demi: không thể dispose Search Client.',
              error
            );
          }

          // Create a replacement only while mounted.
          const replacement = createKnowledgeSearchClient();

          ownedSearchClientRef.current = replacement;
          searchClientRef.current = replacement;
        }
      }
    }
  }, [
    searchClientRef,
    setEmbeddingError,
  ]);

  // ============================================
  // RETURN API
  // ============================================

  return {
    embeddingState,
    setEmbeddingState,

    llmState,
    llmStatusRef,
    setLLMState,

    llmClientRef,

    scheduleLLMIdleUnload,
    clearLLMIdleUnload,

    beginLLMGeneration,
    invalidateLLMGeneration,
    isCurrentLLMGeneration,
    stopLLMGeneration,

    loadLLM,
    unloadLLM,
    removeLLM,

    installEmbeddingModel,
    removeEmbeddingModel,
  };
}
