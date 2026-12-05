import { useCallback, useEffect, useRef, useState } from 'react';
import {
  findBestAnswer,
} from '../../engines/retrieval/chatbotEngine.js';
import {
  searchKnowledgeCandidates,
  searchKnowledgeHybridCandidates,
} from '../../infrastructure/database/knowledgeDatabase.js';
import {
  clearChatHistory,
  loadChatHistory,
  loadUnknownQuestions,
  recordUnknownQuestion,
  saveChatHistory,
} from '../../utils/chatStorage.js';
import { formatErrorMessage } from '../../utils/textNormalization.js';

let messageIdSequence = 0;

export function createMessageId(prefix = 'msg') {
  messageIdSequence += 1;
  return `${prefix}-${Date.now().toString(36)}-${messageIdSequence}`;
}

export function formatMessageTime(date = new Date()) {
  const value = date instanceof Date ? date : new Date(date);
  if (Number.isNaN(value.getTime())) return '00:00';
  return `${String(value.getHours()).padStart(2, '0')}:${String(value.getMinutes()).padStart(2, '0')}`;
}

export function getNextStreamIndex(total, current, step = 3) {
  if (typeof total !== 'number' || total <= 0) return 0;
  return Math.min(total, Math.max(0, current || 0) + Math.max(1, step || 1));
}

export function parseSlashCommand(rawText) {
  if (typeof rawText !== 'string') return null;
  const trimmed = rawText.trim();
  const match = trimmed.match(/^\/([a-z]+)(?:\s+([\s\S]*))?$/i);
  if (!match) return null;
  return {
    name: match[1].toLowerCase(),
    args: (match[2] ?? '').trim(),
  };
}

const HELP_COMMAND_MESSAGE =
  'Lệnh hỗ trợ:\n' +
  '/learn [câu hỏi] | [câu trả lời] — dạy kiến thức mới\n' +
  '/import — chọn demi-knowledge.json; đồng bộ kho kiến thức\n' +
  '/export — tải dữ liệu kiến thức đã hợp nhất\n' +
  '/clear — xóa cuộc trò chuyện hiện tại\n' +
  '/help — xem hướng dẫn\n\n' +
  'Dùng mục Học tập để sao lưu hoặc khôi phục dữ liệu.\n' +
  'Dữ liệu /learn được lưu trong trình duyệt hiện tại. Muốn cập nhật dữ liệu đóng gói, hãy /export, kiểm tra nội dung rồi cập nhật dự án.';

function buildLLMContext(result, retrievedContext) {
  return [
    ...(result.entry ? [result.entry] : []),
    ...retrievedContext.filter((item) => !result.entry || item.id !== result.entry.id),
  ].slice(0, 3).map((item, index) => ({
    title: item.question || item.id || `Tài liệu ${index + 1}`,
    content: item.answer || (Array.isArray(item.keywords) ? item.keywords.join(', ') : ''),
  }));
}

/**
 * @param {{
 *   getSearchClient: () => null | { searchDetailed: (question: string) => Promise<{ result: ReturnType<typeof findBestAnswer>, candidates?: Array<Record<string, unknown>> }> },
 *   isIndexReady: () => boolean,
 *   getBundledKnowledge: () => Array<Record<string, unknown>>,
 *   onSearchError?: (error: unknown) => void,
 *   hybridSearch?: (question: string) => Promise<Array<Record<string, unknown>>>,
 *   lexicalSearch?: (question: string) => Promise<Array<Record<string, unknown>>>,
 * }} dependencies
 */
export function createChatOrchestrator({
  getSearchClient,
  isIndexReady,
  getBundledKnowledge,
  onSearchError = () => {},
  hybridSearch = searchKnowledgeHybridCandidates,
  lexicalSearch = searchKnowledgeCandidates,
}) {
  return {
    async retrieve(question) {
      try {
        const searchClient = getSearchClient();
        if (isIndexReady() && searchClient) {
          const searchResult = await searchClient.searchDetailed(question);
          return {
            result: searchResult.result,
            retrievedContext: searchResult.candidates || [],
          };
        }

        const candidates = await hybridSearch(question);
        return {
          result: findBestAnswer(question, candidates),
          retrievedContext: candidates.slice(0, 3),
        };
      } catch (error) {
        onSearchError(error);
        try {
          const candidates = await lexicalSearch(question);
          return {
            result: findBestAnswer(question, candidates),
            retrievedContext: candidates.slice(0, 3),
          };
        } catch (fallbackError) {
          onSearchError(fallbackError);
          return {
            result: findBestAnswer(question, getBundledKnowledge()),
            retrievedContext: [],
          };
        }
      }
    },

    shouldUseLLM(result, llmStatus) {
      const isNonExactGeneralAnswer =
        result.status === 'matched' &&
        result.entry?.category === 'general' &&
        result.score !== 1;
      return llmStatus === 'loaded' &&
        result.status !== 'ambiguous' &&
        (result.status === 'unknown' || isNonExactGeneralAnswer);
    },
  };
}

/**
 * @param {{
 *   isTyping: boolean,
 *   isStreaming: boolean,
 *   isDataLoading: boolean,
 *   setMessages: (updater: Array<any> | ((prev: Array<any>) => Array<any>)) => void,
 *   messages?: Array<any>,
 *   getMessages?: () => Array<any>,
 *   knowledgeData: { qaData: Array<any> },
 *   searchClientRef: { current: any },
 *   indexReadyRef: { current: boolean },
 *   clearAllTimers: () => void,
 *   setIsTyping: (value: boolean) => void,
 *   setIsStreaming: (value: boolean) => void,
 *   appendBotReply: (text: string) => void,
 *   handleLearnCommand: (args: string) => void,
 *   handleImportButtonClick: () => void,
 *   handleExportButtonClick: () => void,
 *   clearLLMIdleUnload: () => void,
 *   thinkingTimerRef: { current: any },
 *   llmState: { status: string, [key: string]: any },
 *   llmClientRef: { current: any },
 *   setUnknownQuestions: (items: any) => void,
 *   startTypewriterReply: (text: string, metadata?: Record<string, any>) => void,
 *   scheduleLLMIdleUnload: () => void,
 *   beginLLMGeneration: () => number,
 *   activeBotIdRef: { current: string | null },
 *   setLLMState: (updater: any) => void,
 *   isCurrentLLMGeneration: (generationId: number) => boolean,
 *   stopStreamingCleanly: () => void,
 *   clearConversation: () => void,
 *   beginConversationTurn?: () => number,
 *   isCurrentConversationTurn?: (turnId: number) => boolean,
 * }} config
 */
export function createChatController({
  isTyping,
  isStreaming,
  isDataLoading,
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
  llmState,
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
}) {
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

  const executeCommand = (command) => {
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

  const handleSendMessage = (rawText) => {
    const cleanText = typeof rawText === 'string' ? rawText.trim() : '';
    if (!cleanText || isTyping || isStreaming || isDataLoading) return;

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

    const turnId = beginConversationTurn();
    clearLLMIdleUnload();
    setIsTyping(true);
    clearAllTimers();
    thinkingTimerRef.current = setTimeout(async () => {
      if (!isCurrentConversationTurn(turnId)) return;

      const { result, retrievedContext } = await orchestrator.retrieve(cleanText);
      if (!isCurrentConversationTurn(turnId)) return;

      if (result.status === 'unknown') {
        recordUnknownQuestion(cleanText);
        setUnknownQuestions(loadUnknownQuestions());
      }

      const shouldUseLLM = orchestrator.shouldUseLLM(result, llmState.status);

      if (!shouldUseLLM || !llmClientRef.current) {
        startTypewriterReply(
          result.answer,
          result.status === 'unknown' ? { unknownQuestion: cleanText } : {}
        );
        if (llmClientRef.current && ['loaded', 'error'].includes(llmState.status)) {
          scheduleLLMIdleUnload();
        }
        return;
      }

      const generationId = beginLLMGeneration();
      const botId = createMessageId('bot-llm');
      activeBotIdRef.current = botId;
      setIsTyping(false);
      setIsStreaming(true);
      setLLMState((current) => ({ ...current, status: 'generating', error: '' }));
      setMessages((prev) => [
        ...prev,
        {
          id: botId,
          sender: 'bot',
          text: '',
          time: formatMessageTime(new Date()),
          isStreaming: true,
          aiMode: 'llm',
        },
      ]);

      try {
        const recentMessages = typeof getMessages === 'function' ? getMessages() : messages;
        const generationResult = await llmClientRef.current.generate({
          prompt: cleanText,
          history: recentMessages.slice(-6).map((message) => ({
            role: message.sender === 'user' ? 'user' : 'assistant',
            content: message.text,
          })),
          context: buildLLMContext(result, retrievedContext),
          maxNewTokens: 256,
        }, {
          onToken: (token) => {
            if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId)) return;
            setMessages((prev) => prev.map((message) =>
              message.id === botId
                ? { ...message, text: message.text + token, isStreaming: true }
                : message
            ));
          },
          onReset: () => {
            if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId)) return;
            setMessages((prev) => prev.map((message) =>
              message.id === botId ? { ...message, text: '' } : message
            ));
          },
        });

        if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId)) return;
        setMessages((prev) => prev.map((message) =>
          message.id === botId ? { ...message, isStreaming: false } : message
        ));
        activeBotIdRef.current = null;
        setIsStreaming(false);
        setLLMState((current) => generationResult?.workerReset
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
        if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId)) return;
        const message = formatErrorMessage(error, 'Lỗi suy luận không xác định.');
        setMessages((prev) => prev.map((item) =>
          item.id === botId
            ? {
                ...item,
                text: item.text || 'Mô hình chưa thể tạo câu trả lời. ' + message,
                isStreaming: false,
              }
            : item
        ));
        activeBotIdRef.current = null;
        setIsStreaming(false);
        setLLMState((current) => ({ ...current, status: 'error', error: message }));
        scheduleLLMIdleUnload();
      }
    }, 250);
  };

  return { handleSendMessage, handleClearHistory };
}

/**
 * @param {{
 *   llmState: { status: string },
 *   llmClientRef: { current: { stop: () => Promise<unknown> } | null },
 *   invalidateLLMGeneration: () => void,
 *   clearLLMIdleUnload: () => void,
 *   stopLLMGeneration: () => Promise<void>,
 *   scheduleLLMIdleUnload: () => void,
 * }} runtime
 */
export function useChatConversation({
  llmState,
  llmClientRef,
  invalidateLLMGeneration,
  clearLLMIdleUnload,
  stopLLMGeneration,
  scheduleLLMIdleUnload,
}) {
  const [messages, setMessages] = useState(() => loadChatHistory());
  const [isTyping, setIsTyping] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const thinkingTimerRef = useRef(null);
  const streamingTimerRef = useRef(null);
  const activeBotIdRef = useRef(null);
  const conversationTurnRef = useRef(0);

  const beginConversationTurn = useCallback(() => {
    conversationTurnRef.current += 1;
    return conversationTurnRef.current;
  }, []);

  const isCurrentConversationTurn = useCallback(
    (turnId) => turnId === conversationTurnRef.current,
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

  const stopStreamingCleanly = useCallback(() => {
    beginConversationTurn();
    clearAllTimers();
    invalidateLLMGeneration();
    clearLLMIdleUnload();
    if (llmClientRef.current && ['loaded', 'generating', 'error'].includes(llmState.status)) {
      if (llmState.status === 'generating') stopLLMGeneration();
      scheduleLLMIdleUnload();
    }
    const activeId = activeBotIdRef.current;
    if (activeId) {
      setMessages((previous) => previous.map((message) =>
        message.id === activeId ? { ...message, isStreaming: false } : message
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
    llmState.status,
    scheduleLLMIdleUnload,
    stopLLMGeneration,
  ]);

  const startTypewriterReply = useCallback((fullText, metadata = {}) => {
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

    const streamStep = Math.max(3, Math.ceil(fullText.length / 55));
    let cursor = getNextStreamIndex(fullText.length, 0, streamStep);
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

    streamingTimerRef.current = setInterval(() => {
      cursor = getNextStreamIndex(fullText.length, cursor, streamStep);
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
    }, 20);
  }, [clearAllTimers]);

  const appendBotReply = useCallback((text) => {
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
    clearAllTimers,
    stopStreamingCleanly,
    startTypewriterReply,
    appendBotReply,
    clearConversation,
    beginConversationTurn,
    isCurrentConversationTurn,
  };
}
