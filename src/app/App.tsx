import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import ChatWindow, { ChatSidebar, LearningManager, useLearningManagement } from './../features/chat/ChatComponents.tsx';
import demiKnowledgeData from '../data/demi-knowledge.json';
import { createBackupManagement, type BackupNotice, type BackupProgressState, type PendingBackup } from '../infrastructure/knowledgeStore.ts';
import { createKnowledgeController } from '../features/chat/chatRuntime.ts';
import { createChatController, installWasmChatEngine, useChatConversation, useDemiBootstrap, useModelRuntime } from './../features/chat/chatRuntime.ts';
import { createKnowledgeSearchClient } from './../infrastructure/workers/workerClients.ts';
import { createKnowledgeSignature } from '../utils/coreUtils.ts';
import { installWasmEngines, loadDemiWasm } from './../bindings/demiWasm.ts';

const EMPTY_SUGGESTED_QUESTIONS = Object.freeze([]);

function createKnowledgeReadyGate() {
  let resolve!: (ready: boolean) => void;
  const promise = new Promise<boolean>((res) => {
    resolve = res;
  });
  return { promise, resolve, settled: false };
}

export default function App() {
  const [theme, setTheme] = useState(() => {
    try {
      return window.localStorage.getItem('demi_theme') === 'light' ? 'light' : 'dark';
    } catch {
      return 'dark';
    }
  });
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  useEffect(() => {
    let active = true;
    void loadDemiWasm().then((wasm) => {
      if (!active) return;
      installWasmEngines(wasm);
      installWasmChatEngine(
        wasm
          ? {
              isSocialGreetingOrFiller: wasm.is_social_greeting_or_filler
                ? (text: string) => wasm.is_social_greeting_or_filler!(text)
                : undefined,
              expandConversationalQuery: wasm.expand_conversational_query
                ? (currentQuery: string, messagesJson: string, excludeIdsJson: string) =>
                    wasm.expand_conversational_query!(currentQuery, messagesJson, excludeIdsJson)
                : undefined,
              evaluateAnswerTier: wasm.evaluate_answer_tier
                ? (inputJson: string) => wasm.evaluate_answer_tier!(inputJson)
                : undefined,
            }
          : null,
      );
    });
    return () => {
      active = false;
    };
  }, []);
  const handleToggleTheme = useCallback(() => {
    setTheme((currentTheme) => {
      const nextTheme = currentTheme === 'dark' ? 'light' : 'dark';
      try {
        window.localStorage.setItem('demi_theme', nextTheme);
      } catch {
        // Theme vẫn hoạt động trong phiên hiện tại nếu storage bị chặn.
      }
      return nextTheme;
    });
  }, []);
  const [knowledgeSnapshot, setKnowledgeSnapshot] = useState(() => {
    return {
      data: demiKnowledgeData,
      signature: createKnowledgeSignature(demiKnowledgeData),
    };
  });
  const { data: knowledgeData, signature: baseDataSignature } =
    knowledgeSnapshot;
  const [inputDraft, setInputDraft] = useState('');
  const [showLearningManager, setShowLearningManager] = useState(false);
  const [learningFocusSignal, setLearningFocusSignal] = useState(0);
  const [exportReview, setExportReview] = useState<Record<string, unknown> | null>(null);
  const [exportProgress, setExportProgress] = useState<Record<string, unknown> | null>(null);
  const [pendingExportConfirm, setPendingExportConfirm] = useState<Record<string, unknown> | null>(null);
  const [backupProgress, setBackupProgress] = useState<BackupProgressState>(null);
  const [backupNotice, setBackupNotice] = useState<BackupNotice | null>(null);
  const [pendingBackupConfirm, setPendingBackupConfirm] = useState<PendingBackup | null>(null);
  const pendingBackupConfirmRef = useRef<PendingBackup | null>(pendingBackupConfirm);
  useEffect(() => {
    pendingBackupConfirmRef.current = pendingBackupConfirm;
  }, [pendingBackupConfirm]);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [desktopSidebarCollapsed, setDesktopSidebarCollapsed] = useState(false);
  const closeMobileSidebar = useCallback(() => setMobileSidebarOpen(false), []);
  const openMobileSidebar = useCallback(() => setMobileSidebarOpen(true), []);
  const toggleDesktopSidebar = useCallback(() => setDesktopSidebarCollapsed((collapsed) => !collapsed), []);
  const expandDesktopSidebar = useCallback(() => setDesktopSidebarCollapsed(false), []);

  const knowledgeImportInputRef = useRef<HTMLInputElement | null>(null);
  const backupImportInputRef = useRef<HTMLInputElement | null>(null);
  const streamBackupInputRef = useRef<HTMLInputElement | null>(null);
  const knowledgePackInputRef = useRef<HTMLInputElement | null>(null);
  const searchClientRef = useRef<ReturnType<typeof createKnowledgeSearchClient> | null>(null);
  const indexReadyRef = useRef(false);
  const [initialKnowledgeGate] = useState(createKnowledgeReadyGate);
  const knowledgeReadyGateRef = useRef(initialKnowledgeGate);
  const settleKnowledgeReadyGate = useCallback((ready: boolean) => {
    const gate = knowledgeReadyGateRef.current;
    if (gate.settled) return;
    gate.settled = true;
    gate.resolve(ready);
  }, []);
  const resetKnowledgeReadyGate = useCallback(() => {
    knowledgeReadyGateRef.current = createKnowledgeReadyGate();
  }, []);
  const waitForKnowledgeReady = useCallback(() => {
    if (indexReadyRef.current) return Promise.resolve(true);
    return knowledgeReadyGateRef.current.promise;
  }, []);
  const {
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
    loadLLM: handleLoadLLM,
    unloadLLM: handleUnloadLLM,
    removeLLM: handleRemoveLLM,
    installEmbeddingModel: handleInstallEmbeddingModel,
    removeEmbeddingModel: handleRemoveEmbeddingModel,
  } = useModelRuntime({
    searchClientRef,
    isKnowledgeReadyRef: indexReadyRef,
    waitForKnowledgeReady,
  });

  const {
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
  } = useChatConversation({
    llmState,
    llmClientRef,
    invalidateLLMGeneration,
    clearLLMIdleUnload,
    stopLLMGeneration,
    scheduleLLMIdleUnload,
  });
  const messagesRef = useRef(messages);
  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);

  const clearExportReview = useCallback(() => setExportReview(null), []);

  const learning = useLearningManagement({
    appendBotReply,
    clearExportReview,
  });
  const {
    learnedKnowledge,
    learnedTotal,
    reviewProposals,
    unknownQuestions,
    setUnknownQuestions,
    learningHistory,
    learningCount,
    handleBootstrapInitialized: initializeLearningState,
    handleBootstrapFailure,
    refreshLearnedKnowledge,
    refreshReviewProposals,
    refreshAfterFullRestore,
    handleLearnCommand,
    handleResolveReviewProposal,
    handleLoadLearnedVersions,
    handleRestoreLearnedVersion,
    handleRestoreLearning,
    handleDeleteHistoryEntry,
    handleClearLearningHistory,
    handleEditLearned,
    handleDeleteLearned,
    handleClearLearned,
    loadLearnedKnowledgePage,
  } = learning;
  const backupManagement = useMemo(() => createBackupManagement({
    knowledgeData,
    setKnowledgeSnapshot,
    setMessages,
    refreshAfterFullRestore,
    refreshLearnedKnowledge,
    refreshReviewProposals,
    clearExportReview,
    appendBotReply,
    setBackupProgress,
    setBackupNotice,
    setPendingBackupConfirm,
    setShowLearningManager,
  }), [
    knowledgeData,
    setKnowledgeSnapshot,
    setMessages,
    refreshAfterFullRestore,
    refreshLearnedKnowledge,
    refreshReviewProposals,
    clearExportReview,
    appendBotReply,
  ]);
  const {
    handleBackupExport,
    handleStreamingBackupExport,
    handleStreamingBackupImport,
    handleBackupImport,
    confirmPendingBackup,
    cancelPendingBackup,
  } = backupManagement;

  const handleBootstrapInitialized = useCallback((result: unknown) => {
    const bootstrapResult = result as { embeddingMetadata?: { ready?: boolean; indexed?: number } };
    initializeLearningState(result as Record<string, unknown>);
    if (bootstrapResult.embeddingMetadata?.ready) {
      setEmbeddingState({
        status: 'ready',
        progress: {
          stage: 'complete',
          processed: bootstrapResult.embeddingMetadata.indexed || 0,
          total: bootstrapResult.embeddingMetadata.indexed || 0,
        },
        error: '',
      });
    }
    settleKnowledgeReadyGate(true);
  }, [initializeLearningState, setEmbeddingState, settleKnowledgeReadyGate]);

  const onBootstrapFailure = useCallback(() => {
    settleKnowledgeReadyGate(false);
    handleBootstrapFailure();
  }, [handleBootstrapFailure, settleKnowledgeReadyGate]);

  const {
    isDataLoading,
    setIsDataLoading,
    bootstrapProgress,
    dataLoadError,
    retryBootstrap,
  } = useDemiBootstrap({
    knowledgeData,
    baseDataSignature,
    searchClientRef,
    indexReadyRef,
    onInitialized: handleBootstrapInitialized,
    onFailure: onBootstrapFailure,
  });

  const handleRetryBootstrap = useCallback(() => {
    resetKnowledgeReadyGate();
    retryBootstrap();
  }, [resetKnowledgeReadyGate, retryBootstrap]);

  const isTypingRef = useRef(isTyping);
  const isStreamingRef = useRef(isStreaming);
  const isDataLoadingRef = useRef(isDataLoading);
  useEffect(() => {
    isTypingRef.current = isTyping;
    isStreamingRef.current = isStreaming;
    isDataLoadingRef.current = isDataLoading;
  }, [isTyping, isStreaming, isDataLoading]);

  const knowledgeController = useMemo(() => createKnowledgeController({
    knowledgeData,
    baseDataSignature,
    searchClientRef,
    indexReadyRef,
    setIsDataLoading,
    setExportReview,
    setShowLearningManager,
    appendBotReply,
    refreshLearnedKnowledge,
    setExportProgress,
    setPendingExportConfirm,
  }), [
    knowledgeData,
    baseDataSignature,
    searchClientRef,
    indexReadyRef,
    setIsDataLoading,
    setExportReview,
    setShowLearningManager,
    appendBotReply,
    refreshLearnedKnowledge,
  ]);
  const {
    handleKnowledgeImport,
    handleKnowledgePackImport,
    handleExportButtonClick,
    resolveExport,
    cancelExport,
    confirmPendingExportDownload,
    cancelPendingExportConfirm,
  } = knowledgeController;

  const handleStreamingBackupImportButtonClick = useCallback(() => streamBackupInputRef.current?.click(), []);

  const handleBackupImportButtonClick = useCallback(() => backupImportInputRef.current?.click(), []);

  const handleKnowledgePackImportButtonClick = useCallback(() => {
    knowledgePackInputRef.current?.click();
  }, []);

  const handleImportButtonClick = useCallback(() => {
    appendBotReply(
      'Chọn tệp JSON kho kiến thức Demi có đủ suggestedQuestions và qaData để nhập.'
    );
    knowledgeImportInputRef.current?.click();
  }, [appendBotReply]);

  const getMessages = useCallback(() => messagesRef.current, []);

  const chatController = useMemo(() => createChatController({
    isTypingRef,
    isStreamingRef,
    isDataLoadingRef,
    setMessages,
    getMessages,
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
    llmStatusRef,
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
    beginConversationTurn,
    isCurrentConversationTurn,
    streamFlushRef,
    streamRafCancelRef,
  }), [
    setMessages,
    getMessages,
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
    llmStatusRef,
    llmClientRef,
    setUnknownQuestions,
    startTypewriterReply,
    scheduleLLMIdleUnload,
    beginLLMGeneration,
    activeBotIdRef,
    streamFlushRef,
    streamRafCancelRef,
    setLLMState,
    isCurrentLLMGeneration,
    stopStreamingCleanly,
    clearConversation,
    beginConversationTurn,
    isCurrentConversationTurn,
  ]);
  const { handleSendMessage, handleClearHistory } = chatController;

  const handleConfirmPendingExport = useCallback(
    () => confirmPendingExportDownload(pendingExportConfirm),
    [confirmPendingExportDownload, pendingExportConfirm]
  );

  const handleConfirmPendingBackup = useCallback(
    () => confirmPendingBackup(pendingBackupConfirm),
    [confirmPendingBackup, pendingBackupConfirm]
  );

  const handleCancelPendingBackup = useCallback(
    () => cancelPendingBackup(pendingBackupConfirm),
    [cancelPendingBackup, pendingBackupConfirm]
  );

  const handleCancelExport = useCallback(() => {
    cancelExport();
    cancelPendingExportConfirm();
    void cancelPendingBackup(pendingBackupConfirmRef.current);
    setShowLearningManager(false);
    setLearningFocusSignal(0);
    clearExportReview();
  }, [cancelExport, cancelPendingExportConfirm, cancelPendingBackup, clearExportReview]);

  useEffect(() => {
    const handleGlobalKeyDown = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setShowLearningManager(true);
        setLearningFocusSignal((signal) => signal + 1);
        return;
      }
      if (event.key === 'Escape' && !event.defaultPrevented) {
        if (showLearningManager || mobileSidebarOpen) return;
        if (isTyping || isStreaming) {
          event.preventDefault();
          stopStreamingCleanly();
        }
      }
    };
    document.addEventListener('keydown', handleGlobalKeyDown);
    return () => document.removeEventListener('keydown', handleGlobalKeyDown);
  }, [showLearningManager, mobileSidebarOpen, isTyping, isStreaming, stopStreamingCleanly]);

  const handleDismissBackupNotice = useCallback(() => setBackupNotice(null), []);

  const originalCount = knowledgeData?.qaData?.length ?? 0;

  const learningManagerProps = useMemo(() => ({
    llmState,
    onLoadLLM: handleLoadLLM,
    onUnloadLLM: handleUnloadLLM,
    onRemoveLLM: handleRemoveLLM,
    learned: learnedKnowledge,
    unknown: unknownQuestions,
    history: learningHistory,
    reviewProposals,
    onResolveReview: handleResolveReviewProposal,
    onLoadVersions: handleLoadLearnedVersions,
    onRestoreVersion: handleRestoreLearnedVersion,
    learningCount,
    originalCount,
    exportReview,
    onEdit: handleEditLearned,
    onDelete: handleDeleteLearned,
    onClearAll: handleClearLearned,
    onExport: handleExportButtonClick,
    onResolveExport: resolveExport,
    exportProgress,
    pendingExportConfirm,
    onCancelExportJob: cancelExport,
    onConfirmPendingExport: handleConfirmPendingExport,
    onCancelPendingExport: cancelPendingExportConfirm,
    backupProgress,
    backupNotice,
    onDismissBackupNotice: handleDismissBackupNotice,
    pendingBackupConfirm,
    onConfirmPendingBackup: handleConfirmPendingBackup,
    onCancelPendingBackup: handleCancelPendingBackup,
    onRestore: handleRestoreLearning,
    onDeleteHistoryEntry: handleDeleteHistoryEntry,
    onClearHistory: handleClearLearningHistory,
    onExportBackup: handleBackupExport,
    onImportBackup: handleBackupImportButtonClick,
    onExportStreamingBackup: handleStreamingBackupExport,
    onImportStreamingBackup: handleStreamingBackupImportButtonClick,
    onLoadPage: loadLearnedKnowledgePage,
    learnedTotal,
    onInstallEmbeddingModel: handleInstallEmbeddingModel,
    onRemoveEmbeddingModel: handleRemoveEmbeddingModel,
    embeddingState,
    onCancelExport: handleCancelExport,
    focusSearchSignal: learningFocusSignal,
  }), [
    llmState,
    handleLoadLLM,
    handleUnloadLLM,
    handleRemoveLLM,
    learnedKnowledge,
    unknownQuestions,
    learningHistory,
    reviewProposals,
    handleResolveReviewProposal,
    handleLoadLearnedVersions,
    handleRestoreLearnedVersion,
    learningCount,
    originalCount,
    exportReview,
    exportProgress,
    pendingExportConfirm,
    backupProgress,
    backupNotice,
    handleDismissBackupNotice,
    pendingBackupConfirm,
    handleEditLearned,
    handleDeleteLearned,
    handleClearLearned,
    handleExportButtonClick,
    resolveExport,
    cancelExport,
    handleConfirmPendingExport,
    cancelPendingExportConfirm,
    handleConfirmPendingBackup,
    handleCancelPendingBackup,
    handleRestoreLearning,
    handleDeleteHistoryEntry,
    handleClearLearningHistory,
    handleBackupExport,
    handleBackupImportButtonClick,
    handleStreamingBackupExport,
    handleStreamingBackupImportButtonClick,
    loadLearnedKnowledgePage,
    learnedTotal,
    handleInstallEmbeddingModel,
    handleRemoveEmbeddingModel,
    embeddingState,
    handleCancelExport,
    learningFocusSignal,
  ]);

  const handleOpenLearningManager = useCallback(() => setShowLearningManager(true), []);
  const handleTeachQuestion = useCallback((question: string) => {
    setInputDraft(`/learn ${String(question ?? '').trim()} | `);
  }, []);
  const lastUserQuestion = useMemo(() => {
    for (let index = messages.length - 1; index >= 0; index -= 1) {
      if (messages[index]?.sender === 'user') return messages[index].text;
    }
    return '';
  }, [messages]);

  const suggestedQuestions = knowledgeData?.suggestedQuestions || EMPTY_SUGGESTED_QUESTIONS;
  const activeTransferProgress = exportProgress?.active ? exportProgress : backupProgress;
  const activeCancelTransfer = exportProgress?.active ? cancelExport : undefined;
  const reviewCount = reviewProposals.length;
  const isChatBusy = isTyping || isStreaming || isDataLoading;
  const isKnowledgeActionsDisabled = isChatBusy || Boolean(exportProgress?.active || backupProgress?.active);

  return (
    <div data-theme={theme} className="demi-shell flex h-dvh min-h-0 min-w-0 overflow-hidden text-[var(--text-primary)]">
      <ChatSidebar
        onSelectQuestion={handleSendMessage}
        onNewChat={handleClearHistory}
        onOpenLearningManager={handleOpenLearningManager}
        suggestedQuestions={suggestedQuestions}
        activeQuestion={lastUserQuestion}
        learnedTotal={learnedTotal}
        originalCount={originalCount}
        reviewCount={reviewCount}
        embeddingStatus={embeddingState.status}
        disabled={isChatBusy}
        mobileOpen={mobileSidebarOpen}
        onCloseMobile={closeMobileSidebar}
        desktopCollapsed={desktopSidebarCollapsed}
        onToggleDesktopCollapse={toggleDesktopSidebar}
      />

      <ChatWindow
        messages={messages}
        onOpenLearningManager={handleOpenLearningManager}
        onTeachQuestion={handleTeachQuestion}
        suggestedQuestions={suggestedQuestions}
        isTyping={isTyping}
        isStreaming={isStreaming}
        onSendMessage={handleSendMessage}
        inputDraft={inputDraft}
        onInputDraftChange={setInputDraft}
        onStopGenerating={stopStreamingCleanly}
        onClearHistory={handleClearHistory}
        onOpenMobileSidebar={openMobileSidebar}
        onImportKnowledge={handleImportButtonClick}
        onImportKnowledgePack={handleKnowledgePackImportButtonClick}
        onExportKnowledge={handleExportButtonClick}
        knowledgeActionsDisabled={isKnowledgeActionsDisabled}
        isDataLoading={isDataLoading}
        dataLoadError={dataLoadError}
        dataLoadingStatus={bootstrapProgress?.label}
        onRetryDataLoad={handleRetryBootstrap}
        llmStatus={llmState.status}
        reviewCount={reviewCount}
        theme={theme}
        onToggleTheme={handleToggleTheme}
        operationProgress={activeTransferProgress}
        onCancelTransfer={activeCancelTransfer}
        desktopSidebarCollapsed={desktopSidebarCollapsed}
        onExpandDesktopSidebar={expandDesktopSidebar}
      />
      {showLearningManager && <LearningManager {...learningManagerProps} />}
      <input
        ref={backupImportInputRef}
        id="demi-backup-import-input"
        name="demiBackupImport"
        type="file"
        accept=".json,application/json"
        aria-label="Nhập backup Demi"
        className="hidden"
        onChange={(event: ChangeEvent<HTMLInputElement>) => handleBackupImport(event)}
      />
      <input
        ref={streamBackupInputRef}
        id="demi-stream-backup-import-input"
        name="demiStreamBackupImport"
        type="file"
        accept=".ndjson,application/x-ndjson"
        aria-label="Nhập backup kiến thức streaming"
        className="hidden"
        onChange={(event: ChangeEvent<HTMLInputElement>) => handleStreamingBackupImport(event)}
      />
      <input
        ref={knowledgePackInputRef}
        id="demi-knowledge-pack-import-input"
        name="demiKnowledgePackImport"
        type="file"
        multiple
        accept=".json,.jsonl,application/json,application/x-ndjson"
        aria-label="Nhập gói kiến thức Demi"
        className="hidden"
        onChange={(event: ChangeEvent<HTMLInputElement>) => handleKnowledgePackImport(event)}
      />
      <input
        ref={knowledgeImportInputRef}
        id="demi-knowledge-import-input"
        name="demiKnowledgeImport"
        type="file"
        accept=".json,application/json"
        aria-label="Nhập tệp dữ liệu JSON"
        className="hidden"
        onChange={(event: ChangeEvent<HTMLInputElement>) => handleKnowledgeImport(event)}
      />
    </div>
  );
}
