import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ChatSidebar } from '../features/chat/ChatComponents.jsx';
import ChatWindow from '../features/chat/ChatComponents.jsx';
import LearningManager from '../features/learning/learningFeature.jsx';
import demiKnowledgeData from '../data/demi-knowledge.json';
import { useModelRuntime } from '../features/models/useModelRuntime.js';
import { useDemiBootstrap } from './bootstrap/useDemiBootstrap.js';
import { useChatConversation } from '../features/chat/chatRuntime.js';
import { createBackupManagement } from '../features/backup/backupService.js';
import { createKnowledgeController } from '../features/knowledge/knowledgePack.js';
import { createChatController } from '../features/chat/chatRuntime.js';
import { useLearningManagement } from '../features/learning/learningFeature.jsx';

export default function App() {
  const [theme, setTheme] = useState(() => {
    try {
      return window.localStorage.getItem('demi_theme') === 'light' ? 'light' : 'dark';
    } catch {
      return 'dark';
    }
  });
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
    return { data: demiKnowledgeData, signature: JSON.stringify(demiKnowledgeData) };
  });
  const { data: knowledgeData, signature: baseDataSignature } =
    knowledgeSnapshot;
  const [inputDraft, setInputDraft] = useState('');
  const [showLearningManager, setShowLearningManager] = useState(false);
  const [exportReview, setExportReview] = useState(null);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const closeMobileSidebar = useCallback(() => setMobileSidebarOpen(false), []);
  const openMobileSidebar = useCallback(() => setMobileSidebarOpen(true), []);

  const knowledgeImportInputRef = useRef(null);
  const backupImportInputRef = useRef(null);
  const streamBackupInputRef = useRef(null);
  const knowledgePackInputRef = useRef(null);
  const searchClientRef = useRef(null);
  const indexReadyRef = useRef(false);
  const {
    embeddingState,
    setEmbeddingState,
    llmState,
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
  } = useModelRuntime({ searchClientRef });

  const {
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
  } = backupManagement;

  const handleBootstrapInitialized = useCallback((result) => {
    initializeLearningState(result);
    if (result.embeddingMetadata?.ready) {
      setEmbeddingState({
        status: 'ready',
        progress: {
          stage: 'complete',
          processed: result.embeddingMetadata.indexed || 0,
          total: result.embeddingMetadata.indexed || 0,
        },
        error: '',
      });
    }
  }, [initializeLearningState, setEmbeddingState]);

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
    onFailure: handleBootstrapFailure,
  });

  const knowledgeController = useMemo(() => createKnowledgeController({
    knowledgeData,
    baseDataSignature,
    searchClientRef,
    indexReadyRef,
    setIsDataLoading,
    setExportReview,
    setShowLearningManager,
    appendBotReply,
  }), [
    knowledgeData,
    baseDataSignature,
    searchClientRef,
    indexReadyRef,
    setIsDataLoading,
    setExportReview,
    setShowLearningManager,
    appendBotReply,
  ]);
  const {
    handleKnowledgeImport,
    handleKnowledgePackImport,
    handleExportButtonClick,
    exportKnowledge,
    resolveExport,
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
    isTyping,
    isStreaming,
    isDataLoading,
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
    beginConversationTurn,
    isCurrentConversationTurn,
  }), [
    isTyping,
    isStreaming,
    isDataLoading,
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
    beginConversationTurn,
    isCurrentConversationTurn,
  ]);
  const { handleSendMessage, handleClearHistory } = chatController;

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
    originalCount: knowledgeData.qaData.length,
    exportReview,
    onEdit: handleEditLearned,
    onDelete: handleDeleteLearned,
    onClearAll: handleClearLearned,
    onExport: exportKnowledge,
    onResolveExport: resolveExport,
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
    onCancelExport: () => {
      setShowLearningManager(false);
      clearExportReview();
    },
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
    knowledgeData.qaData.length,
    exportReview,
    handleEditLearned,
    handleDeleteLearned,
    handleClearLearned,
    exportKnowledge,
    resolveExport,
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
    clearExportReview,
  ]);

  return (
    <div data-theme={theme} className="demi-shell flex h-dvh min-h-0 min-w-0 overflow-hidden bg-[var(--app-bg)] text-[var(--text-primary)]">
      <ChatSidebar
        onSelectQuestion={handleSendMessage}
        onNewChat={handleClearHistory}
        onOpenLearningManager={() => setShowLearningManager(true)}
        suggestedQuestions={knowledgeData.suggestedQuestions}
        learnedTotal={learnedTotal}
        originalCount={knowledgeData.qaData.length}
        reviewCount={reviewProposals.length}
        embeddingStatus={embeddingState.status}
        disabled={isTyping || isStreaming || isDataLoading}
        mobileOpen={mobileSidebarOpen}
        onCloseMobile={closeMobileSidebar}
      />

      <ChatWindow
        messages={messages}
        onOpenLearningManager={() => setShowLearningManager(true)}
        onTeachQuestion={(question) => setInputDraft('/learn ' + question + ' |')}
        suggestedQuestions={knowledgeData.suggestedQuestions}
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
        knowledgeActionsDisabled={
          isTyping || isStreaming || isDataLoading
        }
        isDataLoading={isDataLoading}
        dataLoadError={dataLoadError}
        dataLoadingStatus={bootstrapProgress?.label}
        onRetryDataLoad={retryBootstrap}
        llmStatus={llmState.status}
        reviewCount={reviewProposals.length}
        theme={theme}
        onToggleTheme={handleToggleTheme}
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
        onChange={handleBackupImport}
      />
      <input
        ref={streamBackupInputRef}
        id="demi-stream-backup-import-input"
        name="demiStreamBackupImport"
        type="file"
        accept=".ndjson,application/x-ndjson"
        aria-label="Nhập backup kiến thức streaming"
        className="hidden"
        onChange={handleStreamingBackupImport}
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
        onChange={handleKnowledgePackImport}
      />
      <input
        ref={knowledgeImportInputRef}
        id="demi-knowledge-import-input"
        name="demiKnowledgeImport"
        type="file"
        accept=".json,application/json"
        aria-label="Nhập tệp dữ liệu JSON"
        className="hidden"
        onChange={handleKnowledgeImport}
      />
    </div>
  );
}
