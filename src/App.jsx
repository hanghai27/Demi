import { useCallback, useEffect, useRef, useState } from 'react';
import ChatSidebar from './components/ChatSidebar';
import ChatWindow from './components/ChatWindow';
import LearningManager from './components/LearningManager';
import trafficSafetyData from './data/trafficSafetyData.json' with {
  type: 'json',
};
import {
  findBotResponse,
  formatMessageTime,
  getNextStreamIndex,
  findBestAnswer,
  learnFromCommand,
  extractKeywords,
  validateLearnedKnowledge,
  areQuestionScopesEquivalent,
  calculateSimilarity,
} from './utils/chatbotEngine';
import {
  clearChatHistory,
  createKnowledgeExport,
  getKnowledgeOverrides,
  loadCustomKnowledge,
  loadChatHistory,
  parseKnowledgeFile,
  parseKnowledgeImport,
  saveCustomKnowledge,
  saveChatHistory,
  loadLearnedKnowledge,
  saveLearnedKnowledge,
  recordUnknownQuestion,
  recordLearningHistory,
  createKnowledgeExportReport,
  resolveKnowledgeExportConflicts,
  loadUnknownQuestions,
  loadLearningHistory,
  deleteLearnedKnowledge,
  clearLearnedKnowledge,
  createLearningSnapshot,
  restoreLearningSnapshot,
} from './utils/chatStorage';

const MAX_IMPORT_SIZE_BYTES = 32 * 1024 * 1024;
const BASE_DATA_SIGNATURE = JSON.stringify(trafficSafetyData);

export default function App() {
  const [messages, setMessages] = useState(() => loadChatHistory());
  const [knowledgeSnapshot, setKnowledgeSnapshot] = useState(() => ({
    data: trafficSafetyData,
    signature: BASE_DATA_SIGNATURE,
  }));
  const { data: knowledgeData, signature: baseDataSignature } =
    knowledgeSnapshot;
  const [customKnowledge, setCustomKnowledge] = useState([]);
  const [learnedKnowledge, setLearnedKnowledge] = useState(() => loadLearnedKnowledge());
  const [inputDraft, setInputDraft] = useState('');
  const [showLearningManager, setShowLearningManager] = useState(false);
  const [unknownQuestions, setUnknownQuestions] = useState(() => loadUnknownQuestions());
  const [learningHistory, setLearningHistory] = useState(() => loadLearningHistory());
  const [exportReview, setExportReview] = useState(null);
  const [isDataLoading, setIsDataLoading] = useState(true);
  const [dataLoadError, setDataLoadError] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const knowledgeImportInputRef = useRef(null);
  const thinkingTimerRef = useRef(null);
  const streamingTimerRef = useRef(null);
  const activeBotIdRef = useRef(null);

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

  useEffect(() => {
    return () => clearAllTimers();
  }, [clearAllTimers]);

  useEffect(() => {
    let cancelled = false;

    const loadLatestKnowledge = async () => {
      try {
        const response = await fetch(
          `${import.meta.env.BASE_URL}trafficSafetyData.json?v=${Date.now()}`,
          { cache: 'no-store' }
        );
        if (!response.ok) {
          throw new Error(`Tải dữ liệu thất bại (${response.status}).`);
        }

        const latestData = parseKnowledgeFile(await response.text());
        const latestSignature = JSON.stringify(latestData);

        if (cancelled) {
          return;
        }

        setKnowledgeSnapshot({
          data: latestData,
          signature: latestSignature,
        });
        setLearnedKnowledge(loadLearnedKnowledge());
        setUnknownQuestions(loadUnknownQuestions());
        setLearningHistory(loadLearningHistory());
        setCustomKnowledge(
          loadCustomKnowledge(
            undefined,
            latestSignature,
            latestData.qaData
          )
        );
      } catch (error) {
        if (!cancelled) {
          setCustomKnowledge(
            loadCustomKnowledge(
              undefined,
              BASE_DATA_SIGNATURE,
              trafficSafetyData.qaData
            )
          );
          setDataLoadError(
            error instanceof Error ? error.message : 'Lỗi không xác định.'
          );
        }
      } finally {
        if (!cancelled) {
          setIsDataLoading(false);
        }
      }
    };

    void loadLatestKnowledge();
    return () => {
      cancelled = true;
    };
  }, []);

  // Tránh ghi localStorage ở mỗi nhịp đánh máy; lưu sau khi phản hồi hoàn tất.
  useEffect(() => {
    if (isStreaming) {
      return;
    }

    if (messages.length === 0) {
      clearChatHistory();
      return;
    }
    saveChatHistory(messages);
  }, [messages, isStreaming]);

  const stopStreamingCleanly = useCallback(() => {
    clearAllTimers();
    const activeId = activeBotIdRef.current;
    if (activeId) {
      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === activeId ? { ...msg, isStreaming: false } : msg
        )
      );
      activeBotIdRef.current = null;
    }
    setIsTyping(false);
    setIsStreaming(false);
  }, [clearAllTimers]);

  const startTypewriterReply = useCallback(
    (fullText, metadata = {}) => {
      const botId = `bot-${Date.now()}`;
      const timestamp = formatMessageTime(new Date());
      activeBotIdRef.current = botId;

      const prefersReducedMotion =
        typeof window !== 'undefined' &&
        window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

      if (prefersReducedMotion) {
        setMessages((prev) => [
          ...prev,
          { id: botId, sender: 'bot', text: fullText, time: timestamp, isStreaming: false, ...metadata },
        ]);
        activeBotIdRef.current = null;
        setIsTyping(false);
        setIsStreaming(false);
        return;
      }

      setIsTyping(false);
      setIsStreaming(true);

      let cursor = getNextStreamIndex(fullText.length, 0, 3);
      setMessages((prev) => [
        ...prev,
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
        cursor = getNextStreamIndex(fullText.length, cursor, 3);
        const done = cursor >= fullText.length;

        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === botId
              ? {
                  ...msg,
                  text: fullText.slice(0, cursor),
                  isStreaming: !done,
                }
              : msg
          )
        );

        if (done) {
          clearAllTimers();
          activeBotIdRef.current = null;
          setIsStreaming(false);
        }
      }, 20);
    },
    [clearAllTimers]
  );

  const appendBotReply = (text) => {
    setMessages((prev) => [
      ...prev,
      {
        id: `bot-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        sender: 'bot',
        text,
        time: formatMessageTime(new Date()),
        isStreaming: false,
      },
    ]);
  };

  const handleLearnCommand = (payload) => {
    const before = createLearningSnapshot();
    const result = learnFromCommand(payload, learnedKnowledge);
    if (!result.ok) { appendBotReply(result.error); return; }
    const next = result.updated ? learnedKnowledge.map(item => item.id === result.entry.id ? result.entry : item) : [result.entry, ...learnedKnowledge];
    if (!saveLearnedKnowledge(next)) { appendBotReply('Không lưu được kiến thức. Hãy kiểm tra dung lượng localStorage.'); return; }
    setLearnedKnowledge(next);
    recordLearningHistory({action: result.updated ? 'update' : 'learn', id: result.entry.id, question: result.entry.question, before});
    setLearningHistory(loadLearningHistory());
    appendBotReply(result.updated ? 'Đã cập nhật kiến thức đã học thành công.' : 'Đã học câu hỏi mới thành công! Kiến thức được sử dụng ngay.');
    return;
  };

  const handleKnowledgeImport = async (event) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file) {
      return;
    }

    try {
      if (file.size > MAX_IMPORT_SIZE_BYTES) {
        throw new Error('Tệp vượt quá giới hạn 32 MB.');
      }

      const importedEntries = parseKnowledgeImport(await file.text());
      const updatedKnowledge = getKnowledgeOverrides(
        knowledgeData.qaData,
        importedEntries
      );

      if (
        !saveCustomKnowledge(updatedKnowledge, undefined, baseDataSignature)
      ) {
        throw new Error('Không lưu được dữ liệu vào trình duyệt.');
      }

      setCustomKnowledge(updatedKnowledge);
      appendBotReply(
        `Đã nhập ${importedEntries.length} mục và đồng bộ kho dữ liệu cục bộ; dùng /export để tải tệp cập nhật về dự án.`
      );
    } catch (error) {
      const message =
        error instanceof Error ? error.message : 'Lỗi không xác định.';
      appendBotReply(`Không nhập được dữ liệu: ${message}`);
    } finally {
      input.value = '';
    }
  };

  const downloadKnowledgeFile = (knowledgeFile) => {
    const file = new Blob([JSON.stringify(knowledgeFile, null, 2)], {
      type: 'application/json',
    });
    const fileUrl = URL.createObjectURL(file);
    const downloadLink = document.createElement('a');
    downloadLink.href = fileUrl;
    downloadLink.download = 'trafficSafetyData.json';
    document.body.appendChild(downloadLink);
    downloadLink.click();
    downloadLink.remove();
    window.setTimeout(() => URL.revokeObjectURL(fileUrl), 1000);
  };

  const getExportEntries = () => [...learnedKnowledge, ...customKnowledge.map(item => ({id:item.id, question:(item.keywords || []).join(' '), keywords:item.keywords || [], answer:item.answer}))];
  const exportKnowledge = () => {
    const report = createKnowledgeExportReport(knowledgeData, getExportEntries());
    if (report.conflicts.length) { setExportReview(report); setShowLearningManager(true); return false; }
    const { original, learned, added, duplicates, conflicts, total } = report.stats;
    if (!window.confirm(`Thống kê Export\\n- Bản ghi gốc: ${original}\\n- Bản ghi đã học: ${learned}\\n- Bản ghi mới: ${added}\\n- Bản ghi trùng đã xử lý: ${duplicates}\\n- Xung đột: ${conflicts}\\n- Tổng sau hợp nhất: ${total}\\n\\nBạn muốn tiếp tục tải JSON?`)) return false;
    downloadKnowledgeFile(report.data);
    return true;
  };
  const resolveExport = (choices) => {
    const report = resolveKnowledgeExportConflicts(knowledgeData, getExportEntries(), choices);
    if (report.conflicts.length) { setExportReview(report); return; }
    const stats=report.stats;
    if (!window.confirm(`Đã xử lý xung đột.\\nBản ghi gốc: ${stats.original} · Đã học: ${stats.learned} · Mới: ${stats.added} · Trùng: ${stats.duplicates} · Tổng: ${stats.total}\\nTải trafficSafetyData.json?`)) return;
    downloadKnowledgeFile(report.data); setExportReview(null); setShowLearningManager(false);
  };
  const handleRestoreLearning = (snapshot) => {
    const before=createLearningSnapshot();
    if(!restoreLearningSnapshot(snapshot)){appendBotReply('Không thể khôi phục dữ liệu học.');return;}
    setLearnedKnowledge(loadLearnedKnowledge());setUnknownQuestions(loadUnknownQuestions());setLearningHistory(loadLearningHistory());
    recordLearningHistory({action:'restore',question:'Khôi phục bản sao lưu học tập',before});setLearningHistory(loadLearningHistory());
  };
  const handleEditLearned = (id, patch) => {
    const question = typeof patch?.question === 'string' ? patch.question.trim() : '';
    const answer = typeof patch?.answer === 'string' ? patch.answer.trim() : '';
    const validation = validateLearnedKnowledge({ question, answer });
    if (!validation.valid) {
      appendBotReply(validation.error);
      return false;
    }

    const duplicate = learnedKnowledge.find((item) =>
      item.id !== id &&
      areQuestionScopesEquivalent(question, item.question) &&
      calculateSimilarity(question, item.question) >= 0.58
    );
    if (duplicate) {
      appendBotReply(`Câu hỏi này gần trùng với kiến thức “${duplicate.question}”. Hãy chỉnh sửa mục đã có để tránh tạo hai câu trả lời cạnh tranh.`);
      return false;
    }

    const before = createLearningSnapshot();
    const next = learnedKnowledge.map((item) => item.id === id
      ? { ...item, question, answer, keywords: extractKeywords(question), updatedAt: new Date().toISOString() }
      : item);
    if (!next.some((item) => item.id === id) || !saveLearnedKnowledge(next)) {
      appendBotReply('Không lưu được thay đổi. Hãy kiểm tra dữ liệu và dung lượng trình duyệt.');
      return false;
    }
    setLearnedKnowledge(next);
    recordLearningHistory({ action: 'edit', id, question, before });
    setLearningHistory(loadLearningHistory());
    return true;
  };

  const handleDeleteLearned = (id) => {
    const item=learnedKnowledge.find(x=>x.id===id); const before=createLearningSnapshot();
    if(!deleteLearnedKnowledge(id)){appendBotReply('Không thể xóa kiến thức.');return;}
    setLearnedKnowledge(loadLearnedKnowledge()); recordLearningHistory({action:'delete',id,question:item?.question,before}); setLearningHistory(loadLearningHistory());
  };
  const handleClearLearned = () => {
    const before=createLearningSnapshot(); if(!clearLearnedKnowledge()){appendBotReply('Không thể xóa dữ liệu học.');return;}
    setLearnedKnowledge([]);setUnknownQuestions([]);recordLearningHistory({action:'clear',question:'Xóa toàn bộ dữ liệu học',before});setLearningHistory(loadLearningHistory());setExportReview(null); appendBotReply('Đã xóa toàn bộ dữ liệu học trên trình duyệt.');
  };

  const handleImportButtonClick = () => {
    appendBotReply(
      'Chọn tệp trafficSafetyData.json có đủ suggestedQuestions, legalSources và qaData để nhập.'
    );
    knowledgeImportInputRef.current?.click();
  };

  const handleExportButtonClick = () => {
    try {
      if (exportKnowledge()) {
        appendBotReply(
          'Đã xuất tệp trafficSafetyData.json. Hãy kiểm tra nội dung trước khi cập nhật dự án.'
        );
      }
    } catch (error) {
      const message =
        error instanceof Error ? error.message : 'Lỗi không xác định.';
      appendBotReply(`Không xuất được dữ liệu: ${message}`);
    }
  };

  const handleSendMessage = (rawText) => {
    const cleanText = rawText.trim();
    if (!cleanText || isTyping || isStreaming || isDataLoading) {
      return;
    }

    const userMsg = {
      id: `user-${Date.now()}`,
      sender: 'user',
      text: cleanText,
      time: formatMessageTime(new Date()),
    };

    setMessages((prev) => [...prev, userMsg]);

    const command = cleanText.match(/^\/([a-z]+)(?:\s|$)/i)?.[1]?.toLowerCase();
    if (command) {
      clearAllTimers();
      setIsTyping(false);
      setIsStreaming(false);

      if (command === 'help' || command === 'lenh') {
        appendBotReply(
          'Lệnh hỗ trợ:\n/learn từ khóa 1, từ khóa 2 | nội dung trả lời\n/import — chọn trafficSafetyData.json; đồng bộ kho cục bộ theo nội dung tệp\n/export — tải trafficSafetyData.json gồm dữ liệu gốc và dữ liệu đã học\n/help — xem hướng dẫn\n\nDữ liệu /learn chỉ lưu trên trình duyệt hiện tại. Muốn cập nhật GitHub Pages, hãy /export, kiểm tra nội dung rồi đưa tệp vào dự án và deploy lại.'
        );
      } else if (command === 'learn') {
        handleLearnCommand(cleanText.slice(command.length + 1).trim());
      } else if (command === 'import') {
        handleImportButtonClick();
      } else if (command === 'export') {
        handleExportButtonClick();
      } else {
        appendBotReply('Không nhận diện được lệnh. Gõ /help để xem lệnh hỗ trợ.');
      }
      return;
    }

    setIsTyping(true);

    clearAllTimers();
    thinkingTimerRef.current = setTimeout(() => {
      const result = findBestAnswer(cleanText, [...learnedKnowledge, ...customKnowledge, ...knowledgeData.qaData]);
      if (result.status === 'unknown') { recordUnknownQuestion(cleanText); setUnknownQuestions(loadUnknownQuestions()); }
      startTypewriterReply(result.answer, result.status === 'unknown' ? { unknownQuestion: cleanText } : {});
    }, 550);
  };

  const handleClearHistory = () => {
    clearAllTimers();
    activeBotIdRef.current = null;
    setIsTyping(false);
    setIsStreaming(false);
    clearChatHistory();
    setMessages([]);
  };

  return (
    <div className="flex h-dvh overflow-hidden bg-slate-100 text-slate-900">
      <ChatSidebar
        onSelectQuestion={handleSendMessage}
        onNewChat={handleClearHistory}
        suggestedQuestions={knowledgeData.suggestedQuestions}
        disabled={isTyping || isStreaming || isDataLoading}
        mobileOpen={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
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
        onOpenMobileSidebar={() => setMobileSidebarOpen(true)}
        onImportKnowledge={handleImportButtonClick}
        onExportKnowledge={handleExportButtonClick}
        knowledgeActionsDisabled={
          isTyping || isStreaming || isDataLoading
        }
        isDataLoading={isDataLoading}
        dataLoadError={dataLoadError}
      />
      {showLearningManager && <LearningManager learned={learnedKnowledge} unknown={unknownQuestions} history={learningHistory} originalCount={knowledgeData.qaData.length} exportReview={exportReview} onEdit={handleEditLearned} onDelete={handleDeleteLearned} onClearAll={handleClearLearned} onExport={exportKnowledge} onResolveExport={resolveExport} onRestore={handleRestoreLearning} onCancelExport={() => {setShowLearningManager(false);setExportReview(null);}} />}
      <input
        ref={knowledgeImportInputRef}
        type="file"
        accept=".json,application/json"
        aria-label="Nhập tệp dữ liệu JSON"
        className="hidden"
        onChange={handleKnowledgeImport}
      />
    </div>
  );
}
