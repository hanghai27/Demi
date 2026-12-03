import { useCallback, useEffect, useRef, useState } from 'react';
import { createLLMClient } from '../../infrastructure/workers/workerClients.js';
import { DEFAULT_LLM_MODEL, DEFAULT_LLM_MODEL_ID, LLM_IDLE_UNLOAD_MS } from '../../engines/llm/modelCatalog.js';

function getErrorMessage(error, fallback) {
  return error instanceof Error ? error.message : fallback;
}

export function useModelRuntime({ searchClientRef }) {
  const [embeddingState, setEmbeddingState] = useState({
    status: 'not-installed',
    progress: null,
    error: '',
  });
  const [llmState, setLLMState] = useState({
    status: 'not-loaded',
    progress: null,
    error: '',
    modelId: DEFAULT_LLM_MODEL_ID,
    device: null,
    dtype: null,
    cached: null,
  });
  const llmClientRef = useRef(null);
  const llmIdleTimerRef = useRef(null);
  const generationRef = useRef(0);

  useEffect(() => {
    const client = createLLMClient({
      onRuntimeChanged: ({ device, dtype }) => {
        setLLMState((current) => ({ ...current, device, dtype }));
      },
    });
    llmClientRef.current = client;
    return () => {
      generationRef.current += 1;
      if (llmIdleTimerRef.current) clearTimeout(llmIdleTimerRef.current);
      client.dispose();
      llmClientRef.current = null;
    };
  }, []);

  const clearLLMIdleUnload = useCallback(() => {
    if (llmIdleTimerRef.current) {
      clearTimeout(llmIdleTimerRef.current);
      llmIdleTimerRef.current = null;
    }
  }, []);

  const scheduleLLMIdleUnload = useCallback(() => {
    clearLLMIdleUnload();
    llmIdleTimerRef.current = setTimeout(async () => {
      try {
        await llmClientRef.current?.unload();
        setLLMState((current) => ['loaded', 'error'].includes(current.status)
          ? { ...current, status: 'not-loaded', progress: null }
          : current);
      } catch (error) {
        console.warn('Demi: không thể tự giải phóng bộ nhớ mô hình.', error);
      }
    }, LLM_IDLE_UNLOAD_MS);
  }, [clearLLMIdleUnload, llmClientRef]);

  const beginLLMGeneration = useCallback(() => {
    generationRef.current += 1;
    return generationRef.current;
  }, []);

  const invalidateLLMGeneration = useCallback(() => {
    generationRef.current += 1;
  }, []);

  const isCurrentLLMGeneration = useCallback(
    (generation) => generation === generationRef.current,
    [],
  );

  const stopLLMGeneration = useCallback(async () => {
    if (llmClientRef.current && llmState.status === 'generating') {
      const stopRequest = llmClientRef.current.stop().catch(() => {});
      setLLMState((current) => ({ ...current, status: 'loaded' }));
      await stopRequest;
    }
  }, [llmState.status]);

  const loadLLM = useCallback(async () => {
    const client = llmClientRef.current;
    if (!client || ['loading', 'generating', 'removing'].includes(llmState.status)) return;
    setLLMState((current) => ({ ...current, status: 'loading', progress: null, error: '' }));
    try {
      const result = await client.load(DEFAULT_LLM_MODEL, {
        onProgress: (progress) => setLLMState((current) => ({
          ...current,
          status: 'loading',
          progress,
          error: '',
        })),
      });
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
      setLLMState((current) => ({
        ...current,
        status: 'error',
        progress: null,
        error: getErrorMessage(error, 'Không thể nạp mô hình AI.'),
      }));
    }
  }, [llmState.status, scheduleLLMIdleUnload]);

  const unloadLLM = useCallback(async () => {
    const client = llmClientRef.current;
    if (!client) return;
    clearLLMIdleUnload();
    invalidateLLMGeneration();
    try {
      await client.unload();
      setLLMState((current) => ({ ...current, status: 'not-loaded', progress: null, error: '' }));
    } catch (error) {
      setLLMState((current) => ({
        ...current,
        status: 'error',
        error: getErrorMessage(error, 'Không thể giải phóng mô hình.'),
      }));
    }
  }, [clearLLMIdleUnload, invalidateLLMGeneration]);

  const removeLLM = useCallback(async () => {
    const client = llmClientRef.current;
    if (!client) return;
    clearLLMIdleUnload();
    invalidateLLMGeneration();
    setLLMState((current) => ({ ...current, status: 'removing', error: '', progress: null }));
    try {
      await client.unload();
      await client.removeCache(DEFAULT_LLM_MODEL);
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
      setLLMState((current) => ({
        ...current,
        status: 'error',
        error: getErrorMessage(error, 'Không thể gỡ dữ liệu mô hình.'),
      }));
    }
  }, [clearLLMIdleUnload, invalidateLLMGeneration]);

  const installEmbeddingModel = useCallback(async () => {
    const client = searchClientRef.current;
    if (!client || ['downloading', 'indexing', 'removing'].includes(embeddingState.status)) return;
    setEmbeddingState({ status: 'downloading', progress: null, error: '' });
    try {
      const result = await client.installEmbeddingModel((progress) => {
        setEmbeddingState({
          status: progress.stage === 'index' ? 'indexing' : 'downloading',
          progress,
          error: '',
        });
      });
      setEmbeddingState({
        status: 'ready',
        progress: { stage: 'complete', processed: result.index.processed, total: result.index.total },
        error: '',
      });
    } catch (error) {
      setEmbeddingState({
        status: 'error',
        progress: null,
        error: getErrorMessage(error, 'Không thể cài đặt mô hình embedding.'),
      });
    }
  }, [embeddingState.status, searchClientRef]);

  const removeEmbeddingModel = useCallback(async () => {
    const client = searchClientRef.current;
    if (!client || ['downloading', 'indexing', 'removing'].includes(embeddingState.status)) return;
    setEmbeddingState({ status: 'removing', progress: null, error: '' });
    try {
      await client.removeEmbeddingModel((progress) => {
        setEmbeddingState({ status: 'removing', progress, error: '' });
      });
      setEmbeddingState({ status: 'not-installed', progress: null, error: '' });
    } catch (error) {
      setEmbeddingState({
        status: 'error',
        progress: null,
        error: getErrorMessage(error, 'Không thể gỡ mô hình embedding.'),
      });
    } finally {
      client.dispose();
    }
  }, [embeddingState.status, searchClientRef]);

  return {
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
    loadLLM,
    unloadLLM,
    removeLLM,
    installEmbeddingModel,
    removeEmbeddingModel,
  };
}
