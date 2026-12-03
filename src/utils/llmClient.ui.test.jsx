import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { DEFAULT_LLM_MODEL } from '../llm/modelCatalog.js';
import { createLLMClient } from './llmClient.js';

class MockWorker {
  static instances = [];

  constructor(url, options) {
    this.url = url;
    this.options = options;
    this.listeners = new Map();
    this.messages = [];
    this.terminated = false;
    MockWorker.instances.push(this);
  }

  addEventListener(type, callback) {
    const callbacks = this.listeners.get(type) || [];
    callbacks.push(callback);
    this.listeners.set(type, callbacks);
  }

  postMessage(message) {
    this.messages.push(message);
  }

  emit(type, data) {
    for (const callback of this.listeners.get(type) || []) {
      callback({ data, message: data?.message });
    }
  }

  terminate() {
    this.terminated = true;
  }
}

describe('LLM client worker bridge', () => {
  beforeEach(() => {
    MockWorker.instances = [];
    vi.stubGlobal('Worker', MockWorker);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('correlates model loading responses with the request', async () => {
    const client = createLLMClient();
    const promise = client.load(DEFAULT_LLM_MODEL);
    const worker = MockWorker.instances[0];
    const request = worker.messages[0];

    expect(request.model).toBe(DEFAULT_LLM_MODEL);
    worker.emit('message', {
      requestId: request.requestId,
      type: 'loaded',
      modelId: DEFAULT_LLM_MODEL.id,
      device: 'wasm',
      dtype: 'q4',
    });

    await expect(promise).resolves.toMatchObject({
      type: 'loaded',
      modelId: DEFAULT_LLM_MODEL.id,
      device: 'wasm',
    });
    client.dispose();
  });

  it('forwards streamed tokens and resolves after completion', async () => {
    const onToken = vi.fn();
    const client = createLLMClient();
    const promise = client.generate({ prompt: 'Xin chào' }, { onToken });
    const worker = MockWorker.instances[0];
    const request = worker.messages[0];

    worker.emit('message', {
      requestId: request.requestId,
      type: 'token',
      token: 'Demi',
    });
    worker.emit('message', {
      requestId: request.requestId,
      type: 'complete',
      text: 'Demi',
    });

    expect(onToken).toHaveBeenCalledWith('Demi');
    await expect(promise).resolves.toMatchObject({
      type: 'complete',
      text: 'Demi',
    });
    client.dispose();
  });

  it('forwards runtime fallback events without settling generation early', async () => {
    const onRuntimeChanged = vi.fn();
    const client = createLLMClient();
    const generation = client.generate(
      { prompt: 'test' },
      { onRuntimeChanged }
    );
    const worker = MockWorker.instances[0];
    const requestId = worker.messages[0].requestId;

    worker.emit('message', {
      requestId,
      type: 'runtime-changed',
      device: 'wasm',
      dtype: 'q4',
      reason: 'webgpu-inference-failed',
    });

    expect(onRuntimeChanged).toHaveBeenCalledWith({
      requestId,
      type: 'runtime-changed',
      device: 'wasm',
      dtype: 'q4',
      reason: 'webgpu-inference-failed',
    });

    worker.emit('message', {
      requestId,
      type: 'complete',
      text: 'done',
      device: 'wasm',
      dtype: 'q4',
    });

    await expect(generation).resolves.toMatchObject({
      type: 'complete',
      device: 'wasm',
      dtype: 'q4',
    });
    client.dispose();
  });

  it('terminates the worker after unloading the in-memory model', async () => {
    const client = createLLMClient();
    const promise = client.unload();
    const worker = MockWorker.instances[0];
    const request = worker.messages[0];

    worker.emit('message', {
      requestId: request.requestId,
      type: 'unloaded',
    });

    await expect(promise).resolves.toMatchObject({ type: 'unloaded' });
    expect(worker.terminated).toBe(true);
  });

  it('rejects a request when the worker reports an error', async () => {
    const client = createLLMClient();
    const promise = client.generate({ prompt: 'test' });
    const worker = MockWorker.instances[0];
    const request = worker.messages[0];

    worker.emit('message', {
      requestId: request.requestId,
      type: 'error',
      error: 'Model load failed',
    });

    await expect(promise).rejects.toThrow('Model load failed');
    client.dispose();
  });

  it('cancels the active generation using its original request id', async () => {
    const client = createLLMClient();
    const generation = client.generate({ prompt: 'test' });
    const worker = MockWorker.instances[0];
    const request = worker.messages[0];

    const cancellation = client.stop();

    expect(worker.messages[1]).toEqual({
      requestId: request.requestId,
      type: 'cancel',
    });
    worker.emit('message', {
      requestId: request.requestId,
      type: 'cancelled',
      text: 'partial',
    });

    await expect(generation).resolves.toMatchObject({ type: 'cancelled', text: 'partial' });
    await expect(cancellation).resolves.toMatchObject({ type: 'cancelled' });
  });

  it('sends only one cancellation when stop is called repeatedly', async () => {
    const client = createLLMClient();
    const generation = client.generate({ prompt: 'test' });
    const worker = MockWorker.instances[0];

    const firstStop = client.stop();
    const secondStop = client.stop();

    expect(worker.messages.filter((message) => message.type === 'cancel')).toHaveLength(1);
    worker.emit('message', {
      requestId: worker.messages[0].requestId,
      type: 'cancelled',
      text: '',
    });
    await Promise.all([generation, firstStop, secondStop]);
  });

  it('ignores a token that arrives after the generation terminal event', async () => {
    const onToken = vi.fn();
    const client = createLLMClient();
    const generation = client.generate({ prompt: 'test' }, { onToken });
    const worker = MockWorker.instances[0];
    const requestId = worker.messages[0].requestId;

    worker.emit('message', { requestId, type: 'cancelled', text: '' });
    worker.emit('message', { requestId, type: 'token', token: 'late' });

    await expect(generation).resolves.toMatchObject({ type: 'cancelled' });
    expect(onToken).not.toHaveBeenCalled();
  });

  it('does not send a cancellation for an unknown generation id', async () => {
    const client = createLLMClient();

    await expect(client.cancel(999)).resolves.toBeUndefined();
    expect(MockWorker.instances).toHaveLength(0);
  });

  it('settles an active generation as cancelled when disposed', async () => {
    const client = createLLMClient();
    const generation = client.generate({ prompt: 'test' });
    const worker = MockWorker.instances[0];
    const requestId = worker.messages[0].requestId;

    client.dispose();

    await expect(generation).resolves.toMatchObject({ requestId, type: 'cancelled' });
    expect(worker.terminated).toBe(true);
  });

  it('rejects a generation on worker failure and accepts requests after recreation', async () => {
    const client = createLLMClient();
    const firstGeneration = client.generate({ prompt: 'first' });
    const firstWorker = MockWorker.instances[0];

    firstWorker.emit('error', { message: 'worker crashed' });
    await expect(firstGeneration).rejects.toThrow('worker crashed');

    const nextGeneration = client.generate({ prompt: 'next' });
    const nextWorker = MockWorker.instances[1];
    expect(nextWorker).not.toBe(firstWorker);
    nextWorker.emit('message', {
      requestId: nextWorker.messages[0].requestId,
      type: 'complete',
      text: 'recovered',
    });
    await expect(nextGeneration).resolves.toMatchObject({ text: 'recovered' });
    client.dispose();
  });
});
