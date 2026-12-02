import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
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
    const promise = client.load('test/model');
    const worker = MockWorker.instances[0];
    const request = worker.messages[0];

    worker.emit('message', {
      requestId: request.requestId,
      type: 'loaded',
      modelId: 'test/model',
      device: 'wasm',
      dtype: 'q4',
    });

    await expect(promise).resolves.toMatchObject({
      type: 'loaded',
      modelId: 'test/model',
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
});
