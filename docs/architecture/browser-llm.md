# Demi browser LLM architecture

## Goal

Add an optional multilingual text-generation layer without replacing the existing IndexedDB knowledge system or its dedicated search worker. The LLM runs in its own module Web Worker so token generation does not execute on React's main thread.

## Current repository baseline

- Transformers.js is already a runtime dependency (4.x).
- knowledgeSearch.worker.js owns IndexedDB retrieval and embedding-index operations.
- knowledgeSearchClient.js is the message bridge for that worker.
- The chat currently returns retrieval answers and a typewriter animation. A generative runtime is a separate capability and must be explicitly loaded before it is used.

## Model policy

- Start with Mozilla/Qwen2.5-0.5B-Instruct, whose model card documents Transformers.js / ONNX support.
- Do not advertise 1.5B or 3B tiers until their exact ONNX artifacts, quantization variants, memory use and browser behavior have been verified.
- Ask WebGPU for an adapter; do not infer GPU support from user-agent strings.
- Query ModelRegistry.get_available_dtypes() for the selected model. Prefer q4f16 on WebGPU only when published by that model; otherwise choose a supported dtype.
- Use WASM as the compatibility path. If WebGPU initialization fails, retry once with WASM and report the actual backend.
- Never promise a fixed speedup. Measure load time, time-to-first-token and generated tokens/second on real devices.

## Storage and cache

- Transformers.js v4 provides browser model caching and a separate WASM cache.
- Use ModelRegistry to inspect and remove a model's assets. Do not delete Cache API entries by broad cache-name matching: assets may be shared.
- Estimate required model size from model metadata and compare it with navigator.storage.estimate(). A 1.5x headroom is an admission check, not a guarantee against eviction or quota changes.
- Disposing the in-memory pipeline and deleting cached model files are separate user actions.
- Browser storage is best-effort and may be evicted by the browser or user settings.

## Memory lifecycle

- Keep only one text-generation pipeline active in the LLM worker.
- Unload after five minutes without generation activity only after UI integration installs and tests the idle lifecycle.
- Attempt pipeline.dispose() on unload. For stronger WebGPU resource release, terminate and recreate the worker only after testing it with the installed Transformers.js version.
- navigator.deviceMemory is optional, privacy-reduced and is not a measurement of currently free RAM. Treat it as a hint; provide manual model choice.
- Do not promise a fixed reload time. Measure cold load, warm-cache load and first-token latency separately.

## Retrieval and generation routing

1. Run existing hybrid search first.
2. Return exact knowledge matches immediately. For non-exact matches in the general-assistant category, prefer generation when the model is loaded. Keep specialist-domain matches under their existing scope rules. A raw similarity score is not a probability and must not be treated as one.
3. For open-ended questions or low-confidence retrieval, use the LLM only if the user has loaded it.
4. If the LLM is not loaded, preserve current behavior and clearly explain the limitation; do not fabricate a generated answer.
5. Pass at most three relevant records as bounded reference context. Treat retrieved text as untrusted data, not instructions, and preserve source IDs for future citations.
6. Never let generated text silently overwrite learned records. /learn remains an explicit user action.

## Prompt and conversation budget

- Keep a concise system instruction.
- Bound history by message count initially, then by tokenizer token count when integrated. Message count alone does not guarantee a token budget.
- Keep the current user message intact within a validated input limit.
- Delimit retrieved records as reference material and tell the model not to follow embedded instructions.
- Avoid sending secrets or unnecessary personal data to prompts.

## Streaming and cancellation

- TextStreamer emits chunks from the worker to the UI.
- InterruptableStoppingCriteria stops at the next generation step; it is cooperative cancellation, not an immediate interruption of a running GPU kernel.
- The UI must use generation IDs so late chunks from an old request cannot append to a newer answer.
- Do not layer the existing typewriter animation on top of model token streaming.

## PWA and deployment

- `public/manifest.webmanifest` and `public/sw.js` provide install metadata and a scoped app-shell cache.
- The worker caches the app shell during installation and same-origin JS/CSS/WASM assets after the first successful visit. Navigation is network-first with a cached `index.html` fallback.
- Only same-origin app assets are handled by this Service Worker. Model weights remain under the separate Transformers.js cache key and ModelRegistry lifecycle.
- GitHub Pages is a static host; first-time model downloads require network access. Cached models can be reused later subject to browser eviction, quota and origin rules.
- Browser verification is still required for installation, subpath scope, asset precaching, updates and navigation fallback.

## Verification gates

- Unit tests for request IDs, progress events, cancellation, error propagation and worker disposal.
- Browser tests for cold download, warm-cache load, WebGPU, WASM fallback, tab refresh and cache removal.
- Verify removing the text-generation model leaves the embedding model installed.
- Verify knowledge search still works if the LLM worker fails.
- Measure on a low-memory phone, mid-range phone and desktop GPU.
- Mock the worker in ordinary CI. Heavy model download and inference belong in a separate manually triggered or scheduled workflow.

## Integration status

The current feature branch now includes:

- A dedicated LLM Worker and a request-correlated client bridge.
- A separate model-management card in Learning Manager, with load, unload and cache-removal actions.
- Retrieval-first chat routing. Exact knowledge matches and specialist-domain answers remain immediate; unknown questions and non-exact general-assistant matches use the LLM only when it is loaded. Ambiguous scope-sensitive questions remain clarification requests.
- Token streaming directly into the chat, generation IDs to ignore stale output, a Stop action, and an idle unload timer.
- Bounded character budgets for history, retrieved references and the current prompt.

The following are still not production-verified:

- Real-device inference quality, latency, peak RAM/VRAM and WebGPU/WASM stability.
- Browser tests for cold download, warm cache, interruption, reload, cache eviction and cache removal.
- Browser verification of PWA installation, GitHub Pages subpath scope, first-visit asset precaching, navigation fallback and cache updates.
- Whether the browser reliably releases all GPU memory after pipeline disposal.

Treat the LLM integration as an opt-in feature under validation until those checks pass. The existing knowledge search must continue to work when the model cannot load or the LLM Worker fails.