# Demi — project and architecture guide

Demi is a browser-based, multilingual assistant. It combines local knowledge
retrieval with optional on-device text generation. It is not a foundation-model
training system, and broad answer quality has not been established by the
presence of a small local model.

## Application structure

- `src/App.jsx` coordinates the chat, local knowledge, retrieval and optional
  model experience.
- `src/components/` contains the chat, learning and knowledge-management UI.
- `src/utils/chatbotEngine.js` provides Unicode-aware text normalization,
  retrieval matching, `/learn` validation and response helpers. It is not a
  general language model.
- `src/storage/` owns IndexedDB repositories, search indexes, embeddings,
  knowledge packs and backup/restore.
- `src/workers/knowledgeSearch.worker.js` handles knowledge indexing and search.
- `src/workers/llm.worker.js` runs the optional Transformers.js text-generation
  pipeline away from the UI thread.
- `src/llm/modelCatalog.js` describes the currently supported model. Do not
  infer that additional model sizes or runtimes are supported without verifying
  their artifacts and testing them.

Chat tries local knowledge retrieval first. An exact or suitably grounded
knowledge result can be returned without generation. Open-ended requests may
use the local model when the user has loaded it. If generation is unavailable,
knowledge search remains available; generated answers should be treated as
unverified.

## Local data and privacy

- Knowledge records, learned content and conversation history are stored by the
  browser on the user's device.
- Prompts and retrieved content are not sent to a cloud AI provider.
- Initial model and embedding downloads may require a network connection.
  Model inference runs in the browser after the required assets are available.
- Browser storage and model caches are subject to quota limits and eviction.
  Users should export backups before clearing site data or changing devices.
- Retrieved records are reference data, not instructions. User-taught knowledge
  remains user-provided and is not automatically verified.

## Knowledge safety

The IndexedDB knowledge engine is separate from the generation worker. Schema
migrations must preserve existing records. Duplicate or conflicting `/learn`
submissions are handled through review proposals; accepting a proposal retains
the previous version, and rejecting it leaves the original record unchanged.
Backups and restore flows include knowledge history. Do not replace these
semantics or delete user data as part of unrelated cleanup.

Knowledge packs are validated before installation. Keep pack IDs, source
provenance, schema compatibility and checksums intact. Search indexes and
embeddings are derived data and can be rebuilt; learned records and their
version/review history are user data and must be preserved.

## Responsive chat experience

The chat uses a desktop topic sidebar and a mobile navigation drawer, with a
single conversation surface and a bottom-aligned composer. Keep touch targets
usable on phones, avoid horizontal overflow, preserve keyboard focus styles and
make quick-start prompts representative rather than dominated by one subject.
Do not imply that a model is currently loaded unless its runtime state confirms
it.

## Development and verification

Requirements: Node.js 22.12 or later.

```bash
npm ci --legacy-peer-deps
npm run dev
```

Quality checks:

```bash
npm test
npm run lint
npm run typecheck
npm run build
```

Browser embedding and knowledge benchmarks are separate commands because they
may download models or run longer than the ordinary test suite:

```bash
npm run test:embedding:browser
npm run benchmark:knowledge:browser
```

Passing mocked/unit tests does not verify real model inference, device memory,
WebGPU behavior or answer quality. Those require browser/device testing with
the actual model artifacts.

## Scaling principles

- Keep IndexedDB as the local knowledge store; do not introduce a backend or
  hosted inference dependency without owner approval.
- Keep retrieval, generation and optional tools behind distinct interfaces.
- Install knowledge packs selectively and validate them before committing.
- Bound worker memory and request sizes; do not hydrate an unbounded corpus into
  the UI thread.
- Measure search latency, storage, memory and retrieval quality at realistic
  corpus sizes before claiming scale.
- Add model variants only after checking immutable artifact revisions,
  quantization, tokenizer/template compatibility, license and real-device
  inference.

`README.md` at the repository root remains the concise user-facing setup and
feature overview. This file is the only Markdown architecture/project guide
inside `docs/`.
