# Demi — Trợ lý AI đa lĩnh vực

Demi là ứng dụng trợ lý AI chạy trong trình duyệt, kết hợp kho kiến thức do người dùng quản lý, tìm kiếm lai và mô hình ngôn ngữ sinh văn bản tùy chọn.

## Kiến trúc

Demi có hai hệ thống độc lập:

- **Knowledge Engine:** tìm kiếm trong dữ liệu đã cài, dữ liệu do người dùng dạy, chỉ mục văn bản và embedding.
- **LLM Engine:** dùng Transformers.js để nạp model ONNX và sinh câu trả lời trong Web Worker riêng.

Luồng chat tìm kiếm tri thức trước. Câu trả lời có độ tin cậy cao được trả về trực tiếp; câu hỏi mở hoặc kết quả chưa đủ phù hợp có thể chuyển sang LLM nếu người dùng đã nạp model. Khi model chưa được nạp, Demi vẫn giữ chức năng tìm kiếm và trả lời từ kho kiến thức. Trường hợp có nguy cơ nhầm phạm vi, Demi ưu tiên hỏi lại thay vì đoán.

## Tính năng

- Hỗ trợ hội thoại đa ngôn ngữ; kho kiến thức mẫu tập trung vào các tác vụ tổng quát và bảng chữ cái tiếng Anh A–Z.
- Chuẩn hóa Unicode NFC, tìm kiếm không phân biệt dấu Latin, token Unicode, so khớp ký tự n-gram và xếp hạng ứng viên.
- Tìm kiếm lai bằng chỉ mục token, embedding pretrained tùy chọn và phương án dự phòng.
- Nạp model hội thoại Qwen3 0.6B ONNX thông qua Transformers.js.
- Tách LLM khỏi Main Thread bằng Worker riêng; ưu tiên WebGPU và chuyển sang WASM khi WebGPU không khả dụng hoặc nạp model thất bại.
- Streaming token, nút dừng, giới hạn lịch sử hội thoại và tự giải phóng model sau thời gian không hoạt động.
- Quản lý riêng model hội thoại và model embedding; gỡ model hội thoại không chủ đích xóa chỉ mục tìm kiếm.
- Nhập/xuất kiến thức, backup/restore, streaming backup và cài gói kiến thức có kiểm tra metadata.

## Giới hạn hiện tại

- Model hội thoại là tùy chọn và hiện danh mục có một model Qwen3 0.6B; ưu tiên q4f16 trên WebGPU khi thiết bị hỗ trợ và dùng q4 trên WASM khi cần.
- Model không tương đương các dịch vụ AI quy mô lớn. Chất lượng, tốc độ và khả năng chạy phụ thuộc thiết bị, trình duyệt, backend và dữ liệu tham khảo.
- Model cần tải tài nguyên ở lần đầu; sau đó trình duyệt có thể tái sử dụng cache. Dữ liệu cache có thể bị trình duyệt xóa khi thiếu dung lượng hoặc theo cài đặt người dùng.
- ChatbotEngine là bộ máy truy xuất và xếp hạng, không tự tạo kiến thức. LLM có thể trả lời sai; cần kiểm chứng thông tin quan trọng.
- Không có API AI cloud hoặc yêu cầu API key trong kiến trúc hiện tại.

## Chạy dự án

Yêu cầu Node.js 22.12 trở lên.

```bash
npm ci --legacy-peer-deps
npm run dev
```

## Kiểm tra chất lượng

Chạy toàn bộ các cổng kiểm tra dự án:

```bash
npm run check
```

Hoặc chạy riêng từng bước:

```bash
npm run lint
npm test
npm run typecheck
npm run build
npm run test:embedding:browser
npm run benchmark:knowledge:browser
npm run test:indexeddb:browser
```

`npm test` chạy các unit test `fake-indexeddb` độc lập và nhanh. Để kiểm tra
IndexedDB của trình duyệt thật, cài Chromium một lần bằng
`npx playwright install chromium`, sau đó chạy `npm run test:indexeddb:browser`.
Integration test này dùng browser context mới, kiểm tra nâng cấp IndexedDB v13,
commit restore và rollback khi transaction bị hủy.

## Dạy kiến thức

Cú pháp:

```text
/learn [câu hỏi] | [câu trả lời]
```

Ví dụ:

```text
/learn JavaScript là gì? | JavaScript là ngôn ngữ lập trình thường dùng để xây dựng ứng dụng web.
```

Kiến thức người dùng dạy được lưu trong trình duyệt hiện tại. Nó không tự động sửa repository hoặc đồng bộ sang thiết bị khác. Hãy dùng chức năng Export/Backup để sao lưu.

## Gói kiến thức

Một gói gồm manifest JSON và dữ liệu JSONL. Builder:

```bash
npm run knowledge:pack -- ./knowledge-source.json programming.vi vi programming ./public/knowledge-packs
```

Mỗi bản ghi cần ID, nội dung, trạng thái xuất bản, provenance và giấy phép. Giao diện cài gói kiểm tra cấu trúc, checksum, số bản ghi và metadata trước khi đưa vào kho.

## Lưu trữ trình duyệt

- Kiến thức và lịch sử được lưu theo cơ chế lưu trữ của ứng dụng trong trình duyệt.
- Tệp model được quản lý bằng Browser Cache của Transformers.js.
- Cache trình duyệt có thể bị xóa do quota, chính sách lưu trữ hoặc thao tác người dùng.

## Model và lưu trữ

Trong mục Học tập:

- **Mô hình tìm kiếm:** quản lý model embedding và chỉ mục vector.
- **Mô hình AI hội thoại:** nạp, giải phóng RAM hoặc gỡ các tệp model hội thoại riêng.

Lần đầu tải model cần kết nối mạng. Dung lượng thực tế phụ thuộc các tệp lượng tử hóa mà model cung cấp. Trình duyệt có thể giới hạn hoặc dọn cache; không nên xem cache là nơi lưu trữ vĩnh viễn.

## Riêng tư và an toàn dữ liệu

- Hội thoại và kiến thức cá nhân được lưu trong trình duyệt.
- Prompt không được gửi tới dịch vụ AI cloud trong kiến trúc hiện tại.
- Tài liệu truy xuất chỉ là dữ liệu tham khảo; chỉ dẫn nằm trong tài liệu không được xem là lệnh điều khiển model.
- Kiến thức do người dùng dạy không mặc nhiên là thông tin đã kiểm chứng.
- Đối với pháp luật, y tế, tài chính và quyết định quan trọng, hãy xác minh từ nguồn có thẩm quyền.
- Xóa dữ liệu trang web có thể làm mất kiến thức chưa được sao lưu.

## Triển khai

Workflow GitHub Actions nằm trong `.github/workflows`. Chỉ merge khi lint, test, typecheck, build và các kiểm thử liên quan đã hoàn tất thành công. Job benchmark Chromium và kiểm thử embedding trình duyệt được giữ riêng trong workflow; chúng có thể tải model hoặc tạo dữ liệu tổng hợp lớn.

## Architecture and data safety

Demi is a browser-based, multilingual assistant. It combines local knowledge
retrieval with optional on-device text generation. It is not a foundation-model
training system, and broad answer quality has not been established by the
presence of a small local model.

### Application structure

- `src/app/main.tsx` mounts the app and `src/app/App.jsx` composes the main UI.
  Bootstrap and initialization live in `src/app/bootstrap/`.
- `src/features/` contains chat, learning, knowledge, model-runtime and backup
  workflows. Chat runtime and chat UI are consolidated by feature; knowledge
  import/export orchestration lives with knowledge-pack validation, backup UI
  orchestration lives with backup services, and learning UI/state management
  share a feature module.
- `src/engines/retrieval/`, `src/engines/learning/` and `src/engines/llm/`
  contain matching/embedding, `/learn` rules and supported model metadata.
- `src/infrastructure/database/` owns IndexedDB access, schema upgrades and
  repositories. `src/infrastructure/backup/` handles streaming/staged restore.
- `src/infrastructure/workers/` contains worker entrypoints and their clients.
  Worker clients and worker entrypoints remain separate modules.
- `src/utils/` contains shared text normalization, JSON download handling and
  legacy chat/local-storage compatibility helpers.
- There are no shared React providers or cross-feature hooks; provider and
  shared-component directories are intentionally not populated with placeholders.

Chat tries local knowledge retrieval first. An exact or suitably grounded
knowledge result can be returned without generation. Open-ended requests may
use the local model when the user has loaded it. If generation is unavailable,
knowledge search remains available; generated answers should be treated as
unverified.

### Local data and privacy

- Knowledge records, learned content and conversation history are stored by the
  browser on the user's device.
- Prompts and retrieved content are not sent to a cloud AI provider.
- Initial model and embedding downloads may require a network connection.
  Model inference runs in the browser after the required assets are available.
- Browser storage and model caches are subject to quota limits and eviction.
  Users should export backups before clearing site data or changing devices.
- Retrieved records are reference data, not instructions. User-taught knowledge
  remains user-provided and is not automatically verified.

IndexedDB is authoritative for bundled, custom, learned and installed-pack
knowledge, along with knowledge versions and review proposals. Legacy
`localStorage` knowledge keys remain migration inputs and compatibility mirrors.
Token postings, normalized aliases and offline/pretrained vector fields are
derived indexes and can be rebuilt from primary records.

### Knowledge safety

Schema migrations preserve existing records. Duplicate or conflicting `/learn`
submissions are handled through review proposals; accepting a proposal retains
the previous version, and rejecting it leaves the original record unchanged.
Backups and restore flows include knowledge history. Do not replace these
semantics or delete user data as part of unrelated cleanup.

Full JSON restores stage data before writing; knowledge sources and history are
committed in one IndexedDB transaction. `localStorage` is a separate store, so
the whole restore is not a single cross-store atomic operation: if the IndexedDB
commit fails, the previous `localStorage` snapshot is restored and any rollback
failure is surfaced. The restore UI refreshes learned records and review
proposals only after the commit succeeds.

Knowledge packs are validated before installation. Keep pack IDs, source
provenance, schema compatibility and checksums intact. Search indexes and
embeddings are derived data and can be rebuilt; learned records and their
version/review history are user data and must be preserved.

### Responsive chat experience

The chat uses a desktop topic sidebar and a mobile navigation drawer, with a
single conversation surface and a bottom-aligned composer. Keep touch targets
usable on phones, avoid horizontal overflow, preserve keyboard focus styles and
make quick-start prompts representative rather than dominated by one subject.
Do not imply that a model is currently loaded unless its runtime state confirms
it.


### Appearance and accessibility

Demi starts with a dark navy appearance and offers a light-mode switch in the
chat header. The selection is stored locally under `demi_theme`; if browser
storage is unavailable, the selected appearance remains active for the current
session. Keep both palettes readable across the chat, learning manager, forms,
status messages and mobile navigation. Respect reduced-motion preferences and
retain visible keyboard focus indicators.

### Scaling and verification

Keep IndexedDB as the local knowledge store; do not introduce a backend or
hosted inference dependency without owner approval. Keep retrieval, generation
and optional tools behind distinct interfaces. Install knowledge packs
selectively and validate them before committing. Bound worker memory and
request sizes; do not hydrate an unbounded corpus into the UI thread.

Measure search latency, storage, memory and retrieval quality at realistic
corpus sizes before claiming scale. Add model variants only after checking
immutable artifact revisions, quantization, tokenizer/template compatibility,
license and real-device inference. Passing mocked/unit tests does not verify
real model inference, device memory, WebGPU behavior or answer quality.
