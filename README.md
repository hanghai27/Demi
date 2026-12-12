# Demi — Trợ lý AI đa lĩnh vực

Demi là ứng dụng trợ lý AI chạy trực tiếp trong trình duyệt. Ứng dụng kết hợp kho kiến thức cục bộ trên SQLite (OPFS), tìm kiếm lai (từ khóa kết hợp ngữ nghĩa), công cụ học kiến thức từ người dùng (`/learn`), quy trình xuất/nhập JSON có ký xác thực SHA-256 và mô hình ngôn ngữ tùy chọn chạy hoàn toàn trên thiết bị.

> **Nguyên tắc cốt lõi:** ưu tiên dữ liệu cục bộ, không gửi prompt hay dữ liệu cá nhân đến dịch vụ AI đám mây, bảo toàn dữ liệu người dùng bằng transaction nguyên tử và không nạp toàn bộ kho kiến thức lớn vào bộ nhớ giao diện.

## Mục lục

- [Tính năng nổi bật](#tính-năng-nổi-bật)
- [Công nghệ sử dụng](#công-nghệ-sử-dụng)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Kiến trúc và luồng hoạt động](#kiến-trúc-và-luồng-hoạt-động)
- [Kho kiến thức, Xuất/Nhập JSON và Sao lưu](#kho-kiến-thức-xuấtnhập-json-và-sao-lưu)
- [Yêu cầu và cài đặt](#yêu-cầu-và-cài-đặt)
- [Các lệnh phát triển và kiểm thử](#các-lệnh-phát-triển-và-kiểm-thử)
- [Sử dụng Demi](#sử-dụng-demi)
- [Mô hình AI và tìm kiếm ngữ nghĩa](#mô-hình-ai-và-tìm-kiếm-ngữ-nghĩa)
- [Giao diện và khả năng tiếp cận](#giao-diện-và-khả-năng-tiếp-cận)
- [Quyền riêng tư, an toàn và giới hạn](#quyền-riêng-tư-an-toàn-và-giới-hạn)
- [CI/CD, triển khai và quy tắc bảo trì](#cicd-triển-khai-và-quy-tắc-bảo-trì)

---

## Tính năng nổi bật

- **Tra cứu kiến thức lai (Hybrid Retrieval):** Chuẩn hóa Unicode NFC, hỗ trợ tìm kiếm không phân biệt dấu Latin, tách token Unicode, n-gram, đối chiếu alias, cache ứng viên theo `WeakMap`, Levenshtein an toàn vượt 65.535 ký tự (`Uint32Array`), lọc từ khóa quá chung chung tránh khớp giả `score: 1` và xếp hạng kết hợp giữa chỉ mục từ vựng (`offlineEmbedding`, hỗ trợ chọn top khóa theo min-heap) và vector ngữ nghĩa pretrained (có biến `generation` chống race condition khi gỡ mô hình).
- **Dạy kiến thức trực tiếp (`/learn`):** Hỗ trợ thêm nhanh kiến thức qua chat, tự động chuẩn hóa từ khóa (loại trùng không phân biệt hoa/thường, giới hạn 1–30 từ khóa hợp lệ tối đa 120 ký tự mỗi từ khóa), tách riêng `id` đề xuất trùng lặp kèm `targetId` và gộp từ khóa cũ khi tạo đề xuất rà soát, quản lý lịch sử phiên bản và rà soát đề xuất xung đột.
- **Xuất / Nhập `demi-knowledge.json` an toàn:**
  - Tự động phát hiện xung đột nội dung giữa kiến thức mới học và kho hiện có.
  - Hỗ trợ đầy đủ 4 hướng xử lý cho từng mục xung đột: **Thay thế bản ghi cũ** (giữ mã ID cũ, ghi đè nội dung mới và tùy chọn xóa hoàn toàn bản ghi cũ ở cả tệp JSON xuất ra lẫn kho cục bộ), **Giữ riêng thành bản ghi mới**, **Giữ bản ghi cũ**, hoặc **Bỏ qua**.
  - Hiển thị thông báo trạng thái động theo từng nhóm hành động người dùng đang chọn.
  - Tự động ký và kiểm tra tính toàn vẹn bằng **SHA-256** (`checksum`), kèm xác thực metadata xử lý xung đột (`demiResolution`) và ràng buộc trường dữ liệu khi nhập lại.
- **Sao lưu & Gói kiến thức mở rộng:** Hỗ trợ sao lưu/khôi phục toàn bộ dữ liệu dạng JSON hoặc NDJSON có staging, khóa chống bấm đúp, dọn trạng thái xác nhận ngay khi commit xong và rollback nguyên tử; hỗ trợ tạo và cài đặt gói kiến thức kèm kiểm tra manifest, checksum và giấy phép.
- **Mô hình ngôn ngữ trên thiết bị (On-device LLM):** Tích hợp tùy chọn `onnx-community/Qwen2.5-0.5B-Instruct` qua `@huggingface/transformers`, chạy độc lập trong Web Worker với WebGPU (`q4f16`) hoặc WASM (`q4`), hỗ trợ streaming an toàn cặp surrogate UTF-16, giới hạn tổng ngân sách ký tự ngữ cảnh `<reference_data>`, dừng sinh phản hồi và tự động giải phóng bộ nhớ sau 5 phút không hoạt động.
- **Giao diện thích ứng (Responsive):** Hỗ trợ đầy đủ từ màn hình điện thoại nhỏ (320 px) đến máy tính bảng và PC, mặc định chủ đề tối xanh navy với tùy chọn chuyển sang chế độ sáng.

---

## Công nghệ sử dụng

| Thành phần | Công nghệ / Phiên bản |
| --- | --- |
| Giao diện | React `^19.0.1`, Tailwind CSS `^4.3.3`, `lucide-react` |
| Đóng gói & Dev Server | Vite `^8.3.0`, `@vitejs/plugin-react` `^6.1.1` |
| AI & Embedding cục bộ | `@huggingface/transformers` `^4.3.2` (WebGPU / WASM + `coi-serviceworker.js`) |
| Lưu trữ cục bộ | SQLite qua OPFS (`@sqlite.org/sqlite-wasm`, schema v14), Web Workers, `BroadcastChannel` |
| Kiểm thử | Node.js Test Runner (`node --experimental-strip-types --test`), Vitest `^4.0.0`, Testing Library, Playwright Chromium |
| Kiểm tra tĩnh | ESLint `^10.16.0`, TypeScript (`typescript-7` `^7.0.2` `--noEmit`) |

---

## Cấu trúc dự án

```text
.
├── .github/workflows/pipeline.yml
├── crates/demi-core/
│   ├── src/lib.rs
│   ├── usearch_bridge.cpp
│   └── vendor/usearch/
│       ├── LICENSE
│       ├── libusearch_c.so       # Emscripten WebAssembly side module (dylink.0)
│       └── usearch.h             # USearch C API header
├── scripts/
│   ├── benchmark-knowledge.mjs
│   ├── build-knowledge-pack.mjs
│   └── test-browser.mjs
├── src/
│   ├── app/
│   │   ├── App.tsx
│   │   └── index.css
│   ├── bindings/demiWasm.ts      # Rust WASM + USearch dynamic-module bindings
│   ├── core.test.ts
│   ├── data/demi-knowledge.json
│   ├── engines/
│   │   ├── learning/learningEngine.ts
│   │   ├── llm/modelCatalog.ts
│   │   └── retrieval/
│   │       ├── chatbotEngine.ts
│   │       └── embeddingEngine.ts # Offline + pretrained embeddings
│   ├── features/
│   │   ├── chat/ChatComponents.tsx # Chat + learning UI
│   │   ├── chat/chatRuntime.ts    # Chat orchestration + app bootstrap hooks
│   │   └── knowledge/knowledgePack.ts
│   ├── infrastructure/
│   │   ├── backup/knowledgeBackup.ts
│   │   ├── database/
│   │   │   ├── generationIndexing.ts # Generation stores + write barrier
│   │   │   └── knowledgeDatabase.ts
│   │   └── workers/
│   │       ├── knowledgeSearch.worker.ts
│   │       ├── llm.worker.ts
│   │       └── workerClients.ts
│   ├── ui.test.tsx
│   └── utils/
│       ├── chatStorage.ts
│       └── textNormalization.ts
├── benchmark.html
├── .gitignore
├── Cargo.lock
├── Cargo.toml
├── eslint.config.js
├── index.html
├── LICENSE
├── package.json
├── package-lock.json
├── README.md
├── tsconfig.json
└── vite.config.ts
```

---

## Kiến trúc và luồng hoạt động

### 1. Luồng trả lời hội thoại

1. Người dùng nhập câu hỏi hoặc lệnh từ khung chat.
2. Nếu là lệnh `/learn`, `learningEngine.ts` phân tích cú pháp, chuẩn hóa từ khóa và lưu bản ghi vào kho học tập.
3. Với câu hỏi thông thường, Demi tìm kiếm trên kho kiến thức cục bộ trước (qua `knowledgeSearch.worker.ts` và SQLite).
4. Khi tìm thấy kết quả đạt ngưỡng tin cậy, hệ thống trả về câu trả lời trực tiếp kèm nguồn tham chiếu.
5. Nếu câu hỏi mở hoặc kho cục bộ chưa đủ thông tin và người dùng đã nạp mô hình LLM, Demi xây dựng ngữ cảnh an toàn (tách biệt tài liệu tham khảo khỏi chỉ thị hệ thống) và gọi `llm.worker.ts` để sinh phản hồi dạng streaming.
6. **Tách biệt thành phần:** Knowledge Engine và LLM Engine vận hành độc lập; gỡ bỏ mô hình hội thoại không làm ảnh hưởng đến kho kiến thức, chỉ mục tìm kiếm hay embedding.

### 2. Kiến trúc lưu trữ SQLite (Schema v14)

- **Kho dữ liệu theo thế hệ (authoritative):** một file SQLite duy nhất `demi-knowledge.sqlite3` trên OPFS (SAHPool VFS), fallback `:memory:` khi OPFS bị chặn (Incognito). Các bảng chính gồm `knowledge_records`, `knowledge_versions`, `knowledge_reviews`, `knowledge_generations`, `metadata`, `restore_staging`, các bảng chỉ mục đảo (`knowledge_token_lookup`, `knowledge_alias_lookup`, `knowledge_vector_lookup`, `knowledge_pretrained_vector_lookup`) và FTS5 `knowledge_fts` (BM25). Mọi thao tác khôi phục và ghi chép chạy trong transaction `BEGIN IMMEDIATE` nguyên tử với kiểm đếm toàn vẹn trước khi chuyển con trỏ.
- **IndexedDB đã loại bỏ hoàn toàn:** không còn object store, `fake-indexeddb` hay fallback IndexedDB; `localStorage` chỉ giữ dữ liệu phiên chat và các khóa legacy được purge khi bootstrap.
- **Cơ chế hàng rào ghi liên tab (`generationIndexing.ts`)** kết hợp `BroadcastChannel('demi-generation')` giúp đồng bộ revision nguồn, dual-write và chuyển đổi con trỏ nguyên tử.
- **Cờ cutover** `knowledge:generation-cutover-v1` quản lý trạng thái kích hoạt chế độ generation; write barrier đa tab qua `BroadcastChannel('demi-generation')` đồng bộ revision nguồn và chuyển con trỏ nguyên tử. Việc benchmark 1 triệu bản ghi trên Chromium CI vẫn là tiêu chí phát hành.

---

## Kho kiến thức, Xuất/Nhập JSON và Sao lưu

### 1. Chuẩn hóa từ khóa và nhận diện xung đột tập trung

- Toàn bộ quy trình tạo mới, chỉnh sửa, gộp, xuất và khôi phục bản ghi đều dùng chung bộ hàm chuẩn hóa tập trung trong `src/utils/textNormalization.ts`:
  - `normalizeRecordKeywords`: loại bỏ từ khóa trùng lặp không phân biệt hoa/thường theo chuẩn NFC, ưu tiên giữ lại từ khóa mới học, tự động trích xuất hoặc tạo từ khóa dự phòng cho câu hỏi dài/chỉ gồm ký tự đặc biệt và cắt đúng giới hạn **1–30 từ khóa** (mỗi từ khóa ≤ 120 ký tự).
  - `areQuestionsEquivalent`: so sánh câu hỏi chuẩn hóa và xử lý an toàn trường hợp câu hỏi chỉ chứa ký tự đặc biệt (tránh gộp nhầm các chuỗi rỗng sau chuẩn hóa).

### 2. Quy trình Xuất & Nhập `demi-knowledge.json`

1. **Rà soát xung đột trước khi xuất:** Nếu phát hiện câu trả lời mới học trùng chủ đề/câu hỏi với bản ghi có sẵn, giao diện `ExportConflictReview` cho phép chọn cách xử lý cho từng mục:
   - **Thay thế bản ghi cũ bằng câu trả lời đã học:** Giữ nguyên mã ID của bản ghi cũ, ghi đè nội dung mới; khi bật tùy chọn xóa cũ, bản ghi cũ trong kho cục bộ (kho SQLite và `localStorage`) cũng được xóa đồng bộ cùng lúc với tệp JSON xuất ra.
   - **Giữ riêng thành bản ghi mới:** Lưu bản ghi mới độc lập bên cạnh bản ghi cũ.
   - **Giữ bản ghi cũ / Bỏ qua mục này:** Không ghi đè dữ liệu gốc.
   - Khung thông báo trên giao diện tự động cập nhật nội dung tóm tắt chính xác theo các hành động đã chọn.
2. **Ký toàn vẹn SHA-256:** Tệp JSON xuất ra được tính hash SHA-256 trên nội dung chuẩn hóa để phát hiện mọi thay đổi ngoài ý muốn khi nhập lại.
3. **Xác thực khi nhập lại:** Kiểm tra cấu trúc `qaData`, độ dài và tính hợp lệ của `keywords`, tính hợp lệ của `demiResolution` (bao gồm `recordId` không rỗng) và đối chiếu chữ ký SHA-256 trước khi ghi vào kho.

### 3. Sao lưu toàn bộ & Khôi phục

- Sao lưu đầy đủ bao gồm toàn bộ kho kiến thức (`bundled`, `custom`, `learned`, `pack`), lịch sử phiên bản, danh sách đề xuất rà soát và metadata cần thiết.
- Quá trình khôi phục kiểm tra toàn bộ bản ghi qua vùng staging trước khi commit trong một transaction SQLite duy nhất; nếu bước commit gặp lỗi và `localStorage` đã thay đổi, hệ thống tự động khôi phục lại snapshot trước đó.

---

## Yêu cầu và cài đặt

- **Node.js:** phiên bản **22.12 trở lên**.
- **npm:** đi kèm Node.js.
- **Chromium:** chỉ cần cài một lần nếu chạy kiểm thử trình duyệt thật qua Playwright.

Cài đặt phụ thuộc:

```bash
npm ci --legacy-peer-deps
```

Khởi động máy chủ phát triển (mặc định tại `http://localhost:3000`, tự động cấu hình header `COOP`/`COEP` và `coi-serviceworker.js` cho WebGPU/WASM):

```bash
npm run dev
```

Build bản production và xem thử:

```bash
npm run build
npm run preview
```

---

## Các lệnh phát triển và kiểm thử

### Kiểm tra nhanh toàn diện (khuyến nghị trước khi commit/PR)

```bash
npm run check
```

Lệnh trên chạy tuần tự: `npm test` → `npm run lint` → `npm run typecheck` → `npm run clean` → `npm run build`.

### Chạy từng bước độc lập

```bash
npm test            # Chạy 213 unit/integration tests (Node) + 79 UI tests (Vitest)
npm run lint        # Kiểm tra ESLint trên src và scripts
npm run typecheck   # Kiểm tra kiểu TypeScript (typescript-7 --noEmit)
npm run clean       # Xóa thư mục dist
npm run build       # Build bản production và kiểm tra tài nguyên build
```

### Kiểm thử trên trình duyệt Chromium thật (Playwright)

Cài đặt Chromium một lần:

```bash
npx playwright install chromium
```

Các kịch bản kiểm thử trình duyệt thật:

```bash
npm run test:ui:browser         # Kiểm tra responsive từ 320 px đến desktop
npm run test:storage:browser     # Kiểm tra SQLite/OPFS thật, write barrier, restore & rollback
npm run test:embedding:browser  # Kiểm tra embedding pretrained ở cả chế độ online/offline
npm run test:llm:browser        # Kiểm tra suy luận mô hình ngôn ngữ trên trình duyệt thật
npm run check:release           # Chạy npm run check + ui + storage + embedding trên Chromium
```

### Benchmark & Đóng gói tri thức

```bash
npm run benchmark:knowledge         # Benchmark kho kiến thức trên Chromium thật
npm run benchmark:knowledge:series  # Chạy 1 lần warm-up + 3 lần đo (median/p95)
npm run knowledge:pack -- ./knowledge-source.json programming.vi vi programming ./public/knowledge-packs
```

---

## Sử dụng Demi

### Dạy kiến thức qua chat

Cú pháp:

```text
/learn [câu hỏi] | [câu trả lời]
```

Ví dụ:

```text
/learn JavaScript là gì? | JavaScript là ngôn ngữ lập trình dùng để xây dựng ứng dụng web tương tác.
```

> Lưu ý: Kiến thức dạy cho Demi được lưu cục bộ trong trình duyệt hiện tại. Hãy xuất tệp `demi-knowledge.json` hoặc sao lưu định kỳ trước khi xóa dữ liệu trình duyệt hoặc chuyển thiết bị.

### Quản lý học tập (Learning Manager)

Trong cửa sổ **Học tập**, người dùng có thể:
- Tìm kiếm, chỉnh sửa hoặc xóa các kiến thức đã dạy.
- Xem lịch sử phiên bản và rà soát các đề xuất thay đổi.
- Xuất tệp `demi-knowledge.json` (kèm giao diện xử lý xung đột trực quan), nhập tệp kiến thức JSON, hoặc sao lưu/khôi phục toàn bộ kho dữ liệu.
- Tải, kiểm tra trạng thái hoặc gỡ bỏ mô hình ngôn ngữ cục bộ.

---

## Mô hình AI và tìm kiếm ngữ nghĩa

Demi tách biệt hoàn toàn giữa hai mô hình:

1. **Mô hình hội thoại:** `onnx-community/Qwen2.5-0.5B-Instruct` (giấy phép Apache-2.0 cho mô hình gốc), chạy trong `llm.worker.ts`, ưu tiên WebGPU (`q4f16`) và tự động lùi về WASM (`q4`). Mô hình chỉ tải khi người dùng yêu cầu và tự giải phóng khỏi bộ nhớ nếu rảnh 5 phút.
2. **Mô hình tìm kiếm ngữ nghĩa:** `onnx-community/granite-embedding-97m-multilingual-r2-ONNX` (`q8`, 384 chiều, WASM), trích xuất vector đa ngôn ngữ phục vụ tìm kiếm lai; khi chưa có cache hoặc thiết bị ngoại tuyến hoàn toàn, hệ thống vẫn hoạt động bình thường nhờ chỉ mục từ vựng và vector ngoại tuyến.

---

## Giao diện và khả năng tiếp cận

- **Thích ứng đa màn hình:**
  - **Điện thoại (≥ 320 px):** thanh chủ đề mở dạng ngăn trượt, hỗ trợ phím `Escape`, giữ focus trong hộp thoại và trả focus về nút mở khi đóng; không phát sinh cuộn ngang.
  - **Máy tính bảng & PC:** bố cục nhiều cột với vùng cuộn độc lập cho danh sách hội thoại, nội dung chat và Learning Manager.
- **Chủ đề & trợ năng:** Mặc định giao diện tối xanh navy, hỗ trợ chuyển đổi sáng/tối lưu qua khóa `demi_theme`, tôn trọng `prefers-reduced-motion` và giữ vòng focus bàn phím rõ nét.

---

## Quyền riêng tư, an toàn và giới hạn

- Dữ liệu hội thoại và kiến thức lưu cục bộ trên thiết bị người dùng; không gửi prompt lên máy chủ AI bên ngoài trong kiến trúc hiện tại.
- Nội dung truy xuất từ kho kiến thức được bọc tách biệt làm dữ liệu tham khảo (`<reference_data>`), không thực thi như chỉ thị hệ thống của mô hình.
- Tài nguyên ONNX/embedding có thể cần kết nối mạng ở lần tải đầu tiên và phụ thuộc dung lượng cache trình duyệt cấp phép.
- Mô hình kích thước nhỏ (0.5B) chạy cục bộ có giới hạn về tốc độ và độ sâu suy luận so với các hệ thống đám mây lớn; người dùng cần tự kiểm chứng các thông tin quan trọng.

---

## CI/CD, triển khai và quy tắc bảo trì

### GitHub Actions

- **`.github/workflows/pipeline.yml`** (workflow duy nhất "Demi CI and browser benchmark"):
  - `hybrid-validation` trên nhánh `development` và PR vào `development`: lint, unit/UI tests, typecheck, build.
  - `validate-pull-request` cho PR vào `main` và `validate-release-branch` cho nhánh `release/**`: chạy `npm run check` đầy đủ.
  - `browser-responsive-smoke` và `browser-knowledge-benchmark`: kiểm thử Chromium thật (responsive UI, SQLite storage, embedding); benchmark 1 triệu bản ghi chạy qua `workflow_dispatch` với input `records`.
  - `build-pages` + `deploy-pages`: build WASM (`wasm-pack` + Emscripten SDK) và triển khai tự động lên **GitHub Pages** trên nhánh `main`.

### Trạng thái xác minh hiện tại & Quy tắc bảo trì

- **Kết quả kiểm tra cục bộ mới nhất:** `npm test` (**190** Node tests + **79** Vitest UI tests đạt), `npm run lint` (0 lỗi, 0 cảnh báo), `npm run typecheck` (0 lỗi), `npm run build` (thành công).
- **Cờ storage mặc định:** `knowledge:generation-cutover-v1` quản lý trạng thái kích hoạt generation stores; benchmark 1 triệu bản ghi trên Chromium CI vẫn là tiêu chí phát hành.
- **Quy tắc tài liệu & đóng góp:**
  1. Giữ `README.md` là tài liệu Markdown duy nhất của dự án.
  2. Giữ ranh giới rõ ràng giữa `app`, `features`, `engines`, `infrastructure` và `utils`.
  3. Bổ sung regression test cho mỗi lỗi được sửa hoặc tính năng thay đổi logic lưu trữ/tìm kiếm.
  4. Chạy `npm run check` (và các bài test Chromium liên quan nếu thay đổi UI/storage/embedding) trước khi gửi PR.

---

Phát hành theo giấy phép **Apache License 2.0** (chi tiết xem tệp `LICENSE`).

## Trạng thái migration TypeScript + Rust/WASM (development)

Nhánh `development` đã hoàn tất migration toàn bộ mã nguồn sang **TypeScript** (`.ts`/`.tsx`, **0 `any`**) chạy trực tiếp qua Node.js `--experimental-strip-types`; các module bootstrap/backup cũ (`runtimeHooks.js`, `backupService.js`, `repositories.js`) đã được hợp nhất vào `chatRuntime.ts`, `knowledgeBackup.ts` và `knowledgeDatabase.ts`. React + TypeScript là giao diện chính. Rust được đóng gói trong crate `demi-core` (manifest tại `Cargo.toml`), cung cấp chuẩn hóa Unicode, xác thực và lexical ranking qua `wasm-bindgen`. Đây là lõi xử lý văn bản, không phải neural embedding.

### USearch HNSW đã được nối vào luồng tìm kiếm trình duyệt

- Header C API và Emscripten side module do dự án cung cấp được lưu tại `crates/demi-core/vendor/usearch/`; `.so` ở đây là WebAssembly side module có section `dylink.0`, không phải Linux ELF.
- `usearch_bridge.cpp` tạo Emscripten main module và liên kết động side module bằng `loadDynamicLibrary`.
- Khi xây dựng pretrained embedding index, worker đưa vector pretrained 384 chiều vào USearch HNSW, dùng cosine distance và quantization INT8. Ánh xạ khóa HNSW sang `{ source, id }` được giữ trong worker.
- Truy vấn ANN được kết hợp với posting index trong SQLite; kết quả ANN được đối chiếu lại với bản ghi hiện hành trước khi trả về. Nếu WASM/USearch lỗi hoặc không khả dụng, hệ thống vẫn dùng posting index làm fallback.
- Chromium smoke test đã kiểm tra nạp side module, thêm vector, tìm kiếm nearest-neighbor, serialize/restore checkpoint và xóa vector.

### Engine ports sang Rust/WASM (development)

Các engine thuần tính toán đã được port sang `demi-core` và expose qua wasm-bindgen; TypeScript giữ nguyên implementation làm fallback an toàn (`installWasmEngines` trong `src/bindings/demiWasm.ts` nối module vào cả main thread lẫn `knowledgeSearch.worker.ts`):

- `src/utils/textNormalization.ts`: `extractKeywords`, `normalizeRecordKeywords`, `areQuestionsEquivalent`, `computeTextDiff` (LCS dynamic program).
- `src/engines/retrieval/chatbotEngine.ts`: `calculateLevenshtein`, `calculateSimilarity`, `calculateCharacterSimilarity`, `extractCharacterNgrams`, `findBestAnswer` (trả `entryIndex` ánh xạ lại bản ghi gốc).
- `src/engines/retrieval/embeddingEngine.ts`: `embedTextOffline` (feature hashing FNV-1a — không phải neural embedding), `cosineSimilarity`, `selectTopVectorKeys`, `getOfflineVectorKeys`, `quantizePretrainedEmbedding`, `pretrainedEmbeddingKeys`, `cosineQuantizedEmbedding`.
- `src/engines/learning/learningEngine.ts`: `parseLearnCommandPayload`, `findNearDuplicateKnowledge`, `learnFromCommand` (ID/timestamp vẫn sinh phía TypeScript rồi inject vào Rust).

Build lại WASM sau khi sửa Rust:

```bash
wasm-pack build --target web --out-dir public/wasm --out-name demi_wasm
```

Các differential parity tests so sánh từng hàm Rust/WASM với implementation TypeScript trên bộ dữ liệu đa ngôn ngữ nằm trong `src/core.test.ts` (mục "WASM parity tests"); `cargo test` chạy unit tests native của crate.

### Việc còn phải hoàn thiện

1. ~~Differential tests đầy đủ giữa Rust/WASM và TypeScript~~ (đã có parity tests trong `src/core.test.ts` cho các engine đã port; mở rộng khi port thêm module).
2. Đồng bộ HNSW với các bản ghi thêm/sửa/xóa sau lần rebuild; hiện tại posting index vẫn bảo đảm fallback và các kết quả ANN được xác minh lại với kho SQLite.
3. Lưu checkpoint USearch và ánh xạ ID một cách an toàn trong SQLite, hoặc tự warm-up HNSW từ pretrained vectors đã lưu. Hiện cache HNSW nằm trong worker memory; sau khi worker khởi động lại, truy vấn dùng posting fallback cho tới khi HNSW được rebuild.
4. Hoàn thiện streaming backup/restore, checksum, staging, rollback và phục hồi sau quota/transaction/tab interruption.
5. Chạy benchmark Chromium thật với 1 triệu bản ghi; đo RAM, tốc độ ghi/đọc/tìm kiếm, recall@k và latency. Không dùng chế độ `:memory:` làm bằng chứng hiệu năng lưu trữ trình duyệt.
6. Chỉ bật generation cutover hoặc loại bỏ compatibility path sau khi parity, benchmark và recovery tests đạt.

### Giới hạn và tiêu chí phát hành

- Không mô tả feature hashing hoặc lexical overlap là neural embedding.
- USearch HNSW hiện là tầng ANN cho pretrained vectors; nó không tự tạo embedding.
- Không xem checkpoint smoke test là bằng chứng checkpoint đã được lưu bền vững trong SQLite.
- CI thành công ở commit trước không thay thế việc xác minh lại HEAD hiện tại.
- `development` vẫn là nhánh làm việc, chưa phải bản phát hành production.

## USearch WASM side module

USearch is vendored under `crates/demi-core/vendor/usearch/`:
- `usearch.h`: C API header paired with the supplied Emscripten side module.
- `libusearch_c.so`: WebAssembly dynamic side module (Emscripten `dylink.0`), not a Linux ELF shared object.

The browser build creates a small Emscripten main module for Demi's C bridge, then loads `libusearch_c.so` with `loadDynamicLibrary`. The CI browser smoke test exercises vector insertion, HNSW search, checkpoint save/restore, deletion, and reports the library version. The vendored USearch files are distributed under Apache-2.0; see the repository root `LICENSE` and upstream project at https://github.com/unum-cloud/USearch.

