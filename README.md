# Demi — Trợ lý AI cục bộ chạy trên trình duyệt

Demi là trợ lý AI đa lĩnh vực hoạt động hoàn toàn trên trình duyệt (**local-first**, sẵn sàng ngoại tuyến). Ứng dụng kết hợp giao diện React 19 + TypeScript (strict), lưu trữ bền vững bằng SQLite OPFS, suy luận mô hình AI ngay trên thiết bị qua WebGPU/WASM và lõi tìm kiếm/xử lý tiếng Việt bằng Rust/WebAssembly (có sẵn bản dự phòng TypeScript khi chưa biên dịch WASM).

---

## Mục lục

- [Tổng quan kiến trúc](#tổng-quan-kiến-trúc)
- [Mô hình AI & Tìm kiếm lai](#mô-hình-ai--tìm-kiếm-lai)
- [Lưu trữ SQLite OPFS & chỉ mục DEMF v2](#lưu-trữ-sqlite-opfs--chỉ-mục-demf-v2)
- [Cơ chế trả lời 3 tầng](#cơ-chế-trả-lời-3-tầng)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Yêu cầu & Cài đặt](#yêu-cầu--cài-đặt)
- [Kiểm thử, Đóng gói & Benchmark](#kiểm-thử-đóng-gói--benchmark)
- [Giấy phép](#giấy-phép)

---

## Tổng quan kiến trúc

| Thành phần | Vai trò chính |
| --- | --- |
| **Giao diện & điều phối (`src/`)** | React 19, Tailwind CSS v4, TypeScript `^7.1.2` (strict), Vite `^8.4.6`. Tách biệt tác vụ nặng sang hai Web Worker (`knowledgeSearch.worker.ts` và `llm.worker.ts`). |
| **Lõi Rust/WASM (`crates/demi-core`)** | Biên dịch sang `public/wasm/demi_wasm_bg.wasm` qua `scripts/build-wasm.ts`. Đảm nhiệm chỉ mục phẳng DEMF v2, tìm kiếm HNSW cosine (`hnsw 0.11.0`) cho vector 128D và 384D, Hybrid Search + Global BM25, xử lý tiếng Việt, phân tầng độ tin cậy, đối soát sao lưu (SHA-256, ngưỡng ngữ nghĩa `0.78`) và quản lý trạng thái SQLite. |
| **CLI đóng gói tri thức (`crates/demi-pack`)** | Công cụ dòng lệnh xác thực tối đa **100.000 bản ghi**, loại trùng bằng dấu vân tay chuẩn hóa, xuất `.jsonl`, đóng gói `.flatbin` nhị phân và ký manifest **SHA-256**. |
| **Đa luồng & an toàn dữ liệu** | `src/coi-serviceworker.ts` được Vite biên dịch qua `transformWithOxc` thành `dist/coi-serviceworker.js` để bật `COOP`/`COEP` và `SharedArrayBuffer` cho WASM đa luồng. Sao lưu/khôi phục JSON & NDJSON hỗ trợ staging, kiểm tra SHA-256 và rollback nguyên tử (giới hạn nhập qua UI: **128 MiB**). |

---

## Mô hình AI & Tìm kiếm lai

1. **Embedding:** `onnx-community/granite-embedding-97m-multilingual-r2-ONNX` (**Granite Multilingual R2**, `q8`, 384 chiều) kết hợp embedding ngoại tuyến 128 chiều tính trực tiếp trong lõi (`embed_text_offline`).
2. **Mô hình ngôn ngữ cục bộ:** `onnx-community/gemma-3-270m-it-ONNX` (**Gemma 3 270M Instruct**), chạy riêng trong `llm.worker.ts` với cơ chế tối ưu độ ổn định:
   - Tự bỏ qua `q4f16` trên thiết bị WebGPU không hỗ trợ `shader-f16`.
   - Ngưỡng chờ token đầu tiên linh hoạt theo vòng đời session (**60s** cho lần biên dịch shader lạnh đầu tiên, **25s** khi shader đã sẵn sàng) và chờ drain suy luận đang chạy trước khi `dispose()`.
   - Khi WebGPU lỗi (trừ `AbortError`), tự giải phóng pipeline và chuyển sang WASM CPU; tắt CPU memory arena/memory pattern để giảm đỉnh RAM.
   - Phục hồi WASM theo từng nấc khi gặp lỗi bộ nhớ/giới hạn vùng nhớ (`oom`, `memory access out of bounds`, `unaligned`): hạ từ đa luồng về **1 luồng** ở chế độ greedy gọn nhẹ, hạ cấp lượng tử (`q4` → `int8`) và giải phóng tham chiếu JS cũ để trình thu gom rác thu hồi trọng số kịp thời.
   - Tự giải phóng mô hình sau 5 phút không sử dụng (`LLM_IDLE_UNLOAD_MS`).
3. **Hybrid Search 2 giai đoạn (`DemiFlatIndex::search_top_k_text`):**
   - **Giai đoạn 1 (Recall):** Kết hợp HNSW cosine ANN trên vector chuẩn hóa L2 với chỉ mục mã hiệu (`Điều 15`, `12/2024/NĐ-CP`) và chỉ mục từ khóa tiếng Việt bỏ dấu (Top-40 theo IDF).
   - **Giai đoạn 2 (Rerank):** Chấm điểm **Global BM25** (`k1 = 1.2`, `b = 0.75`), thưởng cụm từ chính xác/mã hiệu và tự điều chỉnh trọng số theo độ hiếm từ khóa:
     - Mặc định: `0.70 × Vector + 0.30 × Lexical`
     - Từ khóa hiếm (IDF cao, corpus `N ≥ 25`, `df ≤ max(2, ⌊0.05 × N⌋)`): `max(0.70 × Vector + 0.30 × Lexical, 0.45 × Vector + 0.55 × Lexical)`

---

## Lưu trữ SQLite OPFS & chỉ mục DEMF v2

- **SQLite trên OPFS (`opfs-sahpool` VFS, Schema v14):** Lưu vào tệp `demi-knowledge.sqlite3`. Một Web Worker được bầu làm Leader qua Web Lock `ifAvailable`; các tab/worker Follower chuyển tiếp yêu cầu đọc/ghi/tìm kiếm qua `BroadcastChannel('demi-opfs-rpc')`. Khi Leader đóng, Follower tự tranh quyền sau khi khóa được nhả (có độ trễ 100 ms để đảm bảo hệ điều hành giải phóng tệp). Chỉ chuyển sang `:memory:` khi trình duyệt không hỗ trợ OPFS hoặc Web Locks.
- **Đồng bộ giao dịch:** Mọi thao tác ghi chạy trong `BEGIN IMMEDIATE` và đồng bộ generation qua `BroadcastChannel('demi-generation')`.
- **Chỉ mục phẳng DEMF v2:** Duy trì `meta_table`, `vector_matrix`, `utf8_blob`, bảng tần suất từ khóa và `identifier_index` trực tiếp trong bộ nhớ tuyến tính WASM (truy cập zero-copy qua TypedArray view). Thao tác `compact()` thu hồi slot trống và dựng lại đồ thị HNSW; mọi thao tác `/learn`, sửa, duyệt, xóa đều cập nhật đồng bộ cả SQLite lẫn DEMF v2.

---

## Cơ chế trả lời 3 tầng

Ngưỡng tin cậy được đồng bộ giữa Rust (`nlp::evaluate_answer_tier`) và TypeScript:

1. **Tầng 1 (`Score ≥ 0.85`):** Kiểm tra độ phủ câu hỏi và trả lời trực tiếp từ kho tri thức kèm nguồn.
2. **Tầng 2 (`0.55 ≤ Score < 0.85`):** Tổng hợp câu trả lời bằng Gemma 3 từ tối đa 3 tài liệu đối chiếu (đặt trong `<reference_data>`), luôn trích dẫn nguồn.
3. **Tầng 3 (`Score < 0.55`):**
   - Nếu **Gemma 3 đã tải**: mô hình AI cục bộ trả lời tự nhiên kèm ghi chú minh bạch rằng thông tin không nằm trong kho tri thức, đồng thời giữ nút **"Dạy bot câu này"**.
   - Nếu **chưa tải mô hình**: báo thiếu dữ liệu và gợi ý `/learn [câu hỏi] | [câu trả lời]`.

Ngoài ra, tính năng mở rộng truy vấn hội thoại tự động nối ngữ cảnh từ các lượt hỏi hợp lệ trước đó cho câu hỏi tiếp theo ngắn gọn (bỏ qua lệnh `/` và lời chào xã giao).

---

## Cấu trúc dự án

```text
.
├── Cargo.toml                    # Rust workspace (demi-core + demi-pack)
├── crates/
│   ├── demi-core/                # Lõi Rust/WASM (DEMF v2, Hybrid Search, NLP, Learning, Backup/Storage)
│   └── demi-pack/                # CLI đóng gói tri thức (.jsonl, .flatbin, manifest SHA-256)
├── scripts/
│   ├── build-wasm.ts             # Biên dịch Rust/WASM tăng dần -> public/wasm (fallback TS nếu thiếu cargo)
│   ├── benchmark-knowledge.ts    # Benchmark SQLite/DEMF & embedding trên Chromium
│   └── test-browser.ts           # Kiểm thử E2E Chromium (ui / llm / wasm)
├── src/
│   ├── app/                      # App shell (App.tsx) & Tailwind CSS (index.css)
│   ├── bindings/                 # Cầu nối WASM typed & zero-copy (demiWasm.ts)
│   ├── data/                     # Kho tri thức mặc định (demi-knowledge.json)
│   ├── engines/                  # Mô-đun hợp nhất engines.ts (embedding, learning, retrieval)
│   ├── features/chat/            # Giao diện chat (ChatComponents.tsx) & runtime 3 tầng (chatRuntime.ts)
│   ├── infrastructure/           # knowledgeStore.ts (SQLite OPFS) & Web Workers (Search + LLM)
│   ├── utils/                    # coreUtils.ts (tiếng Việt, tokenize, cấu hình ONNX/WASM, adapter)
│   ├── coi-serviceworker.ts      # Service Worker COOP/COEP (biên dịch ra dist/coi-serviceworker.js)
│   ├── core.test.ts              # 213 bài kiểm thử Node/core & WASM parity
│   └── ui.test.tsx               # 90 bài kiểm thử giao diện (Vitest + Testing Library)
├── benchmark.html                # Trang đo hiệu năng trên trình duyệt
├── tsconfig.json                 # TypeScript 7.1 strict (target ES2024, types: node, vite/client)
└── vite.config.ts                # Vite 8.4 (Rolldown, Tailwind v4, transformWithOxc)
```

---

## Yêu cầu & Cài đặt

- **Node.js `>= 22.12`** và **npm** (đi kèm `TypeScript ^7.1.2`, `Vite ^8.4.6` trong `devDependencies`)
- **Rust (`rustc` / `cargo`)**, target `wasm32-unknown-unknown` và **`wasm-pack`** *(tùy chọn — cần để biên dịch lõi WASM gốc và chạy `demi-pack`; nếu chưa cài, ứng dụng tự dùng bản dự phòng TypeScript)*
- **Chromium** *(tùy chọn — phục vụ benchmark và E2E Playwright)*

```bash
# Cài đặt dependencies
npm ci --legacy-peer-deps

# Chạy môi trường phát triển (http://localhost:3000)
npm run dev

# Build production & xem thử
npm run build
npm run preview
```

---

## Kiểm thử, Đóng gói & Benchmark

### 1. Kiểm tra mã nguồn & Build

```bash
npm run rust:fmt                  # Kiểm tra định dạng Rust
npm run rust:test                 # Unit test Rust workspace (demi-core + demi-pack)
npm run wasm:build                # Biên dịch tăng dần lõi Rust/WASM -> public/wasm/
npm run typecheck                 # Kiểm tra kiểu TypeScript (tsc --noEmit)
npm run lint                      # Alias kiểm tra kiểu (npm run typecheck)
npm test                          # Chạy 213 Node/core test và 90 UI test (Vitest)
NODE_ENV=production npm run build # Build production & xác minh tài nguyên đầu ra
npm run check                     # Chạy toàn bộ pipeline: rust:fmt -> rust:test -> test -> typecheck -> clean -> build
```

Tổng bộ kiểm thử hiện tại gồm **49 Rust tests**, **213 Node/core tests** và **90 UI tests** (**352 tests**).

### 2. Đóng gói tri thức bằng `demi-pack`

```bash
npm run knowledge:pack -- ./knowledge-source.json domain.vi vi domain ./public/knowledge-packs
```

Lệnh xuất 3 tệp đã xác thực: `<pack-id>.jsonl`, `<pack-id>.flatbin` (DEMF nhị phân) và `<pack-id>.manifest.json` kèm mã băm **SHA-256**.

### 3. Benchmark & Kiểm thử trên Chromium thật

```bash
npx playwright install chromium

npm run benchmark:knowledge -- --records 10000          # Benchmark hồi quy mặc định
npm run benchmark:knowledge -- --records 1000000        # Stress test 1 triệu bản ghi (SQLite + DEMF v2)
npm run benchmark:knowledge:series -- --records 1000000 # Warm-up + 3 lần đo định kỳ
npm run test:wasm:browser                               # Kiểm thử Rust/WASM HNSW + DEMF
npm run test:ui:browser                                 # Kiểm thử giao diện responsive (320px -> desktop)
npm run test:storage:browser                            # Kiểm thử SQLite OPFS-SAHPool, staging & rollback
npm run test:embedding:browser                          # Kiểm thử Granite Multilingual R2 online/offline
npm run test:llm:browser                                # Kiểm thử suy luận Gemma 3 270M
```

---

## Giấy phép

Phát hành theo giấy phép **Apache License 2.0** (`LICENSE`).
