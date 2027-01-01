# Demi — Trợ lý AI Local-First đa lĩnh vực (Rust/WASM + TypeScript Strict, 0% JavaScript, OPFS đa tab)

Demi là trợ lý AI chạy hoàn toàn trên trình duyệt (**Local-First / Offline-Ready**) theo kiến trúc **TypeScript Strict** (React 19, điều phối SQLite OPFS, chạy mô hình AI cục bộ) và **100% Pure Rust/WASM** cho lõi tính toán (DEMF v2, HNSW cosine ANN bằng crate `hnsw 0.11.0`, **Hybrid Search + Global BM25** zero-copy, xử lý tiếng Việt, phân tầng độ tin cậy, đối soát sao lưu/xung đột + **SHA-256**, phân trang/lô ghi/máy trạng thái generation & restore, và CLI đóng gói tri thức **`demi-pack`**). HNSW Rust được dùng cho cả vector offline 128D trong DEMF v2 và cache ANN embedding pretrained 384D.

---

## Mục lục

- [Kiến trúc cốt lõi](#kiến-trúc-cốt-lõi)
- [Mô hình AI & Tìm kiếm lai (Rust/WASM)](#mô-hình-ai--tìm-kiếm-lai-rustwasm)
- [Cơ sở dữ liệu SQLite & DEMF v2](#cơ-sở-dữ-liệu-sqlite--demf-v2)
- [Cơ chế 3 tầng & Fallback AI cục bộ](#cơ-chế-3-tầng--fallback-ai-cục-bộ)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Yêu cầu & Cài đặt](#yêu-cầu--cài-đặt)
- [Kiểm thử, Đóng gói CLI Rust & Benchmark](#kiểm-thử-đóng-gói-cli-rust--benchmark)

---

## Kiến trúc cốt lõi

| Thành phần | Triển khai hiện tại |
| --- | --- |
| **Lõi Rust/WASM (`crates/demi-core`)** | Biên dịch tự động qua `scripts/build-wasm.ts` (`wasm-pack` → `public/wasm/demi_wasm_bg.wasm` với `[profile.release]` tối ưu dung lượng), gồm `flat_index.rs` (DEMF v2 + HNSW cosine ANN bằng `hnsw 0.11.0` cho vector 128D và cache pretrained 384D), Hybrid Search + Global BM25 zero-copy, `nlp.rs`, `learning.rs`, `similarity.rs`, `embedding.rs`, `backup_reconcile.rs` (SHA-256 thuần Rust, dấu vân tay chuẩn hóa, đối soát trùng lặp/xuất file ngưỡng `0.78`, xác thực NDJSON streaming) và `storage_ops.rs` (lọc/sắp xếp/phân trang cursor, gộp & chia batch ghi SQLite, checksum chuỗi generation, máy trạng thái generation & restore staging) |
| **Công cụ đóng gói Rust CLI (`crates/demi-pack`)** | CLI đóng gói tri thức thuần Rust; xác thực tối đa **100.000 bản ghi**, kiểm tra trùng lặp bằng dấu vân tay chuẩn hóa, xuất `.jsonl` theo luồng, đóng gói `.flatbin` nhị phân và ký **SHA-256** |
| **Tầng TypeScript (Strict, không có JavaScript nguồn)** | TypeScript `^7.1.2`, Vite `^8.4.6`, React `^19.0.1`, Tailwind CSS `^4.3.3`, điều phối Web Workers (`knowledgeSearch.worker.ts`, `llm.worker.ts`), SQLite OPFS-SAHPool, chạy mô hình Transformers.js và giữ bản dự phòng TypeScript để ứng dụng chạy mượt khi chưa có `public/wasm/demi_wasm_bg.wasm` |
| **Đa luồng & Bảo toàn dữ liệu** | `src/coi-serviceworker.ts` (TypeScript strict) được Vite biên dịch bằng `transformWithOxc` ra `dist/coi-serviceworker.js` để bật `SharedArrayBuffer` / WASM threads cùng header `COOP`/`COEP`; sao lưu/khôi phục JSON & NDJSON có **staging**, **SHA-256**, đối soát trùng lặp/xuất file (ngưỡng ngữ nghĩa `SEMANTIC_DUPLICATE_THRESHOLD = 0.78`) và rollback nguyên tử |

Các tệp JSON kiến thức, Knowledge Pack (manifest + JSONL tổng cộng) và Backup JSON được nhập qua UI có giới hạn **128 MiB**. Knowledge Pack chấp nhận tối đa **100.000 bản ghi**; thao tác ghi vẫn chia thành các lô SQLite.

---

## Mô hình AI & Tìm kiếm lai (Rust/WASM)

1. **Embedding Model:** `onnx-community/granite-embedding-97m-multilingual-r2-ONNX` (**Granite Multilingual R2**, `q8`, 384 chiều) kết hợp embedding ngoại tuyến 128 chiều tính trực tiếp trong Rust (`embed_text_offline`).
2. **Chat LLM:** `onnx-community/gemma-3-270m-it-ONNX` (**Gemma 3 270M Instruct**), chạy độc lập trong `llm.worker.ts`, ưu tiên `q4` rồi `int8` trên WASM (không dùng `fp32`). Mọi lỗi suy luận WebGPU, trừ `AbortError`, giải phóng pipeline và tự chuyển/rerun trên WASM đa luồng (tối đa 2 luồng); nếu WASM gặp `std::bad_alloc`, giải phóng pipeline và thử lại một lần với 1 luồng. WASM tắt CPU memory arena và memory pattern để giảm đỉnh RAM. Ép luân phiên chặt chẽ `user`/`assistant`, streaming an toàn UTF-16 và tự giải phóng sau 5 phút rảnh (`LLM_IDLE_UNLOAD_MS`).
3. **Hybrid Search 2 giai đoạn trong Rust (`DemiFlatIndex::search_top_k_text`):**
   - **Giai đoạn 1 (Recall pool):** HNSW cosine ANN tìm ứng viên trên vector L2-normalized và exact cosine rescoring trên ma trận DEMF; kết hợp chỉ mục mã hiệu `identifier_index` (như `Điều 15`, `12/2024/NĐ-CP`) và chỉ mục từ khóa bỏ dấu tiếng Việt `folded_token_index` (Top-40 theo trọng số IDF). Cập nhật dùng tombstone/revision để loại kết quả cũ; `compact()` dựng lại đồ thị HNSW chỉ từ slot còn sống.
   - **Giai đoạn 2 (Global BM25 Rerank + Trọng số động):** Giải mã UTF-8 duy nhất cho tập ứng viên giai đoạn 1, chấm **Global BM25** (`k1 = 1.2`, `b = 0.75`, bão hòa `k = 1.5`), thưởng cụm từ chính xác / mã hiệu, hỗ trợ chấm điểm thuần từ khóa khi chưa có vector và tự động đổi trọng số:
     - **Mặc định:** `0.70 × Vector + 0.30 × Lexical`
     - **Từ khóa hiếm (IDF cao, corpus `N ≥ 25`, `df ≤ max(2, ⌊0.05 × N⌋)`):** `max(0.70 × Vector + 0.30 × Lexical, 0.45 × Vector + 0.55 × Lexical)`

---

## Cơ sở dữ liệu SQLite & DEMF v2

- **Lưu trữ bền vững (Schema v14):** Một tệp `demi-knowledge.sqlite3` trên **OPFS (`opfs-sahpool` VFS)**. Web Lock `ifAvailable` bầu một worker làm Leader; các worker Follower không cài VFS mà chuyển tiếp lệnh đọc/ghi/tìm kiếm và stream qua `BroadcastChannel('demi-opfs-rpc')`. Khi Leader đóng hoặc tải lại, worker Follower tự tranh quyền sau khi khóa được nhả; Leader giữ khóa thêm 100 ms sau khi đóng DB để Windows giải phóng tay cầm tệp. Chỉ dùng `:memory:` khi OPFS hoặc Web Locks không khả dụng, không phải khi khóa đang bận. Mọi tác vụ ghi chạy trong `BEGIN IMMEDIATE` và đồng bộ generation qua `BroadcastChannel('demi-generation')`.
- **Chỉ mục phẳng DEMF v2 (`DemiFlatIndex` trong Rust linear memory):**
  - Chứa `meta_table` (`u32`, stride 12), `vector_matrix` (`f32`), `utf8_blob` (`u8`), `df_map`, `folded_df_map`, `folded_token_index` và `identifier_index`.
  - Cung cấp con trỏ truy cập **zero-copy** (`meta_table_ptr/len`, `utf8_blob_ptr/len`, `vector_matrix_ptr/len`) để phía TypeScript dựng TypedArray view trực tiếp trên `WebAssembly.Memory.buffer`.
  - Hàm `compact()` thu hồi lỗ hổng slot/UTF-8 chết, tái dựng đồ thị HNSW và đồng bộ mọi bảng chỉ mục trong Rust, giảm áp lực lên GC trình duyệt.
  - Mọi thao tác `/learn`, sửa, duyệt hoặc xóa đều đồng bộ tức thì vào cả SQLite lẫn DEMF v2.

---

## Cơ chế 3 tầng & Fallback AI cục bộ

- **Ngưỡng tin cậy 3 tầng (đồng bộ giữa Rust `nlp::evaluate_answer_tier` và TypeScript):**
  1. **Tầng 1 (`Score ≥ 0.85`):** Kiểm tra độ phủ câu hỏi và trả lời trực tiếp từ kho kèm nguồn dữ liệu.
  2. **Tầng 2 (`0.55 ≤ Score < 0.85`):** Tổng hợp bằng Gemma 3 từ tối đa 3 tài liệu đối chiếu bọc trong `<reference_data>`, luôn trích dẫn nguồn.
  3. **Tầng 3 (`Score < 0.55`):**
     - Khi **Gemma 3 270M đã sẵn sàng (`loaded`)**: vẫn chuyển câu hỏi cho mô hình AI cục bộ trả lời tự nhiên bằng `LLM_FALLBACK_SYSTEM_PROMPT`, đính kèm ghi chú *"Lưu ý: Câu trả lời từ mô hình AI cục bộ (Gemma 3 270M), không nằm trong kho tri thức."* và giữ nút **"Dạy bot câu này"** (`unknownQuestion`).
     - Khi **mô hình chưa tải**: hiển thị thông báo thiếu dữ liệu và gợi ý `/learn [câu hỏi] | [câu trả lời]`.
- **Conversational Query Expansion:** Tự nối ngữ cảnh các lượt hỏi hợp lệ trước đó cho câu hỏi tiếp theo ngắn gọn (bỏ qua lệnh `/` và lời chào xã giao).

---

## Cấu trúc dự án

```text
.
├── Cargo.toml                    # Rust workspace (demi-core + demi-pack) & [profile.release] tối ưu WASM
├── crates/
│   ├── demi-core/                # Lõi Rust/WASM (DEMF v2, Hybrid Search, NLP, Learning, Similarity, backup_reconcile, storage_ops)
│   └── demi-pack/                # Rust CLI đóng gói tri thức (.jsonl, .flatbin, SHA-256 manifest)
├── scripts/
│   ├── build-wasm.ts             # Tự động biên dịch Rust/WASM -> public/wasm (có kiểm tra mtime)
│   ├── benchmark-knowledge.ts    # Benchmark 1M bản ghi & kiểm thử SQLite/Embedding trên Chromium (TS strict)
│   └── test-browser.ts           # Bộ kiểm thử E2E Chromium (ui / llm / wasm, TS strict)
├── src/
│   ├── app/                      # App shell (App.tsx) & Tailwind CSS (index.css)
│   ├── bindings/                 # Cầu nối WASM typed nghiêm ngặt & zero-copy memory (demiWasm.ts)
│   ├── data/                     # Kho tri thức mặc định (demi-knowledge.json)
│   ├── engines/                  # Mô-đun hợp nhất engines.ts (learning, llm Gemma 3, retrieval)
│   ├── features/chat/            # UI chat (ChatComponents.tsx) & runtime 3 tầng (chatRuntime.ts)
│   ├── infrastructure/           # knowledgeStore.ts (SQLite OPFS, backup/restore gọi WASM) & workers (Search + LLM)
│   ├── utils/                    # coreUtils.ts (chuẩn hóa tiếng Việt, tokenize, đối soát 0.78 + adapter WASM)
│   ├── coi-serviceworker.ts      # Service Worker COOP/COEP viết bằng TypeScript strict (xuất dist/coi-serviceworker.js)
│   ├── core.test.ts              # 213 Node/core test, RPC OPFS và WASM parity
│   └── ui.test.tsx               # 90 UI test (Vitest + Testing Library)
├── benchmark.html                # Trang đo hiệu năng 1M bản ghi trên trình duyệt thật
├── tsconfig.json                 # TypeScript 7.1 strict mode (target ES2024, types: node, vite/client)
└── vite.config.ts                # Vite 8.4 + biên dịch src/coi-serviceworker.ts -> dist/coi-serviceworker.js
```

## Tỷ lệ ngôn ngữ mã nguồn thực tế (không dùng `.gitattributes`)

Đo trực tiếp trên toàn bộ tệp nguồn `.rs`, `.ts`, `.tsx`, `.js`, `.mjs`, `.cjs` (loại trừ `node_modules/`, `dist/`, `.git/`, `target/`, `vendor/` và artifact sinh trong `public/wasm/`):

| Ngôn ngữ | Toàn bộ mã nguồn (kể cả test) | Chỉ mã sản xuất & script (trừ `core.test.ts`, `ui.test.tsx`) |
| --- | --- | --- |
| **Rust (`.rs`)** | 9 tệp / 8.727 dòng / **305.652 B (16,29%)** | 9 tệp / 8.727 dòng / **305.652 B (21,07%)** |
| **TypeScript (`.ts`/`.tsx`)** | 17 tệp / 41.917 dòng / **1.570.621 B (83,71%)** | 15 tệp / 31.185 dòng / **1.144.712 B (78,93%)** |
| **JavaScript (`.js`/`.mjs`/`.cjs`)** | **0 tệp / 0 B (0,00%)** | **0 tệp / 0 B (0,00%)** |

> *Lưu ý:* Không có tệp JavaScript nguồn; các binding `.js` dưới `public/wasm/` là artifact do `wasm-pack` sinh. Phần dự phòng TypeScript trong `coreUtils.ts`, `knowledgeStore.ts` và `knowledgeSearch.worker.ts` được giữ lại để ứng dụng và bộ kiểm thử hoạt động đầy đủ khi chưa có `public/wasm/demi_wasm_bg.wasm`.

---

## Yêu cầu & Cài đặt

- **Node.js `>= 22.12`**, **npm**, **TypeScript `^7.1.2`** và **Vite `^8.4.6`** (cài qua `devDependencies`)
- **Rust (`rustc` / `cargo`)**, target `wasm32-unknown-unknown` và **`wasm-pack`** (để biên dịch WASM & chạy `demi-pack`)
- **Chromium** (tùy chọn, dùng cho benchmark và E2E Playwright)

```bash
# 1. Cài đặt dependencies
npm ci --legacy-peer-deps

# 2. Chạy môi trường phát triển (tự biên dịch WASM -> http://localhost:3000)
npm run dev

# 3. Build production & xem thử (tự biên dịch WASM trước vite build)
npm run build
npm run preview
```

---

## Kiểm thử, Đóng gói CLI Rust & Benchmark

### 1. Bộ kiểm tra toàn diện

```bash
npm run rust:test   # Unit test Rust workspace (demi-core + demi-pack)
npm run rust:fmt    # Kiểm tra định dạng Rust
npm run wasm:build  # Kiểm tra toolchain, biên dịch tăng dần và cập nhật public/wasm/
npx tsc --noEmit    # Kiểm tra kiểu TypeScript strict
npm test            # Chạy 213 Node/core test và 90 UI test (Vitest)
NODE_ENV=production npm run build # Build production; kiểm tra không có jsxDEV/đường dẫn workspace
npm run check       # rust:fmt -> rust:test -> npm test -> typecheck -> clean -> production build
```

Tổng suite hiện tại: **49 Rust tests**, **213 Node/core tests** và **90 UI tests** (352 tests).

CI dùng benchmark hồi quy 10.000 bản ghi; bài stress 1.000.000 bản ghi chạy hàng tuần hoặc qua `workflow_dispatch`, độc lập với deploy-pages.

### 2. Đóng gói tri thức bằng Rust CLI (`demi-pack`)

```bash
npm run knowledge:pack -- ./knowledge-source.json domain.vi vi domain ./public/knowledge-packs
```

Xuất ra 3 tệp đã xác thực: `<pack-id>.jsonl`, `<pack-id>.flatbin` (DEMF v1 nhị phân) và `<pack-id>.manifest.json` kèm mã băm **SHA-256**.

### 3. Benchmark tối đa 1 triệu bản ghi & Kiểm thử Chromium thật

```bash
npx playwright install chromium

npm run benchmark:knowledge -- --records 10000    # Benchmark mặc định CI nhanh
npm run benchmark:knowledge -- --records 1000000  # Stress test SQLite + DEMF v2
npm run benchmark:knowledge:series -- --records 1000000 # Warm-up + 3 lần đo định kỳ
npm run test:wasm:browser            # Kiểm thử Rust/WASM HNSW + DEMF trong Chromium thật
npm run test:ui:browser              # Kiểm thử responsive UI (320px -> desktop)
npm run test:storage:browser         # Kiểm thử SQLite OPFS-SAHPool, staging & rollback
npm run test:embedding:browser       # Kiểm thử Granite Multilingual R2 online/offline
npm run test:llm:browser             # Kiểm thử suy luận Gemma 3 270M trên trình duyệt thật
```

Báo cáo benchmark ghi p50/p95/p99 độ trễ vector/hybrid search, số byte linear memory WASM, kích thước buffer DEMF và thời gian `compact()`. Embedding đo chỉ mục dùng Rust `embed_text_offline` 128D chuẩn hóa L2, không nạp ONNX.

---

Phát hành theo giấy phép **Apache License 2.0** (`LICENSE`).
