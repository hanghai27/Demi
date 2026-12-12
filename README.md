# Demi — Trợ lý AI đa lĩnh vực Local-First

Demi là trợ lý AI chạy hoàn toàn trên trình duyệt (**Local-First / Offline-Ready**), kết hợp cơ sở dữ liệu **SQLite (`opfs-sahpool` + `:memory:`)**, bộ chỉ mục nhị phân phẳng **DEMF v2 (`FlatKnowledgeIndexBuffer`)** trên RAM, công cụ **Hybrid Search + Global BM25**, cơ chế **3 tầng chống bịa đặt**, lệnh dạy trực tiếp **`/learn`** và mô hình hội thoại **Gemma 3 270M** thực thi trong Web Worker.

---

## Mục lục

- [Kiến trúc cốt lõi](#kiến-trúc-cốt-lõi)
- [Mô hình AI & Tìm kiếm lai](#mô-hình-ai--tìm-kiếm-lai)
- [Cơ sở dữ liệu SQLite & DEMF v2](#cơ-sở-dữ-liệu-sqlite--demf-v2)
- [Cơ chế chống bịa đặt 3 tầng & Query Expansion](#cơ-chế-chống-bịa-đặt-3-tầng--query-expansion)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Yêu cầu & Cài đặt](#yêu-cầu--cài-đặt)
- [Kiểm thử, Benchmark 1M & Triển khai](#kiểm-thử-benchmark-1m--triển-khai)

---

## Kiến trúc cốt lõi

| Thành phần | Triển khai hiện tại |
| --- | --- |
| **Ngôn ngữ & Type Safety** | **100% TypeScript `strict`** (`0` tệp `.js`/`.jsx`, `0` `: any` / `as any` trong `src/`), kiểm tra chéo bằng `typescript` (`tsc --noEmit`) và `typescript-7` |
| **Thực thi bất đồng bộ** | Toàn bộ truy vấn vector, SQLite, embedding và sinh văn bản chạy trong **Web Workers** (`knowledgeSearch.worker.ts`, `llm.worker.ts`) |
| **Đa luồng WASM & Fallback** | Tự động bật `SharedArrayBuffer` / WASM threads qua `COOP`/`COEP` + `coi-serviceworker.js`; hỗ trợ tăng tốc Rust/WASM + USearch HNSW (`crates/demi-core`) và tự động lùi về **JS fallback** an toàn |
| **Giao diện** | React `^19.0.1`, Tailwind CSS `^4.3.3`, `lucide-react`, hỗ trợ Responsive từ `320 px` đến desktop, chủ đề Sáng/Tối (`demi_theme`) |
| **Bảo toàn dữ liệu** | Sao lưu/khôi phục JSON & NDJSON có **staging**, chữ ký toàn vẹn **SHA-256**, đối soát xung đột xuất/nhập và rollback nguyên tử |

---

## Mô hình AI & Tìm kiếm lai

1. **Embedding Model:** `onnx-community/granite-embedding-97m-multilingual-r2-ONNX` (**Granite Multilingual R2**, định lượng `q8`, 384 chiều trên WASM) dùng cho tìm kiếm ngữ nghĩa đa ngôn ngữ; hoạt động song song với chỉ mục vector ngoại tuyến 128 chiều để bảo đảm sẵn sàng ngay cả khi ngoại tuyến hoàn toàn.
2. **Chat LLM:** `onnx-community/gemma-3-270m-it-ONNX` (**Gemma 3 270M Instruct**), chạy độc lập trong `llm.worker.ts`, tự chọn `q4` trên WebGPU hoặc `int8` trên WASM, ép luân phiên chặt chẽ vai trò `user`/`assistant`, hỗ trợ streaming an toàn cặp surrogate UTF-16 và tự giải phóng bộ nhớ sau 5 phút rảnh (`LLM_IDLE_UNLOAD_MS`).
3. **Hybrid Search 2 giai đoạn:**
   - **Giai đoạn 1 (Recall pool):** Quét vector Cosine chuẩn hóa L2 trên `vectorMatrix` (Top-30) kết hợp chỉ mục ngược `identifierIndex` để cứu chính xác mã văn bản/số hiệu (như `Điều 15`, `12/2024/NĐ-CP`).
   - **Giai đoạn 2 (Global BM25 Rerank):** Chỉ giải mã UTF-8 cho tập ứng viên giai đoạn 1 và chấm điểm kết hợp:
     $$\text{Score} = 0.70 \times \text{Cosine Vector} + 0.30 \times \text{Global BM25 + Exact Phrase & Identifier}$$

---

## Cơ sở dữ liệu SQLite & DEMF v2

- **Lưu trữ bền vững (Schema v14):** Sử dụng một tệp SQLite duy nhất `demi-knowledge.sqlite3` trên **OPFS (`opfs-sahpool` VFS)**, tự động fallback sang **`:memory:`** khi trình duyệt chặn OPFS (ví dụ chế độ Ẩn danh). Mọi tác vụ ghi/khôi phục chạy trong transaction `BEGIN IMMEDIATE` với hàng rào ghi liên tab qua `BroadcastChannel('demi-generation')`.
- **Chỉ mục nhị phân phẳng DEMF v2 (`FlatKnowledgeIndexBuffer`):**
  - Lưu trữ tách biệt trên RAM gồm `metaTable` (`Uint32Array`), `vectorMatrix` (`Float32Array`), `utf8Blob` (`Uint8Array`), `dfMap` (Document Frequency toàn cục) và `identifierIndex`.
  - Phản hồi truy vấn trên tập dữ liệu lên tới **1.000.000 bản ghi** trong vài mili-giây với chi phí GC cực thấp.
  - Dữ liệu từ `/learn`, sửa/duyệt hoặc xóa bản ghi được đồng bộ tức thì cả dưới SQLite lẫn trên RAM DEMF v2; hàm `compact()` tự động nén lại lỗ hổng slot/UTF-8 chết và cập nhật đồng bộ toàn bộ bảng chỉ mục.

---

## Cơ chế chống bịa đặt 3 tầng & Query Expansion

- **Ngưỡng tin cậy 3 tầng:**
  1. **Tầng 1 (`Score >= 0.85`):** Kiểm tra độ phủ câu hỏi và trả lời trực tiếp từ kho tri thức kèm nguồn dữ liệu, không cần gọi LLM.
  2. **Tầng 2 (`0.55 <= Score < 0.85`):** Tổng hợp bằng Gemma 3 từ tối đa 3 tài liệu đối chiếu được bọc an toàn trong thẻ `<reference_data>`, tuyệt đối không suy diễn ngoài ngữ cảnh và luôn gắn trích dẫn nguồn.
  3. **Tầng 3 (`Score < 0.55`):** Từ chối suy đoán để chống bịa đặt và gợi ý người dùng dạy kiến thức mới bằng lệnh `/learn [câu hỏi] | [câu trả lời]`.
- **Conversational Query Expansion:** Tự động nối ngữ cảnh chủ đề từ các lượt hỏi hợp lệ trước đó khi người dùng hỏi tiếp ngắn gọn (như *"còn trường hợp kia?"*), tự lọc bỏ lệnh `/learn`, `/help` và lời chào xã giao, đồng thời giữ nguyên văn câu hỏi gốc cho lịch sử chat và thẻ đề xuất `/learn`.

---

## Cấu trúc dự án

```text
.
├── crates/demi-core/             # Lõi Rust/WASM & cầu nối USearch HNSW (tùy chọn tăng tốc)
├── scripts/                      # Script benchmark 1M bản ghi, đóng gói pack và test Playwright
├── src/
│   ├── app/                      # App shell (App.tsx) & Tailwind CSS (index.css)
│   ├── bindings/                 # Nối Rust/WASM & fallback JS (demiWasm.ts)
│   ├── data/                     # Kho tri thức mặc định (demi-knowledge.json)
│   ├── engines/
│   │   ├── learning/             # Bộ phân tích cú pháp & chống trùng /learn
│   │   ├── llm/                  # Danh mục Gemma 3 & chuẩn hóa hội thoại luân phiên
│   │   └── retrieval/            # Hybrid retrieval, Levenshtein & Embedding (384d + 128d)
│   ├── features/
│   │   ├── chat/                 # Giao diện Chat, LearningManager & controller 3 tầng
│   │   └── knowledge/            # Kiểm tra manifest, checksum & gói tri thức
│   ├── infrastructure/
│   │   ├── backup/               # Xuất/nhập đối soát xung đột & sao lưu toàn phần
│   │   ├── database/             # SQLite OPFS-SAHPool, thế hệ (generations) & staging
│   │   └── workers/              # knowledgeSearch.worker.ts (DEMF v2), llm.worker.ts & RPC clients
│   ├── utils/                    # Chuẩn hóa tiếng Việt, tokenize & lưu trữ phiên chat
│   ├── core.test.ts              # Suite unit & integration test (Node.js test runner)
│   └── ui.test.tsx               # Suite UI test (Vitest + Testing Library)
├── benchmark.html                # Trang đo hiệu năng 1M bản ghi trên trình duyệt thật
├── eslint.config.js              # Cấu hình ESLint cho scripts
├── tsconfig.json                 # TypeScript strict mode
└── vite.config.ts                # Vite + Rolldown chunk splitting + coi-serviceworker.js
```

---

## Yêu cầu & Cài đặt

- **Node.js `>= 22.12`** và **npm**
- **Chromium** (tùy chọn, dùng cho benchmark và kiểm thử trình duyệt qua Playwright)

```bash
# 1. Cài đặt dependencies
npm ci --legacy-peer-deps

# 2. Chạy môi trường phát triển (http://localhost:3000, tự bật COOP/COEP)
npm run dev

# 3. Build production & xem thử
npm run build
npm run preview
```

---

## Kiểm thử, Benchmark 1M & Triển khai

### 1. Bộ kiểm tra toàn diện

```bash
npx tsc --noEmit    # Kiểm tra kiểu với TypeScript 6 (0 lỗi)
npm run typecheck   # Kiểm tra kiểu với TypeScript 7 (0 lỗi)
npm run lint        # Kiểm tra ESLint trên scripts (0 lỗi)
npm test            # Chạy unit/integration test (Node) + 79 UI test (Vitest)
npm run build       # Tạo bản dựng production sạch trong dist/
```

Hoặc chạy toàn bộ quy trình kiểm tra đóng gói chỉ bằng một lệnh:

```bash
npm run check
```

### 2. Benchmark 1 triệu bản ghi & Kiểm thử Chromium thật

```bash
npx playwright install chromium

npm run benchmark:knowledge          # Benchmark mặc định 1.000.000 bản ghi trên Chromium thật
npm run benchmark:knowledge:series   # Đo chuỗi (1 warm-up + 3 lượt đo median/p95)
npm run test:ui:browser              # Kiểm thử responsive UI (320px -> desktop)
npm run test:storage:browser         # Kiểm thử SQLite OPFS-SAHPool, staging & rollback
npm run test:embedding:browser       # Kiểm thử Granite Multilingual R2 online/offline
npm run test:llm:browser             # Kiểm thử suy luận Gemma 3 270M trên trình duyệt thật
```

> Có thể tùy chỉnh số bản ghi benchmark qua biến môi trường `DEMI_BENCHMARK_RECORDS` (mặc định `1000000`) và cổng thử nghiệm qua `DEMI_BENCHMARK_PORT`.

### 3. Đóng gói tri thức & Triển khai

```bash
# Đóng gói tệp tri thức mở rộng kèm chữ ký SHA-256
npm run knowledge:pack -- ./knowledge-source.json domain.vi vi domain ./public/knowledge-packs
```

- Triển khai production: xuất bản trực tiếp thư mục `dist/` lên bất kỳ static host nào hỗ trợ HTTPS/Service Worker (GitHub Pages được tự động hóa qua `.github/workflows/pipeline.yml`).

---

Phát hành theo giấy phép **Apache License 2.0** (`LICENSE`).
