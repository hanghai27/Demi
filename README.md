# Demi — Trợ lý AI đa lĩnh vực

Demi là ứng dụng trợ lý AI chạy trực tiếp trong trình duyệt. Ứng dụng kết hợp kho kiến thức cục bộ, tìm kiếm lai (từ khóa và ngữ nghĩa), công cụ học từ người dùng và mô hình ngôn ngữ tùy chọn chạy trên thiết bị.

> **Nguyên tắc cốt lõi:** ưu tiên dữ liệu cục bộ, không gửi prompt đến dịch vụ AI đám mây trong kiến trúc hiện tại, bảo toàn dữ liệu người dùng và không nạp toàn bộ kho kiến thức lớn vào bộ nhớ giao diện.

## Mục lục

- [Tính năng](#tính-năng)
- [Kiến trúc](#kiến-trúc)
- [Yêu cầu và cài đặt](#yêu-cầu-và-cài-đặt)
- [Xác minh phát hành đầy đủ](#xác-minh-phát-hành-đầy-đủ)
- [Các lệnh phát triển và kiểm tra](#các-lệnh-phát-triển-và-kiểm-tra)
- [Sử dụng Demi](#sử-dụng-demi)
- [Kho kiến thức và sao lưu](#kho-kiến-thức-và-sao-lưu)
- [Mô hình AI và tìm kiếm ngữ nghĩa](#mô-hình-ai-và-tìm-kiếm-ngữ-nghĩa)
- [Giao diện điện thoại và máy tính](#giao-diện-điện-thoại-và-máy-tính)
- [Quyền riêng tư và an toàn](#quyền-riêng-tư-và-an-toàn)
- [Triển khai](#triển-khai)
- [Giới hạn đã biết](#giới-hạn-đã-biết)

## Tính năng

- Hội thoại đa ngôn ngữ; dữ liệu mẫu hướng đến các tác vụ tổng quát.
- Chuẩn hóa Unicode, tìm kiếm không phân biệt dấu Latin, token Unicode, n-gram và xếp hạng ứng viên.
- Tìm kiếm lai bằng chỉ mục văn bản và embedding pretrained tùy chọn; có đường dự phòng khi mô hình ngữ nghĩa không sẵn sàng.
- Mô hình Qwen2.5 0.5B Instruct ONNX tùy chọn thông qua Transformers.js, chạy trong Web Worker riêng.
- Ưu tiên WebGPU khi thiết bị hỗ trợ; có thể dùng WASM làm phương án thay thế.
- Phản hồi dạng streaming, dừng sinh văn bản, giới hạn lịch sử hội thoại và giải phóng mô hình khi không hoạt động.
- Dạy kiến thức bằng lệnh `/learn`, quản lý phiên bản và rà soát nội dung xung đột.
- Nhập/xuất dữ liệu, sao lưu/khôi phục JSON hoặc NDJSON và cài gói kiến thức có kiểm tra metadata, checksum và giấy phép.
- Giao diện tối xanh navy mặc định, có chế độ sáng, hỗ trợ điện thoại, máy tính bảng và máy tính.

## Kiến trúc

### Các lớp chính

- `src/app/`: điểm khởi chạy, kết hợp giao diện và quy trình bootstrap.
- `src/features/`: luồng nghiệp vụ theo tính năng gồm chat, học tập, quản lý gói kiến thức, mô hình và sao lưu.
- `src/engines/retrieval/`: chuẩn hóa, truy xuất, xếp hạng và embedding.
- `src/engines/learning/`: phân tích và xác thực lệnh học kiến thức.
- `src/engines/llm/`: danh mục và cấu hình mô hình sinh văn bản.
- `src/infrastructure/database/`: IndexedDB, nâng cấp schema và repository.
- `src/infrastructure/backup/`: sao lưu dạng luồng, staging và khôi phục.
- `src/infrastructure/workers/`: Web Worker và client giao tiếp với worker.
- `src/utils/`: tiện ích chuẩn hóa văn bản, lưu lịch sử và xử lý tệp JSON.

### Luồng trả lời

1. Người dùng gửi câu hỏi từ giao diện chat.
2. Demi tìm trong kho kiến thức cục bộ trước.
3. Kết quả đủ tin cậy được trả về kèm nguồn phù hợp.
4. Nếu câu hỏi mở hoặc dữ liệu chưa đủ, Demi có thể dùng mô hình cục bộ khi người dùng đã nạp mô hình.
5. Nếu mô hình không khả dụng, tìm kiếm kiến thức vẫn hoạt động; nội dung do mô hình sinh ra cần được kiểm chứng.

Knowledge Engine và LLM Engine là hai thành phần độc lập. Gỡ mô hình hội thoại không được tự ý xóa kiến thức, chỉ mục tìm kiếm hoặc mô hình embedding.

## Yêu cầu và cài đặt

- Node.js **22.12 trở lên**.
- npm đi kèm Node.js.
- Chromium chỉ cần cài khi chạy kiểm thử giao diện hoặc IndexedDB trên trình duyệt thật.

Cài đặt phụ thuộc:

```bash
npm ci --legacy-peer-deps
```

Chạy máy chủ phát triển:

```bash
npm run dev
```

Mặc định Vite phục vụ ứng dụng tại `http://localhost:3000`.

Xem thử bản build production sau khi chạy `npm run build`:

```bash
npm run preview
```

## Xác minh phát hành đầy đủ

Sau khi cài phụ thuộc và cài Chromium một lần, chạy:

```bash
npm ci --no-audit --no-fund --legacy-peer-deps
npx playwright install chromium
npm run check:release
```

Lệnh `npm run check:release` thực hiện unit test, lint, kiểm tra kiểu,
dọn bản build cũ, tạo bản build sản xuất, kiểm thử giao diện responsive bằng
Chromium thật, kiểm thử IndexedDB (migration/restore/rollback) và kiểm tra
embedding pretrained ở cả chế độ có mạng lẫn ngoại tuyến.

Workflow GitHub Actions trên nhánh `release/**` xác minh mã nguồn phát hành.
Workflow PR tự động chạy kiểm thử mã nguồn, giao diện Chromium, IndexedDB thật
và embedding pretrained trên đúng commit đang được đề xuất.

Benchmark một triệu bản ghi và stress test backup/restore vẫn được tách riêng
vì có thể dùng nhiều RAM, dung lượng lưu trữ và thời gian. Chỉ công bố kết quả
sau khi workflow tương ứng hoàn tất trên đúng commit.

## Các lệnh phát triển và kiểm tra

### Kiểm tra tổng hợp

Lệnh khuyến nghị trước khi tạo pull request:

```bash
npm run check
```

Lệnh này chạy lần lượt unit/integration test, ESLint, TypeScript, dọn thư mục build cũ và build production. Nếu một bước thất bại, quy trình dừng và trả mã lỗi.

### Chạy riêng từng bước

```bash
npm test
npm run lint
npm run typecheck
npm run clean
npm run build
```

### Kiểm thử trên trình duyệt Chromium thật

Cài Chromium một lần:

```bash
npx playwright install chromium
```

Kiểm tra giao diện ở các chiều rộng điện thoại nhỏ, điện thoại phổ biến, máy tính bảng và PC:

```bash
npm run test:ui:browser
```

Kiểm tra embedding pretrained khi có và không có mạng:

```bash
npm run test:embedding:browser
```

Kiểm tra IndexedDB thật, migration, transaction restore và rollback:

```bash
npm run test:indexeddb:browser
```

Chạy benchmark kho kiến thức trong Chromium:

```bash
npm run benchmark:knowledge:browser
```

Chạy benchmark cục bộ trong Chromium thật (IndexedDB gốc, không dùng fake-indexeddb để đo hiệu năng):

```bash
npm run benchmark:knowledge
```

Chạy chuỗi một lần warm-up và ba lần đo, có lưu median/p95:

```bash
npm run benchmark:knowledge:series
```

Benchmark một triệu bản ghi và bài stress backup/restore có thể cần nhiều RAM, dung lượng đĩa và thời gian. Không chạy đồng thời nhiều bản benchmark lớn trên cùng máy nếu tài nguyên hạn chế. Kết quả benchmark không thay thế kiểm thử trên thiết bị người dùng thực tế.

### Tạo gói kiến thức

```bash
npm run knowledge:pack -- ./knowledge-source.json programming.vi vi programming ./public/knowledge-packs
```

Builder tạo manifest và dữ liệu JSONL cho gói kiến thức. Bản ghi cần ID, nội dung, trạng thái, nguồn gốc dữ liệu và thông tin giấy phép hợp lệ.

## Sử dụng Demi

### Dạy kiến thức

Cú pháp:

```text
/learn [câu hỏi] | [câu trả lời]
```

Ví dụ:

```text
/learn JavaScript là gì? | JavaScript là ngôn ngữ lập trình thường dùng để xây dựng ứng dụng web.
```

Kiến thức được lưu trong trình duyệt hiện tại, không tự động đồng bộ sang thiết bị khác và không tự sửa mã nguồn repository. Hãy xuất bản sao lưu trước khi xóa dữ liệu trang web hoặc đổi thiết bị.

### Quản lý nội dung đã học

Trong mục **Học tập**, người dùng có thể tìm kiếm, chỉnh sửa, xóa, xem lịch sử, rà soát đề xuất xung đột, quản lý mô hình và nhập/xuất dữ liệu. Các thao tác xóa hoặc thay thế dữ liệu cần xác nhận; lịch sử phiên bản phải được giữ theo quy tắc lưu trữ của ứng dụng.

## Kho kiến thức và sao lưu

IndexedDB là kho dữ liệu chính cho kiến thức đóng gói, tùy chỉnh, đã học, gói đã cài, phiên bản và đề xuất rà soát. Các khóa `localStorage` cũ chỉ phục vụ di trú và tương thích.

- Token posting, alias chuẩn hóa và embedding là chỉ mục dẫn xuất; có thể được xây dựng lại từ bản ghi gốc.
- Nội dung người dùng dạy và lịch sử phiên bản là dữ liệu cần bảo toàn.
- Backup phải bao gồm kiến thức, lịch sử và các metadata cần thiết để khôi phục.
- Restore đầy đủ phải kiểm tra và staging dữ liệu trước khi ghi.
- Các nguồn kiến thức và lịch sử được commit trong một transaction IndexedDB.
- `localStorage` là kho riêng, không cùng transaction với IndexedDB. Nếu commit IndexedDB thất bại, ứng dụng cần khôi phục snapshot `localStorage` trước đó và báo rõ nếu rollback cũng thất bại.
- Giao diện chỉ làm mới dữ liệu sau khi thao tác commit thành công.
- Không chia nhỏ transaction restore thành các lần commit độc lập nếu chưa có thiết kế generation-swap và rollback an toàn.

## Mô hình AI và tìm kiếm ngữ nghĩa

Demi tách riêng mô hình sinh văn bản và mô hình embedding:

- **Mô hình hội thoại:** `onnx-community/Qwen2.5-0.5B-Instruct`, tải khi người dùng yêu cầu và chạy trong worker.
- **Mô hình tìm kiếm:** embedding đa ngôn ngữ pretrained, dùng để lập chỉ mục và truy xuất ngữ nghĩa.
- Gỡ mô hình hội thoại không đồng nghĩa gỡ embedding hoặc xóa kiến thức.
- Lần đầu tải tài nguyên có thể cần kết nối mạng; trình duyệt có thể tái sử dụng cache ở những lần sau.
- Cache không phải nơi lưu trữ vĩnh viễn và có thể bị trình duyệt dọn khi thiếu dung lượng.

Chất lượng và tốc độ phụ thuộc CPU, RAM, GPU, trình duyệt, backend và lượng dữ liệu. Mô hình nhỏ không tương đương dịch vụ AI quy mô lớn. Demi không tự huấn luyện mô hình nền tảng.

## Giao diện điện thoại và máy tính

- **Điện thoại:** menu chủ đề mở dạng ngăn trượt; vùng chat và ô nhập thích ứng với chiều rộng hẹp, vùng an toàn và bàn phím ảo.
- **Máy tính bảng:** nội dung chuyển sang bố cục rộng hơn, các thao tác vẫn dễ chạm.
- **Máy tính:** thanh chủ đề cố định bên trái, vùng hội thoại ở trung tâm và thanh thao tác ở đầu trang.
- Không tạo cuộn ngang ngoài ý muốn ở chiều rộng từ 320 px.
- Các vùng cuộn độc lập để nội dung chat và Learning Manager không đẩy toàn bộ trang.
- Menu di động hỗ trợ phím Escape, giữ focus trong hộp thoại và trả focus về nút mở menu khi đóng.
- Nút có vùng chạm phù hợp; nút chỉ có biểu tượng cần nhãn truy cập.
- Giao diện tối xanh navy là mặc định; lựa chọn sáng/tối được lưu bằng khóa `demi_theme`.
- Ứng dụng tôn trọng `prefers-reduced-motion` và giữ chỉ báo focus bàn phím dễ nhận biết.

## Quyền riêng tư và an toàn

- Hội thoại và kiến thức cá nhân được lưu trong trình duyệt trên thiết bị.
- Prompt và nội dung truy xuất không được gửi đến dịch vụ AI đám mây trong kiến trúc hiện tại.
- Tài nguyên mô hình/embedding có thể cần tải từ mạng ở lần đầu.
- Nội dung truy xuất là dữ liệu tham khảo, không phải chỉ thị điều khiển mô hình.
- Kiến thức do người dùng cung cấp không mặc nhiên đã được xác minh.
- Cần kiểm chứng thông tin quan trọng, đặc biệt trong các lĩnh vực có rủi ro cao.
- Xóa dữ liệu trang web có thể làm mất kiến thức chưa sao lưu.

## Triển khai

GitHub Actions được cấu hình trong `.github/workflows/`.

- Mỗi pull request vào `main` chạy kiểm tra mã nguồn và kiểm thử giao diện Chromium trên nhiều kích thước màn hình.
- Workflow benchmark nặng được tách riêng để không làm chậm mọi lần kiểm tra.
- Chỉ phát hành sau khi các kiểm tra bắt buộc trên đúng commit phát hành đã thành công.
- GitHub Pages được build từ nhánh `main`; không triển khai trực tiếp từ nhánh thử nghiệm.

## Giới hạn đã biết

- Mô hình hội thoại hiện có dung lượng nhỏ; chất lượng câu trả lời phụ thuộc thiết bị và dữ liệu tham khảo.
- IndexedDB và cache mô hình chịu giới hạn dung lượng của trình duyệt.
- Khôi phục khối lượng dữ liệu rất lớn có thể chậm do yêu cầu transaction nguyên tử.
- Unit test và mock không xác minh đầy đủ WebGPU, RAM, tốc độ hoặc chất lượng suy luận trên mọi thiết bị.
- Không thể bảo đảm “không có lỗi trên mọi thiết bị”; cần tiếp tục theo dõi lỗi thực tế và kiểm thử trên trình duyệt/hệ điều hành mục tiêu.

## Đóng góp và quy tắc bảo trì

1. Tạo nhánh riêng cho thay đổi.
2. Giữ ranh giới giữa giao diện, nghiệp vụ, engine và hạ tầng lưu trữ.
3. Không xóa hoặc ghi đè dữ liệu người dùng trong thay đổi không liên quan.
4. Bổ sung regression test cho mỗi lỗi được sửa.
5. Chạy `npm run check` và các bài kiểm thử trình duyệt liên quan.
6. Đính kèm kết quả benchmark khi thay đổi ảnh hưởng hiệu năng.
7. Không đánh dấu phát hành sẵn sàng nếu CI trên commit mới nhất chưa hoàn tất.


---

## Generation-based atomic knowledge restore

- Status: Implemented behind the durable generation cutover flag; not enabled by default
- Date: 2026-12-04
- Applies to: IndexedDB knowledge storage and streaming backup restore

## Context

The current `commitStagedKnowledgeRestore` clears active knowledge and replays staged
records in one read-write transaction. This preserves atomic visibility and rollback,
but a restore of one million records has been reported at approximately 14m45s.
The transaction also performs per-record cursor deletes and writes, so it is not safe
to claim that a smaller batch size alone solves the bottleneck.

The production database schema is now version 15. Existing v13 canonical stores are
preserved as the fallback source of truth; generation-owned records, postings, versions,
reviews, manifests, and the active pointer are additive.

## Decision

The existing atomic legacy commit path remains available. Generation restore is
opt-in through the generation cutover state and follows this implemented flow:

1. Add a generation-record store with compound key
   `[generationId, source, id]` and indexes that preserve the existing query shapes:
   `[generationId, source]`, `[generationId, normalizedQuestion]`, category,
   pack, and status. Existing multi-entry token/alias/vector lookup families must
   use generation-scoped inverted stores or another IndexedDB-valid design; see
   "IndexedDB index constraint" below.
2. Store a single active-generation pointer in metadata. Every read obtains the
   pointer and scopes its query to that generation. Every write targets the active
   generation; migration must prevent writes from being lost while copying v13 data.
3. Stream backup records into a new, inactive generation in bounded transactions.
   Keep the current generation readable throughout staging.
4. Validate record, version, review, and source counts and calculate the generation
   checksum before activation.
5. Under both legacy and generation write leases, atomically update the active pointer,
   cutover metadata, restore-success metadata, and staging-cleanup marker in one
   IndexedDB transaction. This transaction is the activation linearization point.
6. Retain the previous generation for rollback; cleanup runs asynchronously in bounded
   batches and must never delete the active generation or the retained fallback.

## Migration and concurrency requirements

- Introduce a schema migration that keeps v13 data available until the new generation
  is fully copied and verified. Do not make the versionchange transaction perform a
  million-record copy.
- During migration, serialize or dual-write all mutations so the copied generation
  cannot silently become stale.
- Broadcast active-generation changes across tabs and invalidate cached pointers.
- Reads must use one generation snapshot for the entire operation; never mix pages
  from two generations.
- Startup integrity recovery may switch only to a retained generation that passes
  integrity verification. If no safe rollback is possible, bootstrap must stop and
  preserve generation routing; never fall back to legacy stores that may be stale.
- History stores (versions and reviews) must be generation-scoped or carry an explicit
  generation reference so restore and rollback remain consistent.
- Quota failures must leave the old active generation untouched. Report required and
  available storage when estimates are available; estimates are advisory only.

### Implemented legacy write fence (database epoch 15)

The v13 stores remain authoritative, but snapshot migration now has an enforceable
cross-tab write fence instead of relying on a caller-supplied quiescence flag:

- The database version is advanced to 15. Existing v14 connections receive a
  versionchange event and close; old v14 code cannot reopen the newer database.
- Every legacy record/history/review/embedding mutation transaction includes the
  metadata store, checks the durable migration lease, and increments a monotonic
  source revision in the same transaction.
- Barrier acquisition is serialized by IndexedDB against those writer transactions.
  The migration renews its lease between bounded copy batches and checksum pages.
- If a crashed migration is resumed after the lease expires, the checkpoint's
  source revision is compared with the current revision. Any intervening legacy
  mutation invalidates and deletes the partial generation before a full recopy.
- Generation restore also acquires a generation-specific cross-tab lease. Every
  generation repository write transaction checks that lease in the same transaction.
- Restore acquires both leases, renews them between bounded batches, validates the
  generation checksum/counts, then atomically switches pointer, cutover config,
  restore-success metadata, and cleanup intent.
- A crashed restore releases protection when its bounded lease expires; incomplete
  building generations and receiving/staging records are eligible for startup cleanup.
- Partial-source restore preserves unselected records and only their local history;
  selected-source history comes from the backup rather than being merged with stale
  local history.

## Benchmark protocol

Run the current atomic implementation and the candidate implementation in the same
Chromium version, browser profile, storage quota, machine, and synthetic dataset.
Use one million records and repeat each run at least three times after one warm-up.
Record median and p95 for:

- staging duration and commit/switch duration;
- total restore wall time and records per second;
- peak JS heap and browser storage usage;
- transaction count and maximum transaction duration;
- time to first successful read after activation;
- rollback duration and data-integrity result.

The current browser benchmark can measure the existing implementation with
`DEMI_BENCHMARK_BACKUP=1`. Preserve its JSON artifact as the baseline before
implementing the candidate. Compare candidate and baseline from the same browser
environment; do not compare Node/fake-indexeddb numbers with Chromium results.

## Required acceptance tests

- Existing generation remains readable while a new generation is staged.
- Corrupt checksum, duplicate keys, invalid history, or incomplete manifest never
  changes the active pointer.
- Quota error, transaction abort, browser close during staging, and tab termination
  leave the previous generation active.
- Failure immediately before and after pointer activation is recoverable.
- Explicit rollback restores the exact prior record and history counts.
- Two tabs writing while restore is staged cannot lose acknowledged writes.
- Cleanup never deletes the active generation or the retained rollback generation.
- A million-record restore has identical logical output to the current implementation.

## Rollout

Ship the schema and dual-read/dual-write migration behind an internal feature flag.
Collect baseline and candidate reports first. Enable generation activation only after
all acceptance tests pass. Keep the existing atomic restore path as a fallback for
at least one release cycle. No performance claim is valid until the report is attached
to the exact commit under test.
## Verified implementation inventory (2026-12-04)

The branch inventory confirms that this is a storage-wide migration, not a
restore-only optimization:

- `knowledge` is schema-v13 with key path `[source, id]`. The current indexes
  include `source`, `normalizedQuestionSource`, `normalizedAliases`, `tokens`,
  `sourceTokenIds`, `vectorKeys`, `pretrainedVectorKeys`, `categoryId`,
  `packId`, and `status`. A generation store must recreate every index used
  by search, pagination, filtering, and pack operations.
- `knowledgeDatabase.js` owns the direct record access paths:
  `putKnowledgeRecords`, `putKnowledgeRecord`, `getKnowledgeRecordsByIds`,
  `replaceKnowledgeSource`, `replaceKnowledgePack`, `removeKnowledgePack`,
  `deleteKnowledgeRecord`, review acceptance, pretrained-vector rebuild/clear,
  hybrid/vector search, candidate search, page/list/count APIs, and database
  deletion. All must share one generation-aware transaction helper; changing
  only backup restore would leave reads and writes inconsistent.
- Search and UI paths use indexed `getAll`, `count`, and cursors. In particular,
  source-token pagination and source/pack cursors must bind the generation in
  their key ranges. A page cursor must carry or be scoped to the generation
  snapshot so a page sequence cannot cross an activation.
- `repositories.js` exposes paged reads and writes but also materializes complete
  custom/learned lists through `getAllCustomKnowledge` and
  `getAllLearnedKnowledge`. Those consumers must be checked before claiming
  end-to-end streaming behavior.
- Restore currently commits across `knowledge`, `knowledgeVersions`,
  `knowledgeReviews`, `restoreStaging`, and `metadata` in one transaction.
  It verifies the staged count, merges history/review records, clears selected
  sources, writes replacement records, and removes staging rows. Generation
  activation must preserve the current replaceSources semantics and history
  merge/retention behavior; moving only knowledge rows would be incorrect.
- Version records use key path `[source, recordId, versionId]`; review records
  use `proposalId`. They are currently global rather than generation-scoped.
  Their relationship to a generation must be explicitly designed before a
  pointer swap can safely represent a complete knowledge snapshot.
- Legacy migration currently writes directly to the active v13 `knowledge`
  store through repository APIs. A new migration must coordinate this import
  and every mutation path with the generation copy (serialized writes or
  verified dual-write), rather than copying a moving target.

### Implementation gate

The schema-v15 generation adapter is wired through the public `knowledgeDatabase.js`
read/write APIs and the journaled migration coordinator. The cutover remains opt-in.
`verifyShadowParity` now compares record pages, version-history pages, review proposal
pages, source counts, and optional search results against legacy stores, rather than
checking only aggregate counts. The Chromium acceptance harness has been expanded to
exercise cutover, full parity before/after streaming restore, generation write fencing,
checksum rejection, quota failure, transaction abort, and abandoned staging cleanup.
These browser checks still require a green run on the exact PR head before certification.

### Generation parity matrix (source audit)

The following matrix records the required adapter boundary, based on exported
functions and IndexedDB transaction sites in the v13 implementation. Generation
cutover remains opt-in until every row has a parity test and browser evidence.

| API group | Current entry points | Required generation behavior |
| --- | --- | --- |
| Record writes | `putKnowledgeRecords`, `putKnowledgeRecord` | Resolve the active generation and write records plus version history in the same transaction where they are currently coupled. Batched writes must pin one generation for the full call or detect activation and restart safely. |
| Record reads | `getKnowledgeRecordsByIds`, `getKnowledgePage`, `listKnowledgeRecords`, `countKnowledgeRecords` | Read one active-generation snapshot; include generation in every primary-key or index range. Return the generation with page cursors and reject/restart a continuation if its snapshot is no longer valid. |
| Record mutations | `deleteKnowledgeRecord`, `replaceKnowledgeSource`, `replaceKnowledgePack`, `removeKnowledgePack` | Scope deletes, replacement scans, version lookups, and writes to the same generation. Preserve source/pack replacement semantics and version status transitions. |
| Search | `searchKnowledgeCandidates`, `searchPretrainedKnowledgeVectors`, `searchKnowledgeVectors`, `searchKnowledgeHybridCandidates` | Bind every exact, alias, token, vector-key, and pretrained-vector-key query to the same generation. Candidate de-duplication must use the generation-scoped record identity. |
| Embedding maintenance | `rebuildPretrainedEmbeddingIndex`, `clearPretrainedEmbeddingIndex` | Pin the generation across read batches and write batches; an activation during rebuild must not write stale records into the new active generation. Keep model metadata separate from generation data unless it describes generation-specific index state. |
| Version history | `getKnowledgeVersions`, `getKnowledgeVersionPage`, `mergeKnowledgeHistory` | Define whether history is generation-owned or immutable and referenced by generation. Restore and rollback must reproduce the same visible version timeline as v13. |
| Review workflow | `getKnowledgeReviewProposals`, `getKnowledgeReviewPage`, `createKnowledgeReviewProposal`, `resolveKnowledgeReviewProposal` | Proposal reads and writes must reference the generation of their original record. Acceptance must update the same generation snapshot and preserve stale-proposal detection. |
| Metadata and lifecycle | `getKnowledgeMetadata`, `setKnowledgeMetadata`, `deleteKnowledgeDatabase` | Keep global application metadata separate from active-generation metadata. Database deletion must remove generation data and pointers without leaving an apparently valid active pointer. |

#### Transaction and snapshot rules

- Do not cache an active generation across independent operations. Resolve it inside
  the transaction that reads or mutates generation-owned data.
- For multi-transaction operations (large writes, vector rebuilds, paged reads), carry
  an explicit `generationId` snapshot. Before committing a later batch, verify that
  the snapshot is still valid; otherwise abort/restart or finish against the retained
  generation according to a documented lease policy.
- A compound generation key must preserve the current source and record identity:
  `[generationId, source, id]`. Scalar indexes can use compound generation-prefixed
  key paths. Multi-entry indexes cannot use compound key paths and must be replaced
  with IndexedDB-valid generation-scoped lookup structures.
- History and review stores cannot remain implicitly global if rollback is expected to
  restore a complete logical snapshot. The schema design must specify retention,
  uniqueness, and lookup behavior for both stores before implementation.
- Keep metadata keys such as pretrained-model readiness global unless their value is
  explicitly tied to a particular generation. Do not duplicate unrelated settings
  during generation copy.
- The first implementation PR must include a parity table-driven test covering each
  entry point above against the v13 implementation, including empty results,
  pagination boundaries, duplicate IDs, source replacement, pack replacement,
  pending/stale review transitions, and history merge behavior.

#### Scope boundary

The current implementation adds generation-owned IndexedDB stores through an additive schema-v15 upgrade. Existing v13 canonical records, version history, reviews, and restore staging remain intact as the fallback source of truth until cutover. The generation repository is now routed through the application database API behind the durable cutover metadata flag. A restartable snapshot migration and a journaled dual-write migration are implemented; the latter records legacy mutations, catches up to a high-water revision under a final write fence, verifies counts/checksum, and can atomically switch the active pointer and read-routing flag before releasing that fence. Production cutover remains disabled by default and must not be enabled until the real-browser recovery and parity acceptance matrix has been exercised.

### IndexedDB index constraint discovered during implementation planning

A compound key path cannot be combined with `multiEntry: true` in IndexedDB.
Therefore the shorthand proposal to prepend `generationId` to the existing
multi-entry indexes (`normalizedAliases`, `tokens`, `sourceTokenIds`,
`vectorKeys`, and `pretrainedVectorKeys`) is not directly implementable as written.
Do not attempt to create indexes such as
`createIndex(name, ['generationId', 'tokens'], { multiEntry: true })`; browsers
reject that schema.

Use one of these explicit designs for each multi-entry query family, and benchmark
the selected one before finalizing the additive generation schema:

1. **Dedicated inverted stores (preferred for large datasets):** create generation-
   scoped rows with scalar compound keys such as
   `[generationId, token, source, recordId]`,
   `[generationId, alias, source, recordId]`,
   `[generationId, vectorKey, source, recordId]`, and
   `[generationId, pretrainedVectorKey, source, recordId]`.
   Populate/delete these rows in the same read-write transaction as their parent
   knowledge record. Add indexes only where a different access order is measured
   to be necessary. This avoids scanning every record in a generation for token
   matching, at the cost of additional write amplification and storage.
2. **Generation-prefixed scalar values:** store scalar encoded lookup keys in
   separate arrays/fields and use multiEntry indexes on those scalar values. This
   must use an unambiguous, versioned encoding and prove correct range/prefix
   behavior for arbitrary Unicode and delimiter characters. Do not concatenate
   unescaped user text into compound-key strings.
3. **Generation scan fallback:** use a generation-scoped source/category/pack index
   and filter token/alias/vector candidates in memory only as a measured fallback.
   This is not acceptable for million-record search unless browser benchmarks show
   bounded latency and memory.

The schema review must enumerate every query currently backed by each multi-entry
index and map it to its replacement. Acceptance tests must include duplicate tokens,
multiple aliases, overlapping vector keys, generation isolation, and record update
cleanup (old inverted rows removed, new rows inserted atomically). The baseline and
candidate benchmark must include index build time, additional storage, write
throughput, and search p95 so the index design is evaluated end-to-end.



### Additive schema-v15 physical layout (created by the production versionchange migration)

`generationIndexing.js` defines the generation stores and lifecycle used by the additive v15 versionchange migration. The legacy v13 stores remain intact as the fallback source of truth. Application reads and writes are connected through the database routing layer but continue to use v13 unless the durable cutover flag is explicitly enabled. The native Chromium adapter smoke and historical one-million-record benchmark are not substitutes for the still-required end-to-end migration, recovery, and API-parity acceptance on the exact follow-up commit.

#### Generation-owned stores

| Store | Primary key | Required indexes / purpose |
| --- | --- | --- |
| `knowledgeGenerations` | `generationId` | Manifest: state (`building`, `ready`, `active`, `retained`, `deleting`), schema/data format, creation time, record/source counts, history counts, checksum, and parent generation. |
| `knowledgeByGeneration` | `[generationId, source, id]` | `[generationId, source]`; `[generationId, normalizedQuestion, source]`; `[generationId, categoryId, source]`; `[generationId, packId, source]`; `[generationId, status, source]`. This is the canonical record store. |
| `knowledgeTokenLookup` | `[generationId, token, source, recordId]` | Primary-key range supports generation + token + optional source lookup. Rows are derived from the canonical record's unique normalized token set. |
| `knowledgeAliasLookup` | `[generationId, alias, source, recordId]` | Generation-scoped exact/alias lookup; one row per unique normalized alias. |
| `knowledgeVectorLookup` | `[generationId, vectorKey, source, recordId]` | Offline lexical/subword vector candidate lookup; one row per unique vector key. |
| `knowledgePretrainedVectorLookup` | `[generationId, vectorKey, source, recordId]` | Pretrained embedding candidate lookup; one row per unique pretrained vector key. |
| `knowledgeVersionsByGeneration` | `[generationId, source, recordId, versionId]` | `[generationId, source, recordId]`; preserves the current per-record version timeline within a generation. |
| `knowledgeReviewsByGeneration` | `[generationId, proposalId]` | `[generationId, status]`; `[generationId, source, recordId]`; proposal decisions belong to the snapshot they were made against. |

Each inverted store also requires a non-unique secondary index named
`record` with key path `recordKey`. Every posting row stores
`recordKey: [generationId, source, recordId]`. The primary key is ordered for
term-to-record lookup, while this secondary index is ordered for efficient
record-to-postings cleanup. Without it, deleting an old record's postings would
require scanning all terms in the generation and defeat the purpose of the
inverted stores.

`src/infrastructure/database/generationIndexing.js` defines the physical stores, deterministic posting-row shape, `GenerationKnowledgeRepository`, and lifecycle manager for ready/active/retained generations. The repository remains separate from application callers, so v13 behavior is still authoritative. Native Chromium smoke coverage includes IndexedDB schema upgrade, posting replacement, generation isolation, lifecycle activation/rollback, selected history/review operations, source/pack replacement, pack removal, and page continuation. This is not complete v13 API parity, a data-copy migration, or a production read/write cutover.

The lifecycle manager stores the active pointer as one metadata row under `knowledge:active-generation`, containing the active `generationId` and pointer revision. It atomically updates the pointer and manifest state, retains the previous generation, and supports rollback to a retained generation. Repository write transactions now read the manifest in the same transaction and abort unless the generation is `building`; ready, active, and retained generations are immutable snapshots. The compatibility metadata setter rejects the reserved active-pointer key so it cannot corrupt lifecycle state. This lifecycle API is currently exercised by tests but is not yet used by production readers/writers.

#### Existing API-to-index mapping

The adapter must preserve these current v13 behaviors; this table is the
minimum query audit for the generation implementation.

| Current API / operation | Current v13 access pattern | Generation adapter access |
| --- | --- | --- |
| `getKnowledgeRecordsByIds`, `putKnowledgeRecord`, `deleteKnowledgeRecord` | Canonical primary key `[source, id]` | Canonical primary key `[generationId, source, id]` |
| Exact question search | `normalizedQuestionSource` | Canonical index `[generationId, normalizedQuestion, source]` |
| Alias candidate search | `normalizedAliases` multiEntry | Alias posting store, keyed by generation + alias |
| Token candidate search | `tokens` / `sourceTokenIds` multiEntry | Token posting store, keyed by generation + token; apply source filter within the key range |
| `getKnowledgePage` query mode | Count and page through rarest `sourceTokenIds` prefix, then verify full normalized text | Token posting lookup for the selected rarest token, then fetch canonical records by compound primary key and preserve the existing full-text verification and cursor semantics |
| `listKnowledgeRecords` query mode | Repeatedly pages through `getKnowledgePage` candidates | Same candidate stream and offset/limit behavior; do not replace it with a full canonical-store scan |
| Source listing/replacement/count | `source` index | Canonical `[generationId, source]` index |
| Pack replace/remove | `packId` index plus source/record history lookup | Canonical `[generationId, packId, source]` index plus generation-scoped version lookup |
| Offline vector candidate search | Count and fetch by `vectorKeys` | Vector posting store; fetch canonical records by compound primary key |
| Pretrained vector candidate search | Count and fetch by `pretrainedVectorKeys` | Pretrained-vector posting store; fetch canonical records by compound primary key |
| Embedding rebuild/clear | Ordered canonical-store batches by `[source, id]` | Generation-pinned ordered batches by `[generationId, source, id]`; write derived rows with the record in the same transaction |
| Version history | `sourceRecord` index; global primary-key cursor for history page | `[generationId, source, recordId]` lookup; generation-pinned cursor for history page |
| Review queue | `status`, `sourceRecord`, and proposal-ID cursor | `[generationId, status]`, `[generationId, source, recordId]`, and generation-pinned proposal-ID cursor |
| Metadata | Global `metadata` key/value store | Keep operational metadata global; generation identity and integrity belong in the generation manifest and active pointer |

The search adapter must preserve candidate identity de-duplication, approved-status
filtering, source filtering, tie-breaking, candidate limits, and final ranking.
A new index is not parity merely because it returns some matching records.

#### Index row invariants

- Every canonical record mutation and its derived lookup-row mutations commit in
  the same transaction. A failed write must not leave stale token/alias/vector rows.
- Normalize and de-duplicate each token, alias, and vector key before inserting
  rows. The compound primary key prevents duplicate rows for the same
  generation/key/source/record tuple.
- Updating a record first removes all old derived rows for its exact
  `generationId + source + recordId`, then inserts the new derived rows and
  replaces the canonical record in the same transaction.
- Deleting or replacing a source/pack removes canonical records and all their
  lookup rows in one transaction. No global cursor scan across unrelated
  generations is permitted.
- `sourceTokenIds` should not be copied as an opaque generation-prefixed string
  index. Its current identity is derivable from the token lookup tuple; confirm
  every caller during the query audit before removing the legacy field.
- Keep the existing multi-entry indexes out of the generation canonical store.
  IndexedDB rejects compound key paths with `multiEntry: true`; the lookup stores
  deliberately use scalar compound primary keys instead.

#### Version, review, and pointer semantics

A generation is a complete logical snapshot: canonical knowledge, version
history, and review proposals are copied and validated together. Version IDs and
proposal IDs remain unchanged when copied, but their primary keys include the
generation. This allows the same immutable history item to exist in both the
active and retained generations without cross-generation collisions.

A review proposal is valid only for the generation containing its original
record/version. Accepting a proposal must update the canonical record, its
derived lookup rows, and the proposal status in one transaction against the same
generation snapshot. If that generation is no longer active, reject as stale
rather than applying it to the newly activated generation.

The migration must not copy a moving v13 source. The initial v13 copy should run
while writes are serialized through a migration gate, or use a journaled
dual-write protocol with a replayable high-water mark. A vague promise to
"dual-write" is insufficient: the implementation must prove that each
acknowledged mutation is represented exactly once in the candidate generation
before marking its manifest `ready`.

#### Remaining API parity acceptance before production cutover

`GenerationKnowledgeRepository` exposes routed CRUD, indexed search, source/pack,
version/review, and embedding-maintenance operations. Its constructor pins an explicit
generation ID and paged reads carry that snapshot. `verifyShadowParity` compares
canonical record content/order, version timelines, review proposal content/order, source
counts, and optional candidate identities. Search ranking, embedding maintenance,
metadata semantics, and all mutation permutations remain additional acceptance areas.

The schema-v15 stores are registered additively while the v13 source stores remain available. The current code now includes restartable snapshot migration with revision-aware checkpoints, a replayable journaled dual-write coordinator, generation-aware routing across the database API, pointer activation/rollback, integrity verification, generation-based streaming/staged restore, and startup rollback to a verified retained generation. If startup integrity verification and rollback both fail, bootstrap now fails closed and preserves generation routing instead of switching to potentially stale legacy stores. The public production cutover coordinator requires a fresh journaled migration and keeps the legacy write fence through pointer activation and routing-flag commit, closing the race where an acknowledged legacy write could otherwise land between journal cleanup and cutover. These paths are implemented but are not certified complete until browser recovery, full API parity, and post-change benchmark evidence are attached to the exact commit.



## Project handover and acceptance status

The repository is constrained to **44 project files plus the existing `.gitignore`** (45 tracked blobs total) and **one Markdown document (`README.md`)**. Do not add files; keep future documentation in this file unless the owner changes that constraint.

| Delivery item | Current state | Acceptance evidence still required |
| --- | --- | --- |
| Repository shape | 44 project files plus the existing .gitignore (45 tracked blobs); README.md is the only Markdown file | Re-check the recursive Git tree before handover; add no files |
| Dark/Light UI refresh | Theme tokens, light-mode sidebar contrast, and streaming stop-action contrast fixes are committed; responsive Chromium smoke passed on HEAD `0d02524` | Manual visual inspection on physical desktop/mobile devices remains useful |
| Production schema | Additive IndexedDB schema v15 creates generation stores and preserves legacy v13 stores | Real Chromium upgrade/recovery evidence for v13 fixtures, blocked upgrade, interrupted upgrade, quota and corruption |
| Generation repository | Application database APIs now route reads/writes through an explicit generation snapshot when the cutover flag is active; legacy remains the default | Table-driven parity for every public v13 API, including ordering, counts, ranking, pagination, metadata, history/review and edge cases |
| Generation migration | Restartable snapshot copy and journaled dual-write/high-water replay are implemented with bounded checkpoints and final write fencing | Exercise restart at every checkpoint, lease expiry, quota failure, journal replay/reconcile, checksum failure and activation boundary in real Chromium |
| Dual-write consistency | Legacy mutation transactions advance a durable revision and append replayable journal entries; unknown/unreplayable operations trigger full reconciliation; final catch-up holds the cross-tab write barrier | Prove each writer is covered and that concurrent acknowledged writes are present exactly once after cutover; verify journal cleanup/restart behavior |
| Generation read cutover | Generation-aware readers/writers and guarded cutover/rollback APIs are implemented; cutover defaults to legacy and requires a fresh journaled migration | Complete shadow parity and multi-tab recovery tests before enabling in production; verify startup rollback after failures both before and after pointer switch |
| Qwen2.5 inference | Real Chromium worker inference passed on HEAD `0d02524` using `onnx-community/Qwen2.5-0.5B-Instruct` revision `22942cb`; WASM `q4` fallback completed 141 generated characters in 29.87 s. Artifact `qwen25-browser-inference.json` is attached to benchmark run `47358439396` | WebGPU was not selected in this CI environment; verify WebGPU separately on supported hardware if it is a release requirement |
| Pretrained embeddings | Real Chromium online and offline validation passed on HEAD `0d02524` using `onnx-community/granite-embedding-97m-multilingual-r2-ONNX` (384 dimensions); offline validation blocked external network and loaded the cached model successfully. Artifact is included in run `47358439396` | Repeat through the integrated production migration/read path; current evidence validates embedding retrieval, not the production cutover |
| Chromium 1M benchmark | Real Chromium completed one 100k warm-up plus three measured runs of exactly 1,000,000 synthetic Q&A records on HEAD `0d02524`; backup/restore included in all measured runs. Median: write 136.86 s (7,307 records/s), count 49.4 ms, first page 4.2 ms, random read-100 5.8 ms, lexical 52.8 ms, offline vector 228.9 ms, hybrid 275.8 ms, backup export 52.05 s, full restore 294.26 s. All three restored 1,000,000 records; root checksum `36f1b98c...01cd4a5` matched in all runs and sample integrity passed. Artifact: run `47358439396` | Repeat on a final post-migration build with production-shaped data; current fixture is explicitly synthetic and used a 16 GiB Chromium quota override |
| Backup/restore recovery | Generation restore uses both cross-tab write leases, bounded renewal through checksum scans, atomic pointer/cutover/restore metadata, and source-scoped history replacement; Chromium cases were added for quota, corruption, transaction abort, and abandoned staging | Await a green Chromium run on the exact PR head; add explicit two-tab concurrent-writer and process-termination runs |
| API parity | `verifyShadowParity` compares canonical records, complete version/review pages, and per-source counts; the Node suite covers generation lexical/hybrid/vector ranking, review accept/stale transitions, embedding index maintenance, metadata, and source/pack isolation | A green Chromium run on the exact PR head is still required; extend real-browser parity to every public mutation and multi-tab edge case before enabling production cutover |
| Merge to main | PR #22 was merged into `main` as `8a42221`; current `main` HEAD is `c2db043` | Keep follow-up work on a separate branch and merge only after the remaining acceptance evidence is green |

**Handover rule:** legacy v13 stores remain the fallback and generation cutover stays opt-in. Do not claim backup/restore recovery or complete API parity until the expanded Chromium acceptance workflow passes on the exact PR head and the remaining search-ranking, review-resolution, embedding-maintenance, metadata, and source/pack edge cases are covered.