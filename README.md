# Trợ lý AI An Toàn Giao Thông – Demi

Ứng dụng React + Vite tư vấn một số chủ đề an toàn giao thông Việt Nam từ kho Q&A tĩnh tại `src/data/trafficSafetyData.json`.

**Giới hạn quan trọng:** đây là chatbot tra cứu dữ liệu cục bộ, không phải mô hình AI được huấn luyện. Bot không bao quát toàn bộ pháp luật và không được tự suy diễn khi không tìm thấy câu trả lời đủ phù hợp. Thông tin pháp lý trong kho cần được đối chiếu văn bản chính thức trước khi áp dụng; ứng dụng không thay thế tư vấn pháp lý.

## Yêu cầu và chạy dự án

Yêu cầu Node.js 22.12 trở lên.

```bash
npm ci --legacy-peer-deps
npm run dev
```

Các lệnh kiểm tra:

```bash
npm run lint
npm test
npm run typecheck
npm run build
npm run test:embedding:browser
npm run benchmark:knowledge:browser
npm run preview
```

ESLint kiểm tra JavaScript/JSX trong `src` và JavaScript/MJS trong `scripts`; TypeScript/TSX được kiểm tra riêng bằng TypeScript 7 qua `npm run typecheck`. TypeScript 6 được giữ làm runtime tương thích cho plugin ESLint React; script typecheck gọi compiler TypeScript 7 riêng.

## Chatbot và học kiến thức

### Dạy bot

Cú pháp:

```text
/learn [câu hỏi] | [câu trả lời]
```

Ví dụ:

```text
/learn Xe máy vượt đèn đỏ bị phạt bao nhiêu? | Mức phạt theo quy định...
```

- Bot tự trích xuất keywords tiếng Việt từ câu hỏi.
- Kiến thức người dùng dạy được ghi chính vào IndexedDB của trình duyệt hiện tại với trạng thái `approved`; localStorage chỉ còn là bản sao tương thích và phương án dự phòng trong giai đoạn chuyển đổi.
- Kiến thức người dùng dạy được sử dụng ngay và được gắn nhãn riêng khi trả lời, không bị trình bày như nguồn pháp luật đã xác minh.
- Nếu câu hỏi tương đương đã có, bot cập nhật câu trả lời thay vì tạo bản ghi trùng.
- Khi bot chưa biết câu trả lời, nhấn **Dạy bot câu này** để điền sẵn câu hỏi gốc và lệnh `/learn`; câu trả lời vẫn để trống để người dùng tự nhập.
- Nếu câu hỏi chỉ gần giống hoặc thiếu phạm vi pháp lý, bot yêu cầu làm rõ thay vì đoán.

### Backup và khôi phục toàn bộ

- **Export Backup** tạo một tệp `demi-backup.json` duy nhất gồm dữ liệu Q&A gốc đang dùng, kiến thức đã học và kho tùy chỉnh đọc trực tiếp từ IndexedDB, hội thoại, câu hỏi chưa biết, lịch sử học và cài đặt.
- Backup có `format` và `schemaVersion`; khi import, Demi kiểm tra cấu trúc và phiên bản trước khi hiển thị xác nhận.
- Khôi phục thay thế dữ liệu hiện tại bằng backup đã chọn. Demi cập nhật IndexedDB trước, sau đó ghi phần dữ liệu tương thích vào localStorage; nếu một bước lưu thất bại, ứng dụng cố gắng khôi phục dữ liệu IndexedDB trước đó.
- Dữ liệu gốc trong backup chỉ được khôi phục cho phiên hiện tại. Khi tải lại trang, ứng dụng dùng `trafficSafetyData.json` được triển khai cùng phiên bản mới nhất, không dùng snapshot cũ trong localStorage.
- Backup được xử lý hoàn toàn trong trình duyệt, không tải lên máy chủ.

### Quản lý kiến thức

Mở nút **Học tập** trên giao diện để:

- Tìm kiếm kiến thức (hỗ trợ tìm không dấu).
- Sửa hoặc xóa từng kiến thức.
- Xóa toàn bộ kiến thức đã học và câu hỏi chưa biết sau xác nhận.
- Xem câu hỏi chưa biết và lịch sử học.
- Xóa từng mục lịch sử hoặc xóa toàn bộ lịch sử sau khi xác nhận; thao tác này không xóa kiến thức đã học hay câu hỏi chưa biết.
- Khôi phục snapshot trước một thay đổi khi snapshot còn được lưu.
- Xem số lượt học đã ghi nhận.

Dữ liệu học, câu hỏi chưa biết, lịch sử và bộ đếm lượt học lưu cục bộ trên trình duyệt. Dữ liệu không tự đồng bộ giữa các thiết bị hoặc trình duyệt. Nếu xóa dữ liệu trang web hoặc đổi trình duyệt, dữ liệu localStorage có thể không còn.

## Import và Export

Có thể dùng các nút **Import** và **Export** trên giao diện.

- **Import:** chọn JSON có cấu trúc tương thích với `trafficSafetyData.json`. Ứng dụng kiểm tra `suggestedQuestions`, `legalSources`, `qaData`, URL nguồn và ngày hiệu lực, sau đó nhập các bản ghi Q&A thành dữ liệu tùy chỉnh cục bộ. Metadata root (ví dụ `legalSources` và `suggestedQuestions`) vẫn lấy từ JSON đang đóng gói trong ứng dụng; muốn thay đổi chúng, hãy cập nhật file nguồn trong repository.
- **Export:** hợp nhất dữ liệu Q&A gốc với kiến thức học và các mục tùy chỉnh. File tải xuống có tên `trafficSafetyData.json`; cấu trúc root, metadata gốc và các trường mở rộng của bản ghi Q&A hiện có được giữ nguyên.
- Trước khi tải, ứng dụng hiển thị số bản ghi gốc, đã học, mới thêm, trùng, xung đột và tổng sau hợp nhất.
- Xung đột câu trả lời không bị ghi đè tự động. Người dùng phải chọn giữ bản ghi hiện tại, dùng bản ghi đã học hoặc bỏ qua. Nếu phạm vi pháp lý khác nhau (ví dụ xe máy và ô tô), lựa chọn bản ghi đã học sẽ giữ thành mục riêng thay vì ghi đè câu trả lời rộng hơn.

### Đưa dữ liệu đã học lên GitHub

1. Export JSON và kiểm tra lại nội dung, đặc biệt là mức phạt và ngày hiệu lực.
2. Thay nội dung `src/data/trafficSafetyData.json` bằng file đã kiểm tra.
3. Chạy `npm test`, `npm run typecheck`, `npm run build`.
4. Commit và push lên nhánh làm việc; mở Pull Request vào `main`.
5. Chỉ merge sau khi review và GitHub Actions đều xanh.

Học bằng `/learn` chỉ ghi dữ liệu vào trình duyệt; nó không tự sửa repository hoặc triển khai website.

## Dữ liệu pháp lý

Kho dữ liệu có tham chiếu Nghị định 168/2024/NĐ-CP, Luật 36/2024/QH15, Luật 118/2025/QH15 và Nghị định 238/2026/NĐ-CP. Các nguồn được liệt kê trong trường `legalSources` của JSON. Văn bản có thể được sửa đổi tiếp; cần kiểm tra ngày hiệu lực và văn bản mới nhất trước khi sử dụng thông tin xử phạt.

## Kho kiến thức cục bộ mở rộng

Demi không dùng backend. Chỉ mục tìm kiếm mới được lưu trong IndexedDB và truy vấn bằng Web Worker; ứng dụng vẫn có phương án dự phòng bằng engine hiện tại nếu IndexedDB hoặc Worker không khả dụng.

### Cài gói kiến thức offline

Một gói gồm hai tệp:
- `<pack-id>.manifest.json`: schema version, pack ID, locale, category, số bản ghi và SHA-256.
- `<pack-id>.jsonl`: mỗi dòng là một bản ghi JSON độc lập.

Trong giao diện, chọn **Gói kiến thức** và chọn đồng thời hai tệp. Demi xác minh checksum, số bản ghi, trạng thái xuất bản, mức tin cậy, nguồn gốc và giấy phép trước khi cài. Mỗi pack được namespace ID theo pack ID và có thể thay thế riêng mà không xóa các pack khác.

### Tạo gói từ dữ liệu đã biên tập

Yêu cầu Node.js 22:

```bash
npm run knowledge:pack -- ./knowledge-source.json communication.vi vi communication ./public/knowledge-packs
```

Tệp đầu vào là mảng JSON hoặc object có thuộc tính `records`. Mỗi bản ghi phải có:
- `id`, `title` hoặc `question`, `content` hoặc `answer`.
- `status: "published"` sau kiểm duyệt.
- `trustLevel: "curated"` hoặc `"source_verified"`.
- `provenance.type`, `provenance.reference`, `provenance.license`.

Builder từ chối ID trùng, nội dung trùng sau chuẩn hóa và bản ghi thiếu provenance/giấy phép. Một pack hỗ trợ tối đa 20.000 bản ghi và được xác minh bằng SHA-256.

### Kho kiến thức learned và custom trên IndexedDB

Hai repository `src/storage/learnedKnowledgeRepository.js` và `src/storage/customKnowledgeRepository.js` quản lý dữ liệu cá nhân trên IndexedDB:
- Tự động di trú `custom_learned` và `demi_atgt_custom_knowledge_v1` cũ từ localStorage một lần; trạng thái di trú được lưu riêng trong object store metadata.
- Quá trình di trú chỉ bổ sung ID còn thiếu, không ghi đè bản ghi IndexedDB đã có.
- Có API đọc theo trang, duyệt toàn bộ khi xuất backup, thay thế nguồn khi import/restore và đếm số bản ghi theo nguồn.
- Learned tiếp tục hỗ trợ thêm, sửa, xóa từng bản ghi; custom được thay thế theo lô khi nhập dữ liệu.
- IndexedDB là nơi lưu chính; localStorage còn là bản sao tương thích và phương án dự phòng khi khởi động.
- Backup đọc learned/custom trực tiếp từ IndexedDB thay vì phụ thuộc bản sao localStorage.

### API phân trang kho kiến thức

Lớp IndexedDB cung cấp `getKnowledgePage({ source, afterId, limit, query })` để đọc theo keyset cursor:
- Mỗi trang tối đa 200 bản ghi; mặc định 50.
- `nextCursor` là ID cuối trang; truyền lại làm `afterId` để đọc trang kế tiếp.
- Không cần tải toàn bộ nguồn dữ liệu vào bộ nhớ để duyệt tuần tự.
- `listKnowledgeRecords` vẫn hỗ trợ offset cho tác vụ nhỏ/kiểm thử; với kho lớn nên dùng `getKnowledgePage`.

### Giới hạn hiện tại cần biết

- Chỉ mục IndexedDB và tìm kiếm Worker đã được tích hợp; đây chưa phải triển khai hoàn tất cho một triệu bản ghi.
- Learned/custom đã chuyển sang IndexedDB, nhưng giao diện quản lý vẫn nhận danh sách đã tải vào bộ nhớ thay vì truy vấn phân trang trực tiếp. Backup schema và các thao tác tương thích localStorage vẫn còn giới hạn kích thước cần nâng cấp riêng.
- Tìm kiếm kết hợp chỉ mục token, pretrained Vector Search và feature-hashing dự phòng. Trong mục **Học tập**, chọn **Tải và cài mô hình** để tải Granite Embedding 97M Multilingual R2 ONNX INT8 (384 chiều, khoảng 98 MB weights) và tạo chỉ mục vector. Model chạy trong trình duyệt qua Transformers.js/ONNX Runtime, được lưu trong Cache Storage; sau khi cache hoàn tất có thể suy luận không cần mạng. Chọn **Gỡ mô hình** để xóa cache model và chỉ mục vector pretrained; kiến thức không bị xóa, Hybrid Search tiếp tục dùng chỉ mục token và feature-hashing dự phòng.
- Streaming backup/restore kiến thức dùng NDJSON theo chunk, SHA-256 từng chunk và checksum chain. Restore xác minh toàn bộ trước, ghi staging theo batch và thay kho đang hoạt động trong một IndexedDB transaction nguyên tử. Nếu transaction abort, dữ liệu cũ được giữ nguyên.
- Hai nút **Export Streaming / Import Streaming** chỉ xử lý kho kiến thức IndexedDB; chúng không bao gồm hội thoại hoặc cài đặt localStorage. Export streaming cần trình duyệt hỗ trợ File System Access API (Chrome/Edge mới). Backup JSON cũ vẫn dành cho dữ liệu ứng dụng tổng hợp.
- Workflow `.github/workflows/browser-benchmark.yml` chạy Playwright trên Chromium thật (không dùng fake-indexeddb) để kiểm tra model pretrained, chặn mạng sau khi tải để xác nhận chạy offline, sau đó benchmark IndexedDB mục tiêu một triệu bản ghi: ghi theo batch, đếm, phân trang, đọc ngẫu nhiên, tìm kiếm, heap và quota. Artifact JSON ghi rõ số bản ghi thực ghi được và lỗi quota; chỉ kết luận đạt một triệu khi `completed: true`.
- Mô hình pretrained được tải lần đầu từ Hugging Face và cache cục bộ của trình duyệt; không có backend hoặc cloud database. Mô hình dùng giấy phép Apache 2.0. Tệp model cache chiếm thêm dung lượng trình duyệt; người dùng cần đủ quota.

## Triển khai GitHub Pages

Workflow nằm tại `.github/workflows/main.yml`. Pull Request chạy kiểm thử, kiểm tra kiểu và build; triển khai chỉ chạy theo điều kiện workflow trên nhánh `main` hoặc thao tác thủ công được cấu hình.

Trong GitHub, vào **Settings → Pages** và chọn **GitHub Actions** làm nguồn triển khai. Không cần API key, backend hoặc dịch vụ AI bên ngoài.
