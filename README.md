# Demi — Trợ lý AI đa lĩnh vực

Demi là ứng dụng trợ lý AI chạy trong trình duyệt, kết hợp kho kiến thức do người dùng quản lý, tìm kiếm lai và mô hình ngôn ngữ sinh văn bản tùy chọn.

## Kiến trúc

Demi có hai hệ thống độc lập:

- **Knowledge Engine:** tìm kiếm trong dữ liệu đã cài, dữ liệu do người dùng dạy, chỉ mục văn bản và embedding.
- **LLM Engine:** dùng Transformers.js để nạp model ONNX và sinh câu trả lời trong Web Worker riêng.

Luồng chat tìm kiếm tri thức trước. Câu trả lời có độ tin cậy cao được trả về trực tiếp; câu hỏi mở hoặc kết quả chưa đủ phù hợp có thể chuyển sang LLM nếu người dùng đã nạp model. Khi model chưa được nạp, Demi vẫn giữ chức năng tìm kiếm và trả lời từ kho kiến thức. Trường hợp có nguy cơ nhầm phạm vi, Demi ưu tiên hỏi lại thay vì đoán.

## Tính năng

- Hỗ trợ nhiều lĩnh vực; dữ liệu an toàn giao thông vẫn được giữ như một bộ kiến thức chuyên biệt.
- Chuẩn hóa tiếng Việt, token Unicode, so khớp ký tự n-gram và xếp hạng ứng viên.
- Tìm kiếm lai bằng chỉ mục token, embedding pretrained tùy chọn và phương án dự phòng.
- Nạp model hội thoại Qwen2.5 0.5B Instruct thông qua Transformers.js.
- Tách LLM khỏi Main Thread bằng Worker riêng; thử WebGPU và chuyển sang WASM khi cần.
- Streaming token, nút dừng, giới hạn lịch sử hội thoại và tự giải phóng model sau thời gian không hoạt động.
- Quản lý riêng model hội thoại và model embedding; gỡ model hội thoại không chủ đích xóa chỉ mục tìm kiếm.
- Nhập/xuất kiến thức, backup/restore, streaming backup và cài gói kiến thức có kiểm tra metadata.

## Giới hạn hiện tại

- Model hội thoại là tùy chọn và hiện danh mục mới có một model 0.5B. Chưa bật các tier 1.5B/3B khi chưa xác minh artifact, mức dùng RAM và chất lượng trên trình duyệt.
- Model nhỏ không tương đương các dịch vụ AI quy mô lớn. Chất lượng, tốc độ và khả năng chạy phụ thuộc thiết bị, trình duyệt, backend và dữ liệu tham khảo.
- Model cần tải tài nguyên ở lần đầu; sau đó trình duyệt có thể tái sử dụng cache. Dữ liệu cache có thể bị trình duyệt xóa khi thiếu dung lượng hoặc theo cài đặt người dùng.
- Service Worker lưu app shell và các tài nguyên JS/CSS/WASM cùng origin sau lần truy cập đầu; cache có thể bị trình duyệt dọn và không bảo đảm khởi chạy nếu chưa từng mở ứng dụng khi có mạng.
- ChatbotEngine là bộ máy truy xuất và xếp hạng, không tự tạo kiến thức. LLM có thể trả lời sai; cần kiểm chứng thông tin quan trọng.
- Không có API AI cloud hoặc yêu cầu API key trong kiến trúc hiện tại.

## Chạy dự án

Yêu cầu Node.js 22.12 trở lên.

```bash
npm ci --legacy-peer-deps
npm run dev
```

## Kiểm tra chất lượng

```bash
npm run lint
npm test
npm run typecheck
npm run build
npm run test:embedding:browser
npm run benchmark:knowledge:browser
```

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

## Ứng dụng cài đặt và lưu trữ

- PWA manifest và Service Worker hỗ trợ cài ứng dụng, cache trang chính cùng tài nguyên cùng origin.
- Điều hướng dùng mạng trước, sau đó dùng bản trang chính đã cache khi không có kết nối.
- Tệp model tải từ máy chủ model được quản lý riêng bằng Browser Cache của Transformers.js; Service Worker không xóa hoặc thay thế cache này.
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

Workflow GitHub Actions nằm trong `.github/workflows`. Chỉ merge khi lint, test, typecheck, build và các kiểm thử liên quan đã hoàn tất thành công. Benchmark tải model thật nên được tách khỏi CI thông thường để tránh tải tài nguyên lớn trong mỗi lần push.
