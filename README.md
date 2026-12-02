# Demi — Trợ lý AI Offline đa lĩnh vực

Demi là ứng dụng trợ lý AI ưu tiên chạy cục bộ trên trình duyệt. Dự án kết hợp bộ máy truy xuất kiến thức, tìm kiếm văn bản, tìm kiếm vector tùy chọn, kho kiến thức do người dùng quản lý và các gói kiến thức offline.

**Giới hạn minh bạch:** chatbotEngine là hệ thống truy xuất và xếp hạng câu trả lời từ dữ liệu đã có, không phải mô hình ngôn ngữ tổng quát được huấn luyện từ đầu. Khi chưa có nội dung phù hợp, Demi cần nói rõ chưa biết thay vì tự tạo sự thật. Muốn có khả năng sinh câu trả lời mở rộng, cần cài một mô hình ngôn ngữ cục bộ tương thích và tài nguyên phần cứng phù hợp; không có API cloud trong kiến trúc này.

## Điểm chính

- Hỗ trợ kho kiến thức nhiều lĩnh vực; dữ liệu an toàn giao thông được giữ lại như một bộ kiến thức chuyên biệt.
- Chuẩn hóa tiếng Việt, trích xuất token Unicode và so khớp ký tự n-gram để không phụ thuộc hoàn toàn vào danh sách cụm từ ghép cố định.
- Giữ các bộ lọc phạm vi riêng của dữ liệu pháp lý giao thông để tránh ghép nhầm xe, hành vi, năm hoặc phủ định.
- Kiến thức học, kho tùy chỉnh, lịch sử và chỉ mục lưu trong trình duyệt bằng IndexedDB/localStorage.
- Tìm kiếm lai gồm chỉ mục token, embedding pretrained tùy chọn và feature hashing dự phòng.
- Hỗ trợ nhập/xuất kiến thức, backup/restore, streaming backup và cài gói kiến thức đã xác minh.
- Không cần API key hoặc backend AI bên ngoài.

## Chạy dự án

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
```

## Cách Demi trả lời

1. Tìm câu trả lời chính xác trong kho kiến thức đã cài.
2. Nếu không có kết quả chính xác, xếp hạng ứng viên bằng token Unicode, ký tự n-gram và chỉ mục tìm kiếm có sẵn.
3. Với câu hỏi có rủi ro nhầm phạm vi, yêu cầu người dùng làm rõ.
4. Nếu độ phù hợp thấp, trả lời chưa có dữ liệu thay vì bịa thông tin.

N-gram ký tự giúp so khớp từ vựng đa dạng mà không cần khai báo thủ công từng cụm ghép. Nó không tự tạo kiến thức và không thay thế mô hình ngôn ngữ sinh.

## Dạy kiến thức

Cú pháp:

```text
/learn [câu hỏi] | [câu trả lời]
```

Ví dụ:

```text
/learn JavaScript là gì? | JavaScript là ngôn ngữ lập trình thường dùng để xây dựng ứng dụng web.
```

Kiến thức được lưu cục bộ trên trình duyệt hiện tại. Nó không tự động sửa repository và không đồng bộ sang thiết bị khác. Hãy dùng chức năng Export/Backup để sao lưu.

## Gói kiến thức offline

Một gói gồm manifest JSON và dữ liệu JSONL. Builder:

```bash
npm run knowledge:pack -- ./knowledge-source.json programming.vi vi programming ./public/knowledge-packs
```

Mỗi bản ghi cần ID, nội dung, trạng thái xuất bản, provenance và giấy phép. Giao diện cài gói sẽ kiểm tra cấu trúc, checksum, số bản ghi và metadata trước khi đưa vào kho.

## Embedding pretrained

Trong mục Học tập, người dùng có thể tải/cài mô hình embedding đa ngôn ngữ để tạo chỉ mục vector. Lần đầu tải mô hình cần kết nối mạng; sau khi cache hoàn tất, suy luận embedding có thể chạy offline. Đây là mô hình embedding phục vụ tìm kiếm, không phải mô hình hội thoại sinh văn bản.

## Riêng tư và giới hạn offline

- Hội thoại và kiến thức cá nhân lưu trên thiết bị/trình duyệt.
- Ứng dụng không gửi prompt tới dịch vụ AI cloud.
- Một số tài nguyên (ví dụ model embedding) có thể cần tải lần đầu. Muốn xác minh offline thực tế, hãy tải/cài model trước, sau đó chặn mạng và kiểm thử.
- Không dùng Google Fonts từ CDN trong trang khởi động; giao diện dùng font hệ thống/fallback để tránh phụ thuộc mạng.
- Xóa dữ liệu trang web có thể làm mất kiến thức chưa backup.
- Mức độ trả lời phụ thuộc nội dung trong các gói đã cài; “offline” không có nghĩa là biết toàn bộ kiến thức nhân loại.

## An toàn dữ liệu

Kiến thức do người dùng tự dạy được gắn nguồn riêng và không mặc nhiên là thông tin đã kiểm chứng. Đối với pháp luật, y tế, tài chính và các quyết định quan trọng, cần xác minh từ nguồn có thẩm quyền. Bộ dữ liệu giao thông cũ vẫn được giữ nguyên trong repository để đối chiếu và duy trì kiến thức chuyên ngành.

## Triển khai

Workflow GitHub Actions nằm trong `.github/workflows`. Hãy chạy lint, test, typecheck và build trên nhánh tính năng trước khi mở Pull Request vào `main`. Không merge khi CI chưa xanh.
