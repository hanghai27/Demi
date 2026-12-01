# Trợ lý AI An Toàn Giao Thông – Demi

Ứng dụng React + Vite tư vấn một số chủ đề an toàn giao thông Việt Nam từ kho Q&A tĩnh tại `src/data/trafficSafetyData.json`.

**Giới hạn quan trọng:** đây là chatbot tra cứu dữ liệu cục bộ, không phải mô hình AI được huấn luyện. Bot không bao quát toàn bộ pháp luật và không được tự suy diễn khi không tìm thấy câu trả lời đủ phù hợp. Thông tin pháp lý trong kho cần được đối chiếu văn bản chính thức trước khi áp dụng; ứng dụng không thay thế tư vấn pháp lý.

## Yêu cầu và chạy dự án

Yêu cầu Node.js 22.12 trở lên.

```bash
npm install
npm run dev
```

Các lệnh kiểm tra:

```bash
npm test
npm run typecheck
npm run build
npm run preview
```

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
- Kiến thức được lưu trong localStorage của trình duyệt hiện tại với trạng thái `approved`; không cần URL, nguồn hay điều khoản để học.
- Kiến thức người dùng dạy được sử dụng ngay và được gắn nhãn riêng khi trả lời, không bị trình bày như nguồn pháp luật đã xác minh.
- Nếu câu hỏi tương đương đã có, bot cập nhật câu trả lời thay vì tạo bản ghi trùng.
- Khi bot chưa biết câu trả lời, nhấn **Dạy bot câu này** để điền sẵn câu hỏi gốc và lệnh `/learn`; câu trả lời vẫn để trống để người dùng tự nhập.
- Nếu câu hỏi chỉ gần giống hoặc thiếu phạm vi pháp lý, bot yêu cầu làm rõ thay vì đoán.

### Backup và khôi phục toàn bộ

- **Export Backup** tạo một tệp `demi-backup.json` duy nhất gồm dữ liệu Q&A gốc đang dùng, kiến thức đã học, kho tùy chỉnh, hội thoại, câu hỏi chưa biết, lịch sử học và cài đặt.
- Backup có `format` và `schemaVersion`; khi import, Demi kiểm tra cấu trúc và phiên bản trước khi hiển thị xác nhận.
- Khôi phục thay thế dữ liệu hiện tại bằng backup đã chọn. Các thao tác ghi được rollback nếu trình duyệt báo lỗi trong quá trình lưu.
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

## Triển khai GitHub Pages

Workflow nằm tại `.github/workflows/main.yml`. Pull Request chạy kiểm thử, kiểm tra kiểu và build; triển khai chỉ chạy theo điều kiện workflow trên nhánh `main` hoặc thao tác thủ công được cấu hình.

Trong GitHub, vào **Settings → Pages** và chọn **GitHub Actions** làm nguồn triển khai. Không cần API key, backend hoặc dịch vụ AI bên ngoài.
