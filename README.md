# Trợ lý AI An Toàn Giao Thông - Demi

Ứng dụng React/Vite tư vấn một số chủ đề an toàn giao thông Việt Nam bằng kho Q&A trong `src/data/trafficSafetyData.json`. Kho dữ liệu hiện không bao quát toàn bộ luật và quy định. Chatbot so khớp từ khóa với dữ liệu đã biên soạn, không phải mô hình AI được huấn luyện và không thể đảm bảo hiểu mọi câu hỏi. Dữ liệu học thêm chỉ lưu trên trình duyệt hiện tại.

Mức phạt trong kho được tổng hợp theo nội dung cung cấp và Nghị định 168/2024/NĐ-CP. [Văn bản trên Cổng Thông tin điện tử Chính phủ](https://vanban.chinhphu.vn/?pageid=27160&docid=212167&classid=1&orggroupid=2). Hãy đối chiếu văn bản chính thức trước khi áp dụng; kho dữ liệu không thay thế tư vấn pháp lý.

## Chạy trên máy

Yêu cầu Node.js 22.12 trở lên.

```bash
npm install
npm run dev
```

Các lệnh kiểm tra và build:

```bash
npm test
npm run typecheck
npm run build
npm run preview
```

## Lệnh chatbot

- `/help`: xem hướng dẫn.
- `/learn từ khóa 1, từ khóa 2 | nội dung trả lời`: thêm câu trả lời vào kho cục bộ của trình duyệt.
- `/import`: chọn tệp theo đúng cấu trúc `trafficSafetyData.json`; dữ liệu nhập sẽ thay thế kho học cục bộ và mục trùng `id` sẽ được cập nhật.
- `/export`: tải tệp `trafficSafetyData.json` đã gộp dữ liệu gốc và dữ liệu học thêm.

Có nút **Import** và **Export** trên thanh đầu ứng dụng. GitHub Pages là website tĩnh, vì vậy `/learn` không tự sửa mã nguồn hoặc cập nhật website. Để phát hành nội dung đã học, xuất tệp, kiểm tra lại nội dung pháp lý, thay `src/data/trafficSafetyData.json` trong dự án rồi deploy lại.

Trong mỗi build, Vite xuất cùng dữ liệu nguồn thành `trafficSafetyData.json` ở thư mục gốc của trang. Ứng dụng tải tệp này khi mở trang, bỏ qua cache trình duyệt; khi dữ liệu gốc thay đổi, các mục local trùng `id` với dữ liệu gốc mới được bỏ để không ghi đè bản mới. Các mục người dùng đã học với `id` riêng vẫn được giữ lại.

## Triển khai GitHub Pages

Workflow tại `.github/workflows/deploy-pages.yml` sẽ kiểm tra và build ứng dụng, sau đó triển khai khi có push lên nhánh `main` hoặc chạy thủ công.

1. Đẩy mã nguồn lên repository GitHub.
2. Mở **Settings → Pages**.
3. Trong **Build and deployment**, chọn **GitHub Actions** làm nguồn triển khai.
4. Chờ workflow **Deploy to GitHub Pages** chạy thành công. Trang sẽ được xuất bản tại URL GitHub Pages của repository.

Vite tự cấu hình đường dẫn tài nguyên theo tên repository khi workflow build trên GitHub Actions, nên vẫn hoạt động với project pages (ví dụ `https://<user>.github.io/<repository>/`) và user/organization pages.

Ứng dụng hiện sử dụng dữ liệu Q&A cục bộ; không cần khóa API hoặc backend. Không đưa khóa bí mật vào mã frontend vì các giá trị được build vào ứng dụng công khai.
