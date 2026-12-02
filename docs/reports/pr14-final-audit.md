# Báo cáo rà soát PR #14 — Demi

Ngày rà soát: 2026-12-02

## 1. Phạm vi

- Repository: `hanghai27/Demi`
- Nhánh chuẩn: `main`
- Commit nền của PR: `0420fc4883abbe0c5f40a1f93902c09f7af42bf9`
- Nhánh thực hiện: `feature/demi-pr14-final-hardening`
- Pull request: [#14](https://github.com/hanghai27/Demi/pull/14)

PR #14 được tạo từ commit mới nhất của `main`. Không ghi commit trực tiếp lên `main`; mọi thay đổi đều được đề xuất qua pull request.

## 2. Kết quả rà soát

Đã rà soát cấu trúc repository, cấu hình npm, workflow triển khai, workflow benchmark Chromium, mã khởi tạo PWA và các luồng kiểm thử trình duyệt có liên quan.

### Lỗi và rủi ro được xử lý

1. **Lệnh clean không tương thích ESM**
   - Repository khai báo `"type": "module"`, nhưng lệnh clean cũ gọi `require()`.
   - Chuyển sang cú pháp ESM và thêm bước chạy `npm run clean` vào CI trước bước build.

2. **Nhóm concurrency dùng chung**
   - Workflow trước đó dùng một nhóm `github-pages` cho mọi PR và lần push.
   - Chuyển sang nhóm riêng theo PR hoặc ref để tránh một nhánh hủy nhầm lượt xác thực của nhánh khác.

3. **Trigger benchmark trỏ tới nhánh cũ**
   - Sửa trigger push để benchmark chạy trên `main`; PR nhắm tới `main` vẫn được kiểm tra qua sự kiện pull request.

4. **Kiểm tra trình duyệt chưa làm CI thất bại khi có lỗi JavaScript**
   - Các bài kiểm tra Chromium ghi nhận lỗi page-level và dừng với lỗi nếu phát hiện exception không được xử lý.
   - Benchmark IndexedDB xác minh thêm số bản ghi đọc ngẫu nhiên và việc tìm kiếm trả về ứng viên.

## 3. Dọn dẹp và bảo toàn dữ liệu

- Không xóa dữ liệu kiến thức chuyên biệt hoặc dữ liệu người dùng.
- Không xóa tệp chỉ dựa trên tên, suy đoán hoặc kết quả tìm kiếm có thể chưa đồng bộ với commit mới nhất.
- Chưa có tệp ứng dụng nào được xác minh chắc chắn là không còn phụ thuộc. Vì vậy PR này không xóa tệp nguồn một cách rủi ro.
- Dữ liệu chuyên biệt an toàn giao thông được giữ lại như một miền kiến thức; Demi vẫn được định hướng là trợ lý đa lĩnh vực.

## 4. Kiểm tra tự động

### CI của PR #14

Workflow: [Deploy to GitHub Pages — PR validation](https://github.com/hanghai27/Demi/actions/runs/46808711679)

Kết quả: **SUCCESS**

- Cài dependencies: đạt
- ESLint: đạt
- Unit/UI tests: đạt
- Typecheck: đạt
- `npm run clean`: đạt
- Production build: đạt

Các job deploy bị bỏ qua đúng thiết kế đối với pull request; PR không triển khai trực tiếp lên GitHub Pages.

### Benchmark trình duyệt

Workflow: [Browser knowledge benchmark](https://github.com/hanghai27/Demi/actions/runs/46808711695)

Trạng thái tại thời điểm tạo báo cáo: đang chạy. Chỉ cập nhật thành công sau khi toàn bộ bước Chromium và benchmark IndexedDB kết thúc thành công.

## 5. Những phần chưa thể chứng nhận chỉ bằng CI

- Chất lượng câu trả lời và tốc độ sinh token của model Qwen trên từng cấu hình thiết bị.
- RAM/VRAM đỉnh khi chạy WebGPU hoặc WASM.
- Cài đặt PWA, cập nhật Service Worker và phục hồi điều hướng trên từng trình duyệt/điện thoại.
- Độ chính xác tri thức với mọi lĩnh vực và mọi ngôn ngữ. Không có bộ dữ liệu nào bao phủ mọi câu hỏi; câu trả lời quan trọng vẫn cần nguồn kiểm chứng.

## 6. Đề xuất trước khi hợp nhất

1. Chờ benchmark Chromium của PR #14 hoàn tất và kiểm tra artifact báo cáo.
2. Thử nạp model, sinh câu trả lời, Stop và giải phóng model trên ít nhất một máy tính và một thiết bị di động.
3. Kiểm tra cài đặt PWA và tải lại trang sau lần truy cập đầu.
4. Chỉ hợp nhất PR #14 khi mọi workflow bắt buộc đều xanh và không còn lỗi tái hiện được.
