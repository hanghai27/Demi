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

Chạy benchmark cục bộ:

```bash
npm run benchmark:knowledge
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
