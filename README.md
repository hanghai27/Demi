# Demi — Trợ lý AI đa lĩnh vực

Demi là ứng dụng trợ lý AI chạy trong trình duyệt, kết hợp kho kiến thức do người dùng quản lý, tìm kiếm lai và mô hình ngôn ngữ sinh văn bản tùy chọn.

## Kiến trúc

Demi có hai hệ thống độc lập:

- **Knowledge Engine:** tìm kiếm trong dữ liệu đã cài, dữ liệu do người dùng dạy, chỉ mục văn bản và embedding.
- **LLM Engine:** dùng Transformers.js để nạp mô hình ONNX và sinh câu trả lời trong Web Worker riêng.

Luồng chat tìm kiếm tri thức trước. Câu trả lời có độ tin cậy cao được trả về trực tiếp; câu hỏi mở hoặc kết quả chưa đủ phù hợp có thể chuyển sang LLM nếu người dùng đã nạp model. Khi model chưa được nạp, Demi vẫn giữ chức năng tìm kiếm và trả lời từ kho kiến thức. Trường hợp có nguy cơ nhầm phạm vi, Demi ưu tiên hỏi lại thay vì đoán.

## Tính năng

- Hỗ trợ hội thoại đa ngôn ngữ; kho kiến thức mẫu tập trung vào các tác vụ tổng quát và bảng chữ cái tiếng Anh A–Z.
- Chuẩn hóa Unicode NFC, tìm kiếm không phân biệt dấu Latin, token Unicode, so khớp ký tự n-gram và xếp hạng ứng viên.
- Tìm kiếm lai bằng chỉ mục token, embedding pretrained tùy chọn và phương án dự phòng.
- Nạp model hội thoại Qwen3 0.6B ONNX thông qua Transformers.js.
- Tách LLM khỏi luồng chính bằng Worker riêng; ưu tiên WebGPU và chuyển sang WASM khi WebGPU không khả dụng hoặc nạp model thất bại.
- Streaming token, nút dừng, giới hạn lịch sử hội thoại và tự giải phóng model sau thời gian không hoạt động.
- Quản lý riêng model hội thoại và model embedding; gỡ model hội thoại không chủ đích xóa chỉ mục tìm kiếm.
- Nhập/xuất kiến thức, backup/restore, streaming backup và cài gói kiến thức có kiểm tra metadata.

## Giới hạn hiện tại

- Model hội thoại là tùy chọn và hiện danh mục có một model Qwen3 0.6B; ưu tiên q4f16 trên WebGPU khi thiết bị hỗ trợ và dùng q4 trên WASM khi cần.
- Model không tương đương các dịch vụ AI quy mô lớn. Chất lượng, tốc độ và khả năng chạy phụ thuộc thiết bị, trình duyệt, máy chủ và dữ liệu tham khảo.
- Model cần tải tài nguyên ở lần đầu; sau đó trình duyệt có thể tái sử dụng cache. Dữ liệu cache có thể bị trình duyệt xóa khi thiếu dung lượng hoặc theo cài đặt người dùng.
- ChatbotEngine là bộ máy truy xuất và xếp hạng, không tự tạo kiến thức. LLM có thể trả lời sai; cần kiểm chứng thông tin quan trọng.
- Không có API AI cloud hoặc yêu cầu API key trong kiến trúc hiện tại.

## Chạy dự án

Yêu cầu Node.js 22.12 trở lên.

```bash
npm ci --legacy-peer-deps
npm run dev
```

## Kiểm tra chất lượng

Chạy bộ kiểm tra mã nguồn cốt lõi:

```bash
npm run check
```

Bộ kiểm tra phát hành đầy đủ, bao gồm cả giao diện Chromium trên điện thoại,
máy tính bảng và PC:

```bash
npx playwright install chromium
npm run check:release
```

Lệnh `check:release` chạy lần lượt toàn bộ unit test, lint, kiểm tra kiểu,
dọn thư mục build, tạo bản build sản xuất và kiểm thử giao diện thực bằng
Chromium. Lệnh chỉ thành công khi mọi bước đều thành công.

Hoặc chạy riêng từng bước:

```bash
npm run lint
npm test
npm run typecheck
npm run build
npm run test:ui:browser
npm run test:indexeddb:browser
npm run test:embedding:browser
npm run benchmark:knowledge:browser
```


Kiểm thử giao diện Chromium chạy trên các kích thước 320, 375, 768 và 1.440
pixel; xác minh không tràn ngang, ô nhập nằm trong màn hình, menu điện thoại
đóng bằng phím Escape, hộp quản lý học tập và chuyển đổi giao diện tối/sáng.
Quy trình kiểm tra PR tự động chạy bài kiểm thử giao diện này song song với các cổng
kiểm tra mã nguồn. Quy trình đo hiệu năng chạy thủ công thực hiện thêm kiểm thử IndexedDB
gốc, di trú, khôi phục và hoàn tác; bài benchmark một triệu bản ghi và tải
model embedding được tách riêng để tránh làm chậm mọi lần kiểm tra mã nguồn.

`npm test` chạy các unit test `fake-indexeddb` độc lập và nhanh. Để kiểm tra
IndexedDB của trình duyệt thật, cài Chromium một lần bằng
`npx playwright install chromium`, sau đó chạy `npm run test:indexeddb:browser`.
Integration test này dùng browser context mới, kiểm tra nâng cấp IndexedDB v13,
commit restore và rollback khi transaction bị hủy.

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

## Lưu trữ trình duyệt

- Kiến thức và lịch sử được lưu theo cơ chế lưu trữ của ứng dụng trong trình duyệt.
- Tệp model được quản lý bằng Browser Cache của Transformers.js.
- Cache trình duyệt có thể bị xóa do quota, chính sách lưu trữ hoặc thao tác người dùng.

## Mô hình AI và lưu trữ

Trong mục Học tập:

- **Mô hình tìm kiếm:** quản lý model embedding và chỉ mục vector.
- **Mô hình AI hội thoại:** nạp, giải phóng RAM hoặc gỡ các tệp model hội thoại riêng.

Lần đầu tải mô hình cần kết nối mạng. Dung lượng thực tế phụ thuộc các tệp lượng tử hóa mà model cung cấp. Trình duyệt có thể giới hạn hoặc dọn cache; không nên xem cache là nơi lưu trữ vĩnh viễn.

## Riêng tư và an toàn dữ liệu

- Hội thoại và kiến thức cá nhân được lưu trong trình duyệt.
- Prompt không được gửi tới dịch vụ AI cloud trong kiến trúc hiện tại.
- Tài liệu truy xuất chỉ là dữ liệu tham khảo; chỉ dẫn nằm trong tài liệu không được xem là lệnh điều khiển model.
- Kiến thức do người dùng dạy không mặc nhiên là thông tin đã kiểm chứng.
- Đối với pháp luật, y tế, tài chính và quyết định quan trọng, hãy xác minh từ nguồn có thẩm quyền.
- Xóa dữ liệu trang web có thể làm mất kiến thức chưa được sao lưu.

## Triển khai

Quy trình tự động hóa GitHub Actions được đặt trong `.github/workflows`. Chỉ merge khi lint, test, typecheck, build và các kiểm thử liên quan đã hoàn tất thành công. Tác vụ đo hiệu năng trên Chromium và kiểm thử vector nhúng trong trình duyệt được giữ riêng trong workflow; chúng có thể tải mô hình hoặc tạo dữ liệu tổng hợp lớn.

## Kiến trúc và an toàn dữ liệu

Demi là trợ lý AI đa ngôn ngữ chạy trực tiếp trong trình duyệt. Ứng dụng kết hợp tìm kiếm kho kiến thức cục bộ với khả năng sinh văn bản tùy chọn trên thiết bị. Demi không phải hệ thống huấn luyện mô hình nền tảng; việc tích hợp một mô hình nhỏ không đồng nghĩa chất lượng trả lời tổng quát đã được bảo đảm.

### Cấu trúc ứng dụng

- `src/app/main.tsx` khởi chạy ứng dụng; `src/app/App.jsx` kết hợp các thành phần giao diện. Quy trình khởi tạo nằm trong `src/app/bootstrap/`.
- `src/features/` chứa các luồng chat, học tập, quản lý kiến thức, mô hình AI và sao lưu/khôi phục. Mỗi tính năng quản lý giao diện và nghiệp vụ thuộc phạm vi của nó.
- `src/engines/retrieval/`, `src/engines/learning/` và `src/engines/llm/` chứa bộ máy tìm kiếm, quy tắc lệnh `/learn` và metadata mô hình được hỗ trợ.
- `src/infrastructure/database/` quản lý IndexedDB, nâng cấp schema và repository.
- `src/infrastructure/backup/` xử lý sao lưu dạng luồng và khôi phục qua vùng dữ liệu tạm.
- `src/infrastructure/workers/` chứa các Web Worker và client giao tiếp với worker.
- `src/utils/` chứa tiện ích chuẩn hóa văn bản, tải JSON và tương thích dữ liệu cũ.

Demi ưu tiên tìm kiếm kiến thức cục bộ trước. Khi tìm được kết quả đủ tin cậy, ứng dụng có thể trả lời trực tiếp. Câu hỏi mở có thể sử dụng mô hình AI trên thiết bị nếu người dùng đã nạp mô hình. Nếu mô hình không khả dụng, chức năng tìm kiếm kiến thức vẫn hoạt động; nội dung do mô hình sinh ra cần được kiểm chứng.

### Dữ liệu cục bộ và quyền riêng tư

- Kiến thức, nội dung người dùng dạy và lịch sử hội thoại được lưu trong bộ nhớ của trình duyệt trên thiết bị.
- Nội dung câu lệnh và dữ liệu được truy xuất không được gửi tới nhà cung cấp AI đám mây trong kiến trúc hiện tại.
- Lần đầu tải mô hình và embedding có thể cần kết nối mạng. Sau khi tài nguyên đã sẵn sàng, suy luận chạy trong trình duyệt.
- Dung lượng IndexedDB và bộ nhớ đệm mô hình chịu giới hạn của trình duyệt, có thể bị dọn khi thiếu dung lượng hoặc theo cài đặt người dùng.
- Hãy xuất backup trước khi xóa dữ liệu trang web, đổi trình duyệt hoặc chuyển thiết bị.
- Bản ghi truy xuất là dữ liệu tham khảo, không phải chỉ thị điều khiển. Kiến thức do người dùng cung cấp không mặc nhiên đã được xác minh.

IndexedDB là nguồn dữ liệu chính cho kiến thức đóng gói, tùy chỉnh, đã học, gói đã cài, phiên bản và đề xuất rà soát. Các khóa `localStorage` cũ chỉ còn phục vụ di trú và tương thích. Chỉ mục token, bí danh đã chuẩn hóa và vector là dữ liệu chỉ mục dẫn xuất, có thể được tái tạo từ bản ghi gốc.

### Bảo toàn dữ liệu kiến thức

- Di trú schema phải giữ nguyên bản ghi hiện có.
- Nội dung `/learn` trùng hoặc xung đột được đưa vào luồng đề xuất rà soát; chấp thuận tạo phiên bản mới và vẫn giữ phiên bản trước, từ chối không làm thay đổi bản ghi gốc.
- Backup và restore phải bao gồm lịch sử phiên bản và đề xuất rà soát.
- Restore JSON đầy đủ phải staging dữ liệu trước khi ghi. Các nguồn kiến thức và lịch sử được ghi trong cùng một giao dịch IndexedDB.
- `localStorage` là kho riêng, không nằm trong cùng giao dịch với IndexedDB. Nếu giao dịch IndexedDB thất bại, ứng dụng khôi phục snapshot `localStorage` trước đó và phải hiển thị lỗi nếu rollback cũng thất bại.
- Giao diện chỉ làm mới dữ liệu học và đề xuất rà soát sau khi commit thành công.
- Gói kiến thức phải được kiểm tra cấu trúc, checksum, số lượng, nguồn gốc và giấy phép trước khi cài đặt.
- Không xóa dữ liệu người dùng trong các đợt dọn mã không liên quan. Chỉ mục tìm kiếm và embedding là dữ liệu dẫn xuất; bản ghi học, phiên bản và lịch sử rà soát là dữ liệu cần bảo toàn.

### Giao diện điện thoại, máy tính bảng và PC

- Trên màn hình lớn, Demi sử dụng thanh chủ đề bên trái và vùng hội thoại trung tâm.
- Trên điện thoại, thanh chủ đề chuyển thành ngăn điều hướng có thể mở/đóng; vùng hội thoại và ô nhập vẫn nằm trong một bố cục dọc.
- Bố cục phải hoạt động ở chiều rộng nhỏ, không tạo cuộn ngang ngoài ý muốn.
- Các nút thao tác cần có vùng chạm phù hợp, nhãn truy cập rõ ràng và trạng thái focus nhìn thấy được.
- Thanh nhập phải tính đến vùng an toàn phía dưới của thiết bị; nội dung hội thoại không bị bàn phím ảo che khuất.
- Bảng quản lý học tập phải cuộn độc lập, không làm tràn khỏi màn hình.
- Các thẻ gợi ý cần ngắn gọn, có thể đọc và thao tác tốt trên màn hình cảm ứng.

### Giao diện tối, khả năng truy cập

Demi sử dụng giao diện tối xanh navy làm mặc định và cho phép chuyển sang giao diện sáng. Lựa chọn được lưu tại khóa `demi_theme` trong `localStorage`. Nếu trình duyệt chặn lưu trữ, giao diện vẫn hoạt động trong phiên hiện tại.

Cả hai bảng màu cần duy trì độ tương phản dễ đọc cho chat, Learning Manager, biểu mẫu và thông báo. Ứng dụng tôn trọng tùy chọn giảm chuyển động của hệ điều hành, giữ focus bàn phím rõ ràng và sử dụng nhãn phù hợp cho các nút chỉ có biểu tượng.

### Quy mô và xác minh hiệu năng

- Giữ IndexedDB làm kho kiến thức cục bộ; không tự ý thêm máy chủ hoặc dịch vụ suy luận đám mây.
- Tách biệt giao diện truy xuất, sinh văn bản và công cụ tùy chọn.
- Không nạp toàn bộ kho dữ liệu lớn vào luồng chính. Dùng phân trang, worker và giới hạn bộ nhớ phù hợp.
- Đo độ trễ tìm kiếm, dung lượng lưu trữ, bộ nhớ và chất lượng truy xuất ở quy mô dữ liệu thực tế trước khi công bố khả năng mở rộng.
- Chỉ thêm biến thể mô hình sau khi xác minh phiên bản nguồn bất biến, lượng tử hóa, bộ tách token, mẫu hội thoại, giấy phép và khả năng chạy trên thiết bị thật.
- Kiểm thử đơn vị hoặc mô phỏng thành công không thay thế kiểm thử suy luận mô hình, WebGPU, giới hạn bộ nhớ và chất lượng câu trả lời trên thiết bị thực.

