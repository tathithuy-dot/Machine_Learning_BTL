# Model card — Nhận dạng chữ số viết tay

## Tổng quan

- **Mục đích:** phân loại ảnh chữ số đơn lẻ từ 0 đến 9 để minh họa ứng dụng học máy.
- **Mô hình được triển khai:** MLP một tầng ẩn, chọn theo macro-F1 trên validation.
- **Dữ liệu:** `sklearn.datasets.load_digits`, ảnh grayscale 8×8; chia stratified 60% train, 20% validation, 20% test với seed `42`.
- **Kết quả test hiện tại:** accuracy 97,50%, macro-F1 0,9750, log loss 0,1017 trên 360 mẫu. Xem [test.json](test.json) và [summary.md](summary.md).

## Đầu vào và đầu ra

API `POST /api/digit` nhận JSON có trường `pixels`: danh sách đúng 64 số, theo thứ tự từng hàng của ảnh 8×8, mỗi giá trị trong khoảng 0–16. Mô hình chia giá trị pixel cho 16 trước khi dự đoán. Đầu vào sai định dạng hoặc ngoài khoảng này bị từ chối với HTTP 400.

Ví dụ đầu vào:

```json
{"pixels": [
  0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0
]}
```

Ví dụ là ảnh trống hợp lệ về định dạng, không phải ảnh chữ số có ý nghĩa.

Kết quả thành công gồm `digit` (nhãn dự đoán từ 0 đến 9) và `probabilities` (10 xác suất theo thứ tự nhãn 0–9):

```json
{"digit": 5, "probabilities": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]}
```

## Siêu tham số đã chọn

| Tham số | Giá trị |
| --- | --- |
| Kiến trúc tầng ẩn | `(64,)` |
| Activation | ReLU |
| `alpha` | `0.0001` |
| Early stopping | Tắt |
| Số epoch tối đa | 300 |
| `n_iter_no_change` | 20 |
| Seed huấn luyện | 42 |

Cấu hình được lưu tại [config.json](../models/config.json). Mô hình được chọn bằng macro-F1 trên validation; test chỉ dùng cho đánh giá cuối.

## Thời điểm dự đoán và lưu vết

Dự đoán được xử lý đồng bộ khi API nhận yêu cầu. API hiện **không trả về timestamp và không lưu thời điểm dự đoán**; thời gian gửi yêu cầu ở phía client không phải metadata do mô hình ghi nhận. Nếu cần lưu vết, hệ thống gọi API cần tự ghi timestamp kèm kết quả theo chính sách lưu trữ phù hợp. Timestamp không được dùng làm đầu vào mô hình.

## Ngoài miền dữ liệu

API chỉ kiểm tra cấu trúc, kiểu số và phạm vi pixel; hiện không có bộ phát hiện đầu vào ngoài miền (OOD). Một ảnh không phải chữ số hoặc mẫu khác xa dữ liệu huấn luyện nhưng vẫn có 64 giá trị trong khoảng 0–16 vẫn có thể nhận một chữ số cùng các xác suất. Không diễn giải các xác suất đó như bảo đảm mô hình đã nhận diện đúng hay đầu vào thuộc miền dữ liệu.

## Hạn chế ảnh vẽ tay

Ứng dụng vẽ tay crop vùng nét, resize giữ tỷ lệ, căn giữa vào ảnh 8×8 rồi lượng tử hóa pixel về khoảng 0–16. Quá trình thu nhỏ làm mất chi tiết; kết quả còn nhạy với hình dáng, độ dày nét, vị trí và cách viết. Mô hình được huấn luyện trên ảnh nhỏ của `load_digits`, nên có thể hoạt động kém với kiểu chữ hoặc ảnh vẽ khác phân phối dữ liệu đó. Những nhầm lẫn 1 ↔ 8 xuất hiện trong đánh giá test; xem [errors.csv](errors.csv).

## Cảnh báo sử dụng

Mô hình chỉ phục vụ học tập và minh họa. Không dùng kết quả làm căn cứ cho hồ sơ pháp lý, quyết định có hậu quả quan trọng, hoặc thay thế việc xác minh của con người.
