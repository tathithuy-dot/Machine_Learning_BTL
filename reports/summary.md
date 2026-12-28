# Tóm tắt kết quả thực nghiệm

## Thiết lập

- Dữ liệu: `sklearn.datasets.load_digits`, 1.797 ảnh chữ số kích thước 8×8.
- Chia stratified 60% train, 20% validation, 20% test; seed `42`.
- Chọn mô hình trên validation theo macro-F1; chỉ dùng test để đánh giá cuối.

## Kết quả trên tập test

| Mô hình | Accuracy | Macro-F1 | Log loss |
| --- | ---: | ---: | ---: |
| Logistic Regression | 95,56% | 0,9546 | 0,1758 |
| MLP | 97,50% | 0,9750 | 0,1017 |

MLP có kết quả tốt hơn Logistic Regression trên cả ba chỉ số. Theo bảng [precision/recall từng chữ số](per_digit_metrics.csv), chữ số 8 có precision thấp nhất (86,49%) và recall 91,43%; chữ số 1 có precision và recall cùng 91,67%.

## Phân tích lỗi và minh chứng

Trong 360 mẫu test, MLP dự đoán sai 9 mẫu. Cặp nhầm nổi bật là **1 → 8** và **8 → 1**, mỗi chiều 3 lần. Xem chi tiết tại [errors.csv](errors.csv) và [ma trận nhầm lẫn](confusion.png).

- [So sánh cấu hình trên validation](validation.csv)
- [Kết quả tổng hợp trên test](test.json)
- [Precision, recall, F1 và support theo chữ số](per_digit_metrics.csv)
- [Loss theo epoch của MLP được chọn](loss.png)
- [Ảnh các dự đoán sai](errors.png)

Các số liệu trên là kết quả của lần chạy hiện tại với seed cố định 42; chưa đo độ dao động giữa nhiều seed.
