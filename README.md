# Project 28 — Nhận dạng chữ số bằng MLP

Ứng dụng Flask huấn luyện, đánh giá và dự đoán chữ số viết tay trên dữ liệu `sklearn.datasets.load_digits`.

## Yêu cầu

- Python 3.12
- Windows: đã cài Python và Python Launcher (`py`)
- Internet lần đầu để cài thư viện

## Cài đặt trên Windows

Từ thư mục `Project28`, chạy:

```bat
setup_windows.bat
.venv\Scripts\activate.bat
```

Hoặc cài thủ công:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Chi tiết môi trường: [ENVIRONMENT.md](ENVIRONMENT.md).

## Huấn luyện, đánh giá và chạy ứng dụng

```bat
.venv\Scripts\python.exe -m src.train
.venv\Scripts\python.exe -m src.evaluate
.venv\Scripts\python.exe -m app.main
```

Chỉ chạy đánh giá sau khi đã chọn mô hình bằng tập validation.
Mở ứng dụng tại `http://127.0.0.1:5000`.

## Đánh giá nhiều seed

Chạy đánh giá 5 seed với cùng cấu hình MLP đã chốt:

```bat
.venv\Scripts\python.exe -m src.multi_seed_evaluation
```

Kết quả được lưu tại `reports/multi_seed_results.csv`, `reports/multi_seed_results.json` và `reports/multi_seed_summary.md`.

Để kiểm tra:

```bat
.venv\Scripts\python.exe -m unittest discover -s tests
```

## Cách dữ liệu được chia

- Tải 1797 mẫu từ bộ Digits của scikit-learn.
- Chia stratified 60% train, 20% validation và 20% test.
- Seed cố định: `42`.
- Chọn mô hình theo macro F1 trên validation.
- Tập test chỉ dùng sau khi đã chốt mô hình.

Không sử dụng test để chọn cấu hình mô hình.

## API dự đoán

`POST /api/digit`

Body:

```json
{"pixels": [0, 0, 0]}
```

Danh sách `pixels` phải chứa đúng 64 số trong khoảng `0–16`, sắp theo hàng của ảnh 8×8.
Phản hồi:

```json
{"digit": 5, "probabilities": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]}
```

- `400`: dữ liệu pixel không hợp lệ.
- `503`: chưa huấn luyện hoặc thiếu file mô hình.

## Cấu trúc dự án

```text
app/        Giao diện và API Flask
src/        Tải dữ liệu, tiền xử lý, huấn luyện và đánh giá
tests/      Unit test
models/     Mô hình và cấu hình đã huấn luyện
reports/    Biểu đồ và kết quả thực nghiệm
data/       Thẻ mô tả dữ liệu
```

## Kết quả và giới hạn

- `reports/quality.json`: chất lượng dữ liệu và checksum.
- `reports/validation.csv`: kết quả so sánh Logistic và MLP.
- `reports/test.json`: kết quả cuối trên tập test.
- `reports/per_digit_metrics.csv`: precision, recall, F1 và số mẫu hỗ trợ của từng chữ số trên tập test.
- `reports/confusion.png`, `reports/errors.png`: phân tích lỗi.
- `reports/loss.png`: loss theo epoch của mô hình MLP đã chọn.
- `reports/summary.md`: trang tóm tắt kết quả và liên kết tới minh chứng.
- `reports/model_card.md`: mục đích, định dạng vào/ra, cấu hình, thời điểm dự đoán, hạn chế và cảnh báo sử dụng.

Mô hình chạy trên chữ số 8×8 của scikit-learn. Trước khi dự đoán, vùng nét được crop, resize giữ tỷ lệ và căn giữa trên khung 8×8. Mô hình vẫn có thể nhận diện kém nếu nét vẽ khác kiểu chữ hoặc độ dày nét của dữ liệu huấn luyện; kết quả không dùng cho mục đích pháp lý.

## Tài liệu tham khảo

- [Bộ dữ liệu Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
- [MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
- [data/README.md](data/README.md)
