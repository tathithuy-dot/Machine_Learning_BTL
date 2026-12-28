# Kết quả đánh giá nhiều seed

## Thiết lập

- Dữ liệu: `sklearn.datasets.load_digits`, 1.797 mẫu.
- Chia stratified 60% train / 20% validation / 20% test.
- Seed: `42, 7, 21, 123, 2026`.
- Logistic Regression và MLP dùng cùng tập train/test trong mỗi seed.
- MLP giữ cấu hình đã chốt: `hidden_layer_sizes=(64,), alpha=0.0001, early_stopping=False`.
- Độ lệch chuẩn báo cáo là mẫu (sample standard deviation, ddof=1).

## Trung bình ± độ lệch chuẩn trên tập test

| Mô hình | Accuracy | Macro-F1 | Log Loss |
| --- | ---: | ---: | ---: |
| Logistic Regression | 0.9633 ± 0.0155 | 0.9632 ± 0.0156 | 0.1739 ± 0.0238 |
| MLP | 0.9761 ± 0.0064 | 0.9760 ± 0.0065 | 0.0945 ± 0.0407 |

## Số seed MLP vượt Logistic Regression

- Accuracy cao hơn: **4 / 5**
- Macro-F1 cao hơn: **4 / 5**
- Log Loss thấp hơn: **5 / 5**

Số lần MLP vượt baseline theo tiêu chí Accuracy: **4 / 5**.

Chi tiết từng seed: [multi_seed_results.csv](multi_seed_results.csv)
