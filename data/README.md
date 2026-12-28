# Data card
Nguồn: sklearn.datasets.load_digits (bản sao UCI Optical Recognition of Handwritten Digits). 
Tải qua thư viện khi chạy; ngày và phiên bản môi trường cần ghi khi thực nghiệm. 
Xem README gốc UCI và sklearn để xác nhận điều khoản trước khi phân phối. Không đóng gói dữ liệu. `reports/quality.json` ghi checksum, phiên bản và thống kê train.

Mỗi dòng là một ảnh 8×8. 
X: 64 float pixel theo hàng, 0–16, feature; 
y: số nguyên 0–9, target; index: vị trí trong dataset, không dùng làm feature. 
X có sẵn khi dự đoán, y chỉ dùng khi huấn luyện/đánh giá. 
Không loại dòng; kiểm tra missing/trùng/phân bố trên train trong train.py. 
Không học tham số chuẩn hóa từ validation/test; chia seed 42.
