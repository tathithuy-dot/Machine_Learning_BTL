import unittest

from app.main import app


INVALID_PAYLOADS = [
    {},  # Thiếu khóa pixels
    {"pixels": [0] * 63},  # Sai số lượng phần tử (cần 64)
    {"pixels": [17] * 64},  # Giá trị pixel vượt ngưỡng hợp lệ
    {"pixels": ["0"] * 64},  # Sai kiểu dữ liệu (chuỗi thay vì số)
]

PAGE_ROUTES = ["/", "/draw", "/dashboard"]


class ApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.test_client()

    def test_invalid_digit_payloads_return_400(self) -> None:
        for payload in INVALID_PAYLOADS:
            with self.subTest(payload=payload):
                response = self.client.post("/api/digit", json=payload)
                self.assertEqual(response.status_code, 400)

    def test_pages_return_200(self) -> None:
        for route in PAGE_ROUTES:
            with self.subTest(route=route):
                response = self.client.get(route)
                self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()