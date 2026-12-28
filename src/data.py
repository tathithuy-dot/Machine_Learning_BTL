from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import numpy as np

SEED = 42
TEST_RATIO = 0.20
VAL_RATIO_IN_DEV = 0.25  # 0.25 * (1 - 0.20) = 0.20 của toàn bộ dữ liệu


def load() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tải bộ dữ liệu chữ số và chia chỉ số theo tỷ lệ 60% train / 20% val / 20% test."""
    dataset = load_digits()
    X, y = dataset.data, dataset.target
    indices = np.arange(len(y))

    # Tách riêng tập test trước để tránh rò rỉ dữ liệu
    dev_indices, test_indices = train_test_split(
        indices,
        test_size=TEST_RATIO,
        stratify=y,
        random_state=SEED,
    )

    # Chia phần còn lại thành train và validation (giữ nguyên phân phối nhãn)
    train_indices, val_indices = train_test_split(
        dev_indices,
        test_size=VAL_RATIO_IN_DEV,
        stratify=y[dev_indices],
        random_state=SEED,
    )

    return X, y, train_indices, val_indices, test_indices