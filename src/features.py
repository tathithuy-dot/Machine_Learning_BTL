import numpy as np


def normalize(X: np.ndarray) -> np.ndarray:
    normalized = np.asarray(X, dtype=np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("X must contain only finite values")
    return normalized / 16
