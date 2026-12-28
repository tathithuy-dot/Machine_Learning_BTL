from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.data import load
from src.train import compute_metrics

MODEL_NAMES = ["baseline", "mlp"]
NUM_CLASSES = 10
MAX_ERROR_SAMPLES = 8


def _validate_evaluation_data(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    if (
        y_true.ndim != 1
        or y_pred.ndim != 1
        or len(y_true) == 0
        or len(y_true) != len(y_pred)
    ):
        raise ValueError("Evaluation requires non-empty, matching 1D labels and predictions")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Evaluation labels and predictions must be finite")
    if (
        not np.issubdtype(y_true.dtype, np.integer)
        or not np.issubdtype(y_pred.dtype, np.integer)
        or np.any(y_true < 0)
        or np.any(y_true >= NUM_CLASSES)
        or np.any(y_pred < 0)
        or np.any(y_pred >= NUM_CLASSES)
    ):
        raise ValueError("Evaluation labels and predictions must be integer digits from 0 to 9")


def _validate_error_indices(wrong_indices: np.ndarray, sample_count: int) -> None:
    if (
        wrong_indices.ndim != 1
        or not np.issubdtype(wrong_indices.dtype, np.integer)
        or len(wrong_indices) == 0
    ):
        raise ValueError("Error output requires at least one 1D integer error index")
    if np.any(wrong_indices < 0) or np.any(wrong_indices >= sample_count):
        raise ValueError("Error indices are outside the evaluation data")


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
) -> None:
    _validate_evaluation_data(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))

    fig, ax = plt.subplots()
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_per_digit_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
) -> None:
    _validate_evaluation_data(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=range(NUM_CLASSES),
        zero_division=0,
    )
    pd.DataFrame({
        "digit": range(NUM_CLASSES),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    }).to_csv(output_path, index=False)


def save_error_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    wrong_indices: np.ndarray,
    output_path: Path,
) -> None:
    _validate_evaluation_data(y_true, y_pred)
    _validate_error_indices(wrong_indices, len(y_true))

    error_pairs = pd.DataFrame({
        "actual": y_true[wrong_indices],
        "predicted": y_pred[wrong_indices],
    })
    error_counts = error_pairs.value_counts().reset_index(name="count")
    error_counts.to_csv(output_path, index=False)


def save_error_grid(
    X_test: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    wrong_indices: np.ndarray,
    output_path: Path,
) -> None:
    _validate_evaluation_data(y_true, y_pred)
    if X_test.ndim != 2 or len(X_test) != len(y_true) or X_test.shape[1] != 64:
        raise ValueError("Error grid requires matching samples with 64 features each")
    _validate_error_indices(wrong_indices, len(y_true))
    if not np.isfinite(X_test).all():
        raise ValueError("Error grid features must be finite")

    num_samples = min(MAX_ERROR_SAMPLES, len(wrong_indices))
    fig, axes = plt.subplots(1, num_samples, figsize=(12, 2), squeeze=False)

    for ax, sample_idx in zip(axes.flat, wrong_indices[:num_samples]):
        image = X_test[sample_idx].reshape(8, 8)
        ax.imshow(image, cmap="gray")
        ax.set_title(f"{y_true[sample_idx]} -> {y_pred[sample_idx]}")
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    reports_dir = Path("reports")
    models_dir = Path("models")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Tải dữ liệu và chỉ giữ lại tập test
    X, y, _, _, is_test = load()
    X_test = X[is_test]
    y_test = y[is_test]

    # Đánh giá các mô hình trên tập test
    models = {name: joblib.load(models_dir / f"{name}.joblib") for name in MODEL_NAMES}
    scores = {name: compute_metrics(model, X_test, y_test) for name, model in models.items()}

    scores_path = reports_dir / "test.json"
    scores_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(scores)

    # Phân tích chi tiết lỗi dự đoán của mô hình MLP
    mlp_predictions = models["mlp"].predict(X_test)
    save_confusion_matrix(y_test, mlp_predictions, reports_dir / "confusion.png")
    save_per_digit_metrics(y_test, mlp_predictions, reports_dir / "per_digit_metrics.csv")

    wrong_indices = np.where(y_test != mlp_predictions)[0]
    save_error_summary(y_test, mlp_predictions, wrong_indices, reports_dir / "errors.csv")

    if len(wrong_indices) > 0:
        save_error_grid(X_test, y_test, mlp_predictions, wrong_indices, reports_dir / "errors.png")


if __name__ == "__main__":
    main()