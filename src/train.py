from pathlib import Path
import hashlib
import json
import joblib
from typing import Protocol, TypedDict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.data import SEED, load
from src.features import normalize

NUM_CLASSES = 10


class MLPConfig(TypedDict):
    hidden: tuple[int, ...]
    alpha: float
    early_stopping: bool


class ProbabilisticClassifier(Protocol):
    def predict(self, X_data: np.ndarray) -> np.ndarray: ...

    def predict_proba(self, X_data: np.ndarray) -> np.ndarray: ...


MLP_CONFIGS: list[MLPConfig] = [
    {"hidden": (64,), "alpha": 1e-4, "early_stopping": True},
    {"hidden": (64, 32), "alpha": 1e-4, "early_stopping": True},
    {"hidden": (64,), "alpha": 1e-2, "early_stopping": True},
    {"hidden": (64,), "alpha": 1e-4, "early_stopping": False},
]


def build_pipeline(model: object) -> Pipeline:
    return Pipeline([
        ("scale", FunctionTransformer(normalize)),
        ("model", model),
    ])


def _validate_nonempty_data(X_data: np.ndarray, y_data: np.ndarray, context: str) -> None:
    if X_data.ndim != 2 or y_data.ndim != 1 or len(X_data) == 0 or len(X_data) != len(y_data):
        raise ValueError(f"{context} requires non-empty 2D features and matching 1D labels")
    if not np.isfinite(X_data).all() or not np.isfinite(y_data).all():
        raise ValueError(f"{context} requires finite feature and label values")


def _validate_digit_labels(y_data: np.ndarray, context: str) -> None:
    if (
        not np.issubdtype(y_data.dtype, np.integer)
        or np.any(y_data < 0)
        or np.any(y_data >= NUM_CLASSES)
    ):
        raise ValueError(f"{context} requires integer digit labels from 0 to {NUM_CLASSES - 1}")


def compute_metrics(
    model: ProbabilisticClassifier,
    X_data: np.ndarray,
    y_data: np.ndarray,
) -> dict[str, float]:
    _validate_nonempty_data(X_data, y_data, "Metric calculation")
    _validate_digit_labels(y_data, "Metric calculation")
    predictions = model.predict(X_data)
    probabilities = model.predict_proba(X_data)
    if predictions.shape != y_data.shape:
        raise ValueError("Model predictions must match the labels shape")
    if (
        probabilities.shape != (len(y_data), NUM_CLASSES)
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.allclose(probabilities.sum(axis=1), 1.0)
    ):
        raise ValueError("Model must return finite class probabilities that sum to 1")
    return {
        "accuracy": float(accuracy_score(y_data, predictions)),
        "macro_f1": float(f1_score(y_data, predictions, average="macro")),
        "log_loss": log_loss(y_data, probabilities, labels=range(NUM_CLASSES)),
    }


def save_data_quality_report(
    X_all: np.ndarray,
    y_all: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    output_path: Path,
) -> None:
    _validate_nonempty_data(X_all, y_all, "Data quality report")
    _validate_nonempty_data(X_train, y_train, "Data quality report")
    _validate_digit_labels(y_all, "Data quality report")
    _validate_digit_labels(y_train, "Data quality report")
    dataset_hash = hashlib.sha256(X_all.tobytes() + y_all.tobytes()).hexdigest()
    class_counts = np.bincount(y_train, minlength=NUM_CLASSES).tolist()

    quality = {
        "missing": int(np.isnan(X_train).sum()),
        "duplicates": int(pd.DataFrame(X_train).duplicated().sum()),
        "class_counts": class_counts,
        "min": float(X_train.min()),
        "max": float(X_train.max()),
        "sha256": dataset_hash,
        "sklearn": sklearn.__version__,
        "seed": SEED,
    }
    output_path.write_text(json.dumps(quality, indent=2), encoding="utf-8")


def save_class_distribution_chart(y_train: np.ndarray, output_path: Path) -> None:
    if y_train.ndim != 1 or len(y_train) == 0 or not np.isfinite(y_train).all():
        raise ValueError("Class distribution chart requires non-empty finite labels")
    _validate_digit_labels(y_train, "Class distribution chart")
    counts = np.bincount(y_train, minlength=NUM_CLASSES)

    fig, ax = plt.subplots()
    ax.bar(range(NUM_CLASSES), counts)
    ax.set_xlabel("Digit")
    ax.set_ylabel("Train count")
    ax.set_xticks(range(NUM_CLASSES))

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_sample_grid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    output_path: Path,
) -> None:
    _validate_nonempty_data(X_train, y_train, "Sample grid")
    _validate_digit_labels(y_train, "Sample grid")
    if X_train.shape[1] != 64:
        raise ValueError("Sample grid requires 64 features per sample")

    samples = []
    for digit in range(NUM_CLASSES):
        digit_samples = X_train[y_train == digit]
        if len(digit_samples) == 0:
            raise ValueError(f"Sample grid requires at least one sample for digit {digit}")

        samples.append(digit_samples[0].reshape(8, 8))

    fig, axes = plt.subplots(2, 5, figsize=(9, 4))
    for digit, (ax, first_sample) in enumerate(zip(axes.flat, samples)):
        ax.imshow(first_sample, cmap="gray")
        ax.set_title(str(digit))
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_loss_curve(mlp_pipeline: Pipeline, output_path: Path) -> None:
    classifier = mlp_pipeline.named_steps["model"]
    loss_curve = np.asarray(classifier.loss_curve_, dtype=np.float64)
    if loss_curve.ndim != 1 or len(loss_curve) == 0 or not np.isfinite(loss_curve).all():
        raise ValueError("Loss curve must contain finite values")

    fig, ax = plt.subplots()
    ax.plot(loss_curve)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def train_and_select_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    validation_rows: list[dict[str, str | float]],
) -> tuple[Pipeline, MLPConfig]:
    _validate_nonempty_data(X_train, y_train, "MLP training")
    _validate_nonempty_data(X_val, y_val, "MLP validation")
    _validate_digit_labels(y_train, "MLP training")
    _validate_digit_labels(y_val, "MLP validation")
    if not MLP_CONFIGS:
        raise ValueError("At least one MLP configuration is required")

    best_macro_f1 = -1.0
    best_model: Pipeline | None = None
    best_config: MLPConfig | None = None

    for config in MLP_CONFIGS:
        classifier = MLPClassifier(
            hidden_layer_sizes=config["hidden"],
            alpha=config["alpha"],
            early_stopping=config["early_stopping"],
            activation="relu",
            max_iter=300,
            n_iter_no_change=20,
            random_state=SEED,
        )
        model = build_pipeline(classifier)
        model.fit(X_train, y_train)

        scores = compute_metrics(model, X_val, y_val)
        validation_rows.append({"name": str(config), **scores})

        if scores["macro_f1"] > best_macro_f1:
            best_macro_f1 = scores["macro_f1"]
            best_model = model
            best_config = config

    if best_model is None or best_config is None:
        raise RuntimeError("Unable to select an MLP model")
    return best_model, best_config


def main() -> None:
    models_dir = Path("models")
    reports_dir = Path("reports")
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Tải dữ liệu và tách tập train / validation
    X, y, train_mask, val_mask, _ = load()
    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]

    # Kiểm tra chất lượng dữ liệu và lưu biểu đồ mẫu
    save_data_quality_report(X, y, X_train, y_train, reports_dir / "quality.json")
    save_class_distribution_chart(y_train, reports_dir / "classes.png")
    save_sample_grid(X_train, y_train, reports_dir / "train_samples.png")

    # Huấn luyện mô hình baseline (Logistic Regression)
    baseline_model = build_pipeline(LogisticRegression(max_iter=2000, random_state=SEED))
    baseline_model.fit(X_train, y_train)
    joblib.dump(baseline_model, models_dir / "baseline.joblib")

    validation_rows = [
        {"name": "Logistic", **compute_metrics(baseline_model, X_val, y_val)}
    ]

    # Thử nghiệm các cấu hình MLP và chọn mô hình tốt nhất theo macro_f1
    best_mlp, best_config = train_and_select_mlp(
        X_train, y_train, X_val, y_val, validation_rows
    )

    pd.DataFrame(validation_rows).to_csv(reports_dir / "validation.csv", index=False)
    joblib.dump(best_mlp, models_dir / "mlp.joblib")
    (models_dir / "config.json").write_text(json.dumps(best_config, indent=2), encoding="utf-8")

    save_loss_curve(best_mlp, reports_dir / "loss.png")
    print("Saved. Next: python -m src.evaluate (final test only).")


if __name__ == "__main__":
    main()