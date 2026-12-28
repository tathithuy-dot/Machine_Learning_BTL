"""Generate the additional charts used in the project report."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPClassifier

from src.data import load
from src.train import MLP_CONFIGS


NUM_CLASSES = 10


def _save(fig: plt.Figure, output_path: Path) -> None:
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required report file: {path}")


def save_report_comparison_bars(
    validation: pd.DataFrame,
    output_dir: Path,
) -> None:
    if not {"macro_f1", "log_loss"}.issubset(validation.columns):
        raise ValueError("validation.csv must contain macro_f1 and log_loss")
    if len(validation) < 5:
        raise ValueError("validation.csv must contain at least five model rows")

    macro_f1 = validation["macro_f1"].to_numpy()
    log_loss = validation["log_loss"].to_numpy()

    comparisons = [
        ("f31", ["Logistic", "MLP (64)\nwithout ES"], [0, 4]),
        ("f32", ["(64)\nwith ES", "(64, 32)\nwith ES"], [1, 2]),
        ("f34", ["alpha = 0.0001", "alpha = 0.01"], [1, 3]),
    ]
    for name, labels, indices in comparisons:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        for ax, values, title in (
            (axes[0], macro_f1[indices], "Macro-F1 (validation)"),
            (axes[1], log_loss[indices], "Log loss (validation)"),
        ):
            bars = ax.bar(labels, values)
            ax.bar_label(bars, fmt="%.3f")
            ax.set_title(title)
            ax.margins(y=0.15)
            ax.tick_params(axis="x", labelsize=8)
        _save(fig, output_dir / f"{name}.png")


def generate_report_figures(project_dir: Path) -> list[Path]:
    project_dir = project_dir.resolve()
    reports_dir = project_dir / "reports"
    output_dir = reports_dir / "figures_baocao"
    output_dir.mkdir(parents=True, exist_ok=True)

    for required in (
        reports_dir / "validation.csv",
        reports_dir / "multi_seed_results.csv",
        reports_dir / "per_digit_metrics.csv",
        project_dir / "models" / "mlp.joblib",
    ):
        _require_file(required)

    X, y, train_indices, _, test_indices = load()
    X_train, y_train = X[train_indices], y[train_indices]
    X_test, y_test = X[test_indices], y[test_indices]
    generated: list[Path] = []

    def save(name: str, fig: plt.Figure) -> None:
        path = output_dir / f"{name}.png"
        _save(fig, path)
        generated.append(path)

    fig, ax = plt.subplots(figsize=(6, 3))
    counts = np.bincount(y_train, minlength=NUM_CLASSES)
    bars = ax.bar(range(NUM_CLASSES), counts)
    ax.bar_label(bars)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xlabel("Chữ số")
    ax.set_ylabel("Số ảnh (train)")
    ax.set_ylim(0, 125)
    save("f11", fig)

    fig, axes = plt.subplots(3, NUM_CLASSES, figsize=(10, 3.3))
    for digit in range(NUM_CLASSES):
        digit_samples = X_train[y_train == digit]
        if len(digit_samples) < 3:
            raise ValueError(f"Report requires at least three train samples for digit {digit}")
        for row in range(3):
            axes[row, digit].imshow(
                digit_samples[row].reshape(8, 8),
                cmap="gray_r",
                vmin=0,
                vmax=16,
            )
            axes[row, digit].axis("off")
        axes[0, digit].set_title(digit)
    save("f12", fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
    for ax, values, title in (
        (axes[0], X_train.mean(axis=0), "Giá trị trung bình"),
        (axes[1], X_train.std(axis=0), "Độ lệch chuẩn"),
    ):
        image = ax.imshow(values.reshape(8, 8), cmap="viridis")
        fig.colorbar(image, ax=ax)
        ax.set_title(title)
    save("f13", fig)

    validation = pd.read_csv(reports_dir / "validation.csv")
    save_report_comparison_bars(validation, output_dir)

    histories: dict[int, MLPClassifier] = {}
    for index, config in enumerate(MLP_CONFIGS):
        model = MLPClassifier(
            hidden_layer_sizes=config["hidden"],
            alpha=config["alpha"],
            early_stopping=config["early_stopping"],
            max_iter=300,
            n_iter_no_change=20,
            random_state=42,
        )
        model.fit(X_train / 16, y_train)
        histories[index] = model

    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for index, label in ((0, "có early stopping"), (3, "không early stopping")):
        axes[0].plot(histories[index].loss_curve_, label=label)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss huấn luyện")
    axes[0].legend()
    axes[1].plot(histories[0].validation_scores_)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy tập dừng sớm")
    save("f33", fig)

    seeds = pd.read_csv(reports_dir / "multi_seed_results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, metric, title in (
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "macro_f1", "Macro-F1"),
        (axes[2], "log_loss", "Log loss"),
    ):
        ax.boxplot(
            [seeds[f"logistic_{metric}"], seeds[f"mlp_{metric}"]],
            tick_labels=["Logistic", "MLP"],
        )
        ax.set_title(title)
    save("f35", fig)

    mlp = joblib.load(project_dir / "models" / "mlp.joblib")
    predictions = mlp.predict(X_test)
    cm = confusion_matrix(y_test, predictions, labels=range(NUM_CLASSES))
    fig, ax = plt.subplots(figsize=(5, 4.2))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)
    for actual in range(NUM_CLASSES):
        for predicted in range(NUM_CLASSES):
            if cm[actual, predicted]:
                ax.text(
                    predicted,
                    actual,
                    cm[actual, predicted],
                    ha="center",
                    va="center",
                    color="white" if cm[actual, predicted] > 20 else "black",
                )
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    save("f36", fig)

    digit_metrics = pd.read_csv(reports_dir / "per_digit_metrics.csv")
    fig, ax = plt.subplots(figsize=(8, 3))
    positions = np.arange(NUM_CLASSES)
    for offset, column in (
        (-0.27, "precision"),
        (0.0, "recall"),
        (0.27, "f1"),
    ):
        ax.bar(
            positions + offset,
            digit_metrics[column],
            0.27,
            label=column.capitalize(),
        )
    ax.set_ylim(0.8, 1.02)
    ax.set_xticks(positions)
    ax.set_xlabel("Chữ số")
    ax.legend(ncol=3, loc="lower left")
    save("f37", fig)

    wrong_indices = np.where(predictions != y_test)[0]
    fig, axes = plt.subplots(2, 5, figsize=(8, 3.6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, sample_index in zip(axes.flat, wrong_indices):
        ax.imshow(X_test[sample_index].reshape(8, 8), cmap="gray_r")
        ax.set_title(f"{y_test[sample_index]} → {predictions[sample_index]}")
    save("f38", fig)

    importance = permutation_importance(
        mlp,
        X_test,
        y_test,
        n_repeats=30,
        random_state=42,
        scoring="accuracy",
    )
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    image = ax.imshow(
        importance.importances_mean.reshape(8, 8),
        cmap="magma",
    )
    fig.colorbar(image, ax=ax, label="Mức giảm accuracy")
    save("f39", fig)

    top_pixels = np.argsort(importance.importances_mean)[::-1][:5]
    print(
        "PI",
        [
            (
                int(pixel // 8 + 1),
                int(pixel % 8 + 1),
                round(float(importance.importances_mean[pixel]), 3),
            )
            for pixel in top_pixels
        ],
    )
    for digit in range(NUM_CLASSES):
        digit_samples = X_train[y_train == digit]
        print(
            "D",
            digit,
            len(digit_samples),
            round(digit_samples.mean(), 2),
            round((digit_samples == 0).mean() * 100, 1),
            round(digit_samples.sum(axis=1).mean(), 1),
            round(digit_samples.sum(axis=1).std(), 1),
        )

    correlation = np.corrcoef(X_train.T)
    horizontal = [
        correlation[index, index + 1]
        for index in range(64)
        if index % 8 < 7
    ]
    vertical = [
        correlation[index, index + 8]
        for index in range(56)
    ]
    print(
        "corr",
        np.nanmean(horizontal),
        np.nanmean(vertical),
        np.nanmax(np.abs(correlation - np.eye(64))),
        np.where(X_train.std(axis=0) == 0)[0],
        np.bincount(y),
    )
    print(
        len(histories[0].validation_scores_),
        max(histories[0].validation_scores_),
        histories[0].loss_,
        histories[3].loss_,
    )

    print(f"Saved report charts to {output_dir}")
    return generated


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    generate_report_figures(project_dir)


if __name__ == "__main__":
    main()
