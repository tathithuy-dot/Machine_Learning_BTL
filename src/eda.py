"""EDA tren tap train."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data import load


def save_mean_std_heatmaps(
    X_train: np.ndarray,
    output_dir: Path,
) -> None:
    if X_train.ndim != 2 or X_train.shape[1] != 64 or len(X_train) == 0:
        raise ValueError("EDA requires non-empty 2D training data with 64 features")
    if not np.isfinite(X_train).all():
        raise ValueError("EDA training data must contain only finite values")

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in [
        ("eda_mean.png", X_train.mean(axis=0)),
        ("eda_std.png", X_train.std(axis=0)),
    ]:
        fig, ax = plt.subplots(figsize=(4, 3.4), dpi=220)
        fig.colorbar(ax.imshow(values.reshape(8, 8), cmap="viridis"), ax=ax)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        fig.tight_layout()
        fig.savefig(output_dir / name)
        plt.close(fig)


def save_sample_grid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    output_dir: Path,
) -> None:
    if X_train.ndim != 2 or X_train.shape[1] != 64 or len(X_train) == 0:
        raise ValueError("EDA requires non-empty 2D training data with 64 features")
    if y_train.ndim != 1 or len(X_train) != len(y_train):
        raise ValueError("EDA training features and labels must have matching lengths")
    if not np.isfinite(X_train).all() or not np.isfinite(y_train).all():
        raise ValueError("EDA training data must contain only finite values")

    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 5, figsize=(7.5, 3.4), dpi=220)
    for digit, ax in enumerate(axes.flat):
        digit_samples = X_train[y_train == digit]
        if len(digit_samples) == 0:
            plt.close(fig)
            raise ValueError(f"EDA requires at least one sample for digit {digit}")
        ax.imshow(digit_samples[0].reshape(8, 8), cmap="gray", vmin=0, vmax=16)
        ax.set_title(str(digit))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "eda_samples.png")
    plt.close(fig)


def main() -> None:
    X, y, train_indices, val_indices, test_indices = load()
    X_train, y_train = X[train_indices], y[train_indices]
    reports_dir = Path("reports")

    print("train/val/test:", len(train_indices), len(val_indices), len(test_indices))
    print("missing:", int(np.isnan(X_train).sum()), "duplicates:", len(X_train) - len(np.unique(X_train, axis=0)))
    print("min/max:", X_train.min(), X_train.max(), "integer:", bool(np.all(X_train == X_train.round())))
    print("class counts:", np.bincount(y_train).tolist())
    print("zero ratio: %.1f%%" % (100 * np.mean(X_train == 0)))
    print("always-zero pixels:", np.where(X_train.max(axis=0) == 0)[0].tolist())
    print("pixels std<0.5:", int(np.sum(X_train.std(axis=0) < 0.5)))

    save_mean_std_heatmaps(X_train, reports_dir)
    save_sample_grid(X_train, y_train, reports_dir)
    print("Saved EDA charts to reports/eda_mean.png, reports/eda_std.png and reports/eda_samples.png")


if __name__ == "__main__":
    main()
