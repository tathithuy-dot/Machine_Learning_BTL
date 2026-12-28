import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import normalize
from src.train import build_pipeline


SEEDS = [42, 7, 21, 123, 2026]
MLP_CONFIG = {
    "hidden": (64,),
    "alpha": 1e-4,
    "early_stopping": False,
}
NUM_CLASSES = 10


def split_stratified(seed: int):
    dataset = load_digits()
    X = dataset.data
    y = dataset.target
    indices = np.arange(len(y))

    dev_indices, test_indices = train_test_split(
        indices,
        test_size=0.20,
        stratify=y,
        random_state=seed,
    )
    train_indices, val_indices = train_test_split(
        dev_indices,
        test_size=0.25,
        stratify=y[dev_indices],
        random_state=seed,
    )
    return X, y, train_indices, val_indices, test_indices


def scores(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "log_loss": float(
            log_loss(y_test, probabilities, labels=range(NUM_CLASSES))
        ),
    }


def main() -> None:
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in SEEDS:
        X, y, train_indices, val_indices, test_indices = split_stratified(seed)
        X_train, y_train = X[train_indices], y[train_indices]
        X_test, y_test = X[test_indices], y[test_indices]

        baseline = build_pipeline(
            LogisticRegression(max_iter=2000, random_state=seed)
        )
        mlp = build_pipeline(
            MLPClassifier(
                hidden_layer_sizes=MLP_CONFIG["hidden"],
                alpha=MLP_CONFIG["alpha"],
                early_stopping=MLP_CONFIG["early_stopping"],
                activation="relu",
                max_iter=300,
                n_iter_no_change=20,
                random_state=seed,
            )
        )

        baseline.fit(X_train, y_train)
        mlp.fit(X_train, y_train)

        baseline_scores = scores(baseline, X_test, y_test)
        mlp_scores = scores(mlp, X_test, y_test)
        row = {"seed": seed}
        for metric, value in baseline_scores.items():
            row[f"logistic_{metric}"] = value
        for metric, value in mlp_scores.items():
            row[f"mlp_{metric}"] = value
        rows.append(row)

    results = pd.DataFrame(rows)
    pd.DataFrame(rows).to_csv(
        reports_dir / "multi_seed_results.csv", index=False, float_format="%.8f"
    )

    summary = {"seeds": SEEDS, "mlp_config": MLP_CONFIG}
    for model_name in ("logistic", "mlp"):
        summary[model_name] = {}
        for metric in ("accuracy", "macro_f1", "log_loss"):
            values = results[f"{model_name}_{metric}"]
            summary[model_name][metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
            }

    summary["mlp_wins"] = {
        "accuracy": int(
            (results["mlp_accuracy"] > results["logistic_accuracy"]).sum()
        ),
        "macro_f1": int(
            (results["mlp_macro_f1"] > results["logistic_macro_f1"]).sum()
        ),
        "log_loss_lower": int(
            (results["mlp_log_loss"] < results["logistic_log_loss"]).sum()
        ),
    }
    summary["num_seeds"] = len(SEEDS)
    summary["split"] = {"train": 0.60, "validation": 0.20, "test": 0.20}

    (reports_dir / "multi_seed_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lines = [
        "# Kết quả đánh giá nhiều seed",
        "",
        "## Thiết lập",
        "",
        "- Dữ liệu: `sklearn.datasets.load_digits`, 1.797 mẫu.",
        "- Chia stratified 60% train / 20% validation / 20% test.",
        "- Seed: `42, 7, 21, 123, 2026`.",
        "- Logistic Regression và MLP dùng cùng tập train/test trong mỗi seed.",
        "- MLP giữ cấu hình đã chốt: `hidden_layer_sizes=(64,), alpha=0.0001, early_stopping=False`.",
        "- Độ lệch chuẩn báo cáo là mẫu (sample standard deviation, ddof=1).",
        "",
        "## Trung bình ± độ lệch chuẩn trên tập test",
        "",
        "| Mô hình | Accuracy | Macro-F1 | Log Loss |",
        "| --- | ---: | ---: | ---: |",
    ]
    for model_name, label in (("logistic", "Logistic Regression"), ("mlp", "MLP")):
        values = []
        for metric in ("accuracy", "macro_f1", "log_loss"):
            metric_summary = summary[model_name][metric]
            values.append(
                f"{metric_summary['mean']:.4f} ± {metric_summary['std']:.4f}"
            )
        lines.append(f"| {label} | {values[0]} | {values[1]} | {values[2]} |")

    lines.extend([
        "",
        "## Số seed MLP vượt Logistic Regression",
        "",
        f"- Accuracy cao hơn: **{summary['mlp_wins']['accuracy']} / 5**",
        f"- Macro-F1 cao hơn: **{summary['mlp_wins']['macro_f1']} / 5**",
        f"- Log Loss thấp hơn: **{summary['mlp_wins']['log_loss_lower']} / 5**",
        "",
        "Số lần MLP vượt baseline theo tiêu chí Accuracy: "
        f"**{summary['mlp_wins']['accuracy']} / 5**.",
        "",
        "Chi tiết từng seed: [multi_seed_results.csv](multi_seed_results.csv)",
        "",
    ])
    (reports_dir / "multi_seed_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "summary": summary,
                "csv": str(reports_dir / "multi_seed_results.csv"),
                "json": str(reports_dir / "multi_seed_results.json"),
                "markdown": str(reports_dir / "multi_seed_summary.md"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
