import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load
from src.evaluate import save_error_grid, save_per_digit_metrics
from src.features import normalize
from src.train import compute_metrics, save_sample_grid


class FixedClassifier:
    def predict(self, X_data: np.ndarray) -> np.ndarray:
        return X_data[:, 0].astype(int)

    def predict_proba(self, X_data: np.ndarray) -> np.ndarray:
        return np.eye(10)[self.predict(X_data)]


class DataTests(unittest.TestCase):
    def test_load_returns_reproducible_disjoint_stratified_splits(self) -> None:
        X, y, train_indices, val_indices, test_indices = load()
        second_splits = load()[2:]

        self.assertEqual((len(train_indices), len(val_indices), len(test_indices)), (1077, 360, 360))
        np.testing.assert_array_equal(train_indices, second_splits[0])
        np.testing.assert_array_equal(val_indices, second_splits[1])
        np.testing.assert_array_equal(test_indices, second_splits[2])

        all_indices = np.concatenate((train_indices, val_indices, test_indices))
        np.testing.assert_array_equal(np.sort(all_indices), np.arange(len(y)))
        self.assertEqual(X.shape[0], len(y))

        for label in np.unique(y):
            split_counts = [
                np.count_nonzero(y[indices] == label)
                for indices in (train_indices, val_indices, test_indices)
            ]
            self.assertTrue(all(count > 0 for count in split_counts))

    def test_normalize_scales_to_float32(self) -> None:
        normalized = normalize(np.array([[0, 8, 16]], dtype=np.int64))

        self.assertEqual(normalized.dtype, np.float32)
        np.testing.assert_allclose(normalized, [[0.0, 0.5, 1.0]])

    def test_normalize_rejects_non_finite_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize(np.array([[np.nan]]))


class MetricTests(unittest.TestCase):
    def test_compute_metrics_returns_expected_scores(self) -> None:
        X_data = np.arange(10, dtype=np.float64).reshape(-1, 1)
        y_data = np.arange(10)

        scores = compute_metrics(FixedClassifier(), X_data, y_data)

        self.assertEqual(scores["accuracy"], 1.0)
        self.assertEqual(scores["macro_f1"], 1.0)
        self.assertLess(scores["log_loss"], 1e-10)

    def test_compute_metrics_rejects_empty_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            compute_metrics(FixedClassifier(), np.empty((0, 1)), np.empty((0,), dtype=int))

    def test_compute_metrics_rejects_invalid_probabilities(self) -> None:
        class InvalidProbabilityClassifier(FixedClassifier):
            def predict_proba(self, X_data: np.ndarray) -> np.ndarray:
                return np.full((len(X_data), 10), np.nan)

        with self.assertRaisesRegex(ValueError, "probabilities"):
            compute_metrics(
                InvalidProbabilityClassifier(),
                np.array([[0.0]]),
                np.array([0]),
            )


class PlotInputTests(unittest.TestCase):
    def test_sample_grid_rejects_missing_class(self) -> None:
        X_train = np.zeros((9, 64))
        y_train = np.arange(9)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "samples.png"
            with self.assertRaisesRegex(ValueError, "digit 9"):
                save_sample_grid(X_train, y_train, output_path)
            self.assertFalse(output_path.exists())

    def test_error_grid_rejects_empty_error_indices(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "errors.png"
            with self.assertRaisesRegex(ValueError, "at least one"):
                save_error_grid(
                    np.zeros((1, 64)),
                    np.array([0]),
                    np.array([0]),
                    np.array([], dtype=int),
                    output_path,
                )
            self.assertFalse(output_path.exists())


class EvaluationReportTests(unittest.TestCase):
    def test_per_digit_metrics_writes_all_digits_and_scores(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 1])

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "per_digit_metrics.csv"
            save_per_digit_metrics(y_true, y_pred, output_path)
            metrics = pd.read_csv(output_path)

        self.assertEqual(metrics["digit"].tolist(), list(range(10)))
        self.assertAlmostEqual(metrics.loc[metrics["digit"] == 0, "precision"].item(), 1.0)
        self.assertAlmostEqual(metrics.loc[metrics["digit"] == 0, "recall"].item(), 0.5)
        self.assertAlmostEqual(metrics.loc[metrics["digit"] == 1, "precision"].item(), 2 / 3)
        self.assertAlmostEqual(metrics.loc[metrics["digit"] == 1, "recall"].item(), 1.0)


if __name__ == "__main__":
    unittest.main()
