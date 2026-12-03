import unittest
import numpy as np

from tsfm_oos.evaluation.metrics import compute_metrics


class MetricTests(unittest.TestCase):
    def test_perfect_prediction(self):
        context = np.arange(1, 30, dtype=float)
        truth = np.array([30., 31., 32.])
        scores = compute_metrics(
            context, truth, truth, truth, truth, seasonality=1
        )
        self.assertEqual(scores["mae"], 0.0)
        self.assertEqual(scores["rmse"], 0.0)
        self.assertEqual(scores["wape"], 0.0)
        self.assertEqual(scores["coverage_80"], 1.0)

    def test_nan_future_values_are_masked(self):
        context = np.arange(1, 30, dtype=float)
        truth = np.array([30., np.nan, 32.])
        prediction = np.array([30., 31., 32.])
        scores = compute_metrics(
            context, truth, prediction, prediction, prediction, seasonality=1
        )
        self.assertEqual(scores["n_valid"], 2)
        self.assertEqual(scores["mae"], 0.0)


if __name__ == "__main__":
    unittest.main()
