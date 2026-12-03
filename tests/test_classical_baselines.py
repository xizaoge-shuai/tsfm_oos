import unittest
import numpy as np
from types import SimpleNamespace

from baselines.classical.last_value import LastValueAdapter
from baselines.classical.seasonal_naive import SeasonalNaiveAdapter


def record(series_id, context, seasonality):
    return SimpleNamespace(
        series_id=series_id,
        context=np.asarray(context, dtype=np.float32),
        seasonality=seasonality,
    )


class ClassicalBaselineTests(unittest.TestCase):
    def test_last_value(self):
        rec = record("a", [1, 2, 3], 1)
        result = LastValueAdapter().predict_batch([rec], 4)["a"]
        np.testing.assert_array_equal(result.q50, [3, 3, 3, 3])

    def test_seasonal_naive_repeats_cycle(self):
        rec = record("a", [1, 2, 3, 4], 2)
        result = SeasonalNaiveAdapter().predict_batch([rec], 5)["a"]
        np.testing.assert_array_equal(result.q50, [3, 4, 3, 4, 3])


if __name__ == "__main__":
    unittest.main()
