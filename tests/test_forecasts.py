import unittest

import numpy as np
import pandas as pd

from models import PERSISTENCE, split_forecasts, train_models
from stock_data import load_stock_data


class ForecastTests(unittest.TestCase):
    def test_ticker_with_gap_crossing_cutoff(self):
        data = pd.DataFrame({
            "Ticker": ["A"] * 5 + ["B"] * 3,
            "Date": pd.to_datetime([1, 2, 3, 4, 5, 1, 4, 5], unit="D"),
            "Rolling_Volatility_10": [1, 2, 3, 4, 5, 10, 40, 50],
        })
        train, test, cutoff = split_forecasts(data.iloc[::-1], 0.5)
        self.assertEqual(cutoff, data.loc[2, "Date"])
        self.assertEqual(train["Target_Volatility"].tolist(), [2])
        self.assertEqual(test["Target_Volatility"].tolist(), [4, 5, 50])

    def test_all_dashboard_cutoffs(self):
        data = load_stock_data()
        for percent in range(60, 86, 5):
            with self.subTest(percent=percent):
                train, test, cutoff = split_forecasts(data, percent / 100)
                self.assertLess(train["Target_Date"].max(), cutoff)
                self.assertEqual(test["Date"].min(), cutoff)
                self.assertTrue((train["Date"] < train["Target_Date"]).all())

    def test_persistence_uses_current_unscaled_values(self):
        results = train_models()
        test = results["test_df"]
        current = test["Rolling_Volatility_10"].to_numpy()
        np.testing.assert_array_equal(results["reg_preds"][PERSISTENCE], current)
        errors = current - test["Target_Volatility"].to_numpy()
        scores = results["reg_results_df"].set_index("Model").loc[PERSISTENCE]
        self.assertAlmostEqual(scores["MAE"], np.mean(np.abs(errors)))
        self.assertAlmostEqual(scores["RMSE"], np.sqrt(np.mean(errors**2)))
