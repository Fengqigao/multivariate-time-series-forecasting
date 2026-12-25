"""Unit tests for chronological windows, scaling, metrics and model shape."""
import importlib.util
import unittest
import numpy as np
import pandas as pd

from src.data import make_windows, prepare_data, inverse_targets
from src.evaluation import metrics_table, local_mask
from src.train import parse_args


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.values = np.arange(1000*5, dtype=float).reshape(1000, 5)

    def test_windows(self):
        x, y, j = make_windows(self.values, "v3")
        self.assertEqual(x.shape, (888, 16, 10))
        np.testing.assert_array_equal(x[0, :, :5], self.values[96:112])
        np.testing.assert_array_equal(x[0, :, 5:], self.values[:16])
        np.testing.assert_array_equal(y[0], self.values[112, :2])
        self.assertEqual(j[0], 112)

    def test_aligned_split_and_scaler(self):
        outputs = [prepare_data(self.values[:, :4] if v=="v1" else self.values, v) for v in ("v1","v2","v3")]
        for train, _, test, y, indices, scaler in outputs:
            np.testing.assert_array_equal(indices, outputs[0][4])
            self.assertEqual(train.shape[1], 16)
            self.assertEqual(scaler.n_samples_seen_, indices[0])
            np.testing.assert_allclose(inverse_targets(y, scaler), self.values[indices,:2])
            self.assertGreater(y.max(), 1.0)

    def test_legacy(self):
        *_, indices, scaler = prepare_data(self.values, "v3", "legacy")
        self.assertEqual(indices[0], 112 + int(0.8*(1000-112)))
        self.assertEqual(scaler.n_samples_seen_, 1000)

    def test_week(self):
        dates = pd.Series(pd.date_range("2022-06-01", "2022-06-08", freq="15min"))
        self.assertEqual(local_mask(dates).sum(), 672)
        self.assertEqual(local_mask(dates, legacy=True).sum(), 577)

    def test_metrics(self):
        f = pd.DataFrame({"Timestamp": pd.date_range("2022-06-01", periods=3, freq="15min"),
                          "True_Real_kW":[1,2,3], "True_Reactive_kVAr":[2,3,4],
                          "LSTM_Pred_Real_kW":[2,3,4], "LSTM_Pred_Reactive_kVAr":[2,3,4]})
        m = metrics_table(f, ["LSTM"])
        self.assertEqual(m.iloc[0].RMSE, 1)
        self.assertEqual(m.iloc[1].RMSE, 0)

    def test_cli(self):
        self.assertEqual(parse_args(["--quick"], "v3").epochs, 1)
        self.assertEqual(parse_args(["--benchmark"]).epochs, 40)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_model_shapes(self):
        import torch
        from src.models import LSTMModel, GRUModel, NARXModel, TCNModel
        for n in (4,5,10):
            x = torch.randn(2,16,n)
            for model in (LSTMModel(n,8,2), GRUModel(n,8,2), NARXModel(n,16,2), TCNModel(n,8,2)):
                y = model(x)
                self.assertEqual(tuple(y.shape), (2,2))
                y.sum().backward()


if __name__ == "__main__":
    unittest.main()
