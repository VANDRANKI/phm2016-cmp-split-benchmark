import unittest

import numpy as np
import pandas as pd

from analysis.split_comparison import fit_and_predict, prediction_table
from benchmark.data import RATE, RUN
from benchmark.metrics import block_bootstrap, scores
from benchmark.splits import make_split
from score import score_predictions
from tests.helpers import constructed_runs, settings


class MetricsTest(unittest.TestCase):
    def test_group_means_explain_nothing_within_the_groups(self):
        group = np.array(["A-123", "A-123", "B-456", "B-456"])
        result = scores([1.0, 3.0, 11.0, 13.0], [2.0, 2.0, 12.0, 12.0], group)
        self.assertEqual(result["mse"], 1.0)
        self.assertAlmostEqual(result["r2_within_group"], 0.0)
        self.assertGreater(result["r2"], 0.9)
        self.assertEqual(result["mse_stage_B"], 1.0)

    def test_bootstrap_of_a_constant_error(self):
        self.assertEqual(block_bootstrap(np.full(50, 2.0), 20, 100, 0).tolist(), [2.0, 2.0])


class ScorePredictionsTest(unittest.TestCase):
    def setUp(self):
        self.test = make_split("chronological", constructed_runs(), settings())[1]

    def test_perfect_prediction_in_any_row_order(self):
        predictions = self.test[RUN].assign(model=self.test[RATE]).sample(frac=1, random_state=0)
        row = score_predictions(predictions, "chronological", constructed_runs(), settings())
        self.assertEqual(row["mse"].iloc[0], 0.0)
        self.assertEqual(row["skill_vs_persistence"].iloc[0], 1.0)

    def test_missing_and_repeated_runs_are_refused(self):
        predictions = self.test[RUN].assign(model=1.0)
        for broken in [predictions.iloc[1:], predictions.iloc[[0, *range(len(predictions))]]]:
            with self.assertRaises(SystemExit):
                score_predictions(broken, "chronological", constructed_runs(), settings())

    def assert_refused(self, predictions, split):
        with self.assertRaises(SystemExit):
            score_predictions(predictions, split, constructed_runs(), settings())

    def test_infinite_foreign_and_absent_predictions_are_refused(self):
        predictions = self.test[RUN].assign(model=1.0)
        self.assert_refused(predictions.assign(model=np.inf), "chronological")
        foreign = predictions.iloc[[0]].assign(WAFER_ID=-1)
        self.assert_refused(pd.concat([predictions, foreign]), "chronological")
        self.assert_refused(self.test[RUN], "chronological")

    def test_random_split_needs_exactly_the_listed_seeds(self):
        parts = [make_split("random", constructed_runs(), settings(), seed)[1][RUN]
                 .assign(seed=float(seed), model=1.0) for seed in [0, 1]]
        table = score_predictions(pd.concat(parts), "random", constructed_runs(), settings())
        self.assertEqual(table["seed"].tolist(), [0, 1])
        self.assert_refused(parts[0], "random")
        self.assert_refused(parts[0].drop(columns="seed"), "random")
        self.assert_refused(pd.concat(parts).replace({"seed": {1: 777}}), "random")

    def test_repeated_fits_on_a_fixed_split(self):
        predictions = pd.concat([self.test[RUN].assign(seed=seed, model=1.0) for seed in [3, 4]])
        table = score_predictions(predictions, "chronological", constructed_runs(), settings())
        self.assertEqual(len(table), 2)

    def test_delay_split_has_no_persistence_reference(self):
        predictions = pd.concat([self.test[RUN].assign(delay=delay, model=1.0)
                                 for delay in [0, 2]])
        table = score_predictions(predictions, "measurement_delay", constructed_runs(),
                                  settings())
        self.assertNotIn("skill_vs_persistence", table)
        self.assert_refused(predictions.replace({"delay": {2: 3}}), "measurement_delay")


class PredictionTableTest(unittest.TestCase):
    def test_no_column_repeats_measured_rates(self):
        train, test = make_split("chronological", constructed_runs(), settings())
        predictions, chosen = fit_and_predict(train, test, settings())
        table = prediction_table(test, predictions)
        self.assertNotIn("persistence", table)
        self.assertEqual(len(table.columns), 2 + 2 + 10)
        self.assertEqual(len(chosen), 8)


if __name__ == "__main__":
    unittest.main()
