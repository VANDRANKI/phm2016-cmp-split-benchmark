import unittest

import numpy as np
import pandas as pd

from analysis.accuracy_budget import add_wear_forms
from analysis.clock_test import shuffle_times
from benchmark.data import RATE, USAGE
from benchmark.features import earlier_rates, main_features, persistence
from tests.helpers import constructed_runs, run_table


class EarlierRatesTest(unittest.TestCase):
    def test_nearest_earlier_runs_first(self):
        train = run_table([1, 2, 3, 4], [10.0, 20.0, 30.0, 40.0])
        rates = earlier_rates(train, run_table([3.5], [0.0], first_wafer=50), 3)
        self.assertEqual(rates.tolist(), [[30.0, 20.0, 10.0]])

    def test_run_is_not_its_own_neighbor(self):
        train = run_table([1, 2, 3], [10.0, 20.0, 30.0])
        self.assertEqual(earlier_rates(train, train, 1)[:, 0].tolist(), [20.0, 10.0, 20.0])

    def test_unseen_group_takes_the_stage_mean(self):
        train = run_table([1, 2], [10.0, 20.0], group="A-456")
        test = run_table([5], [0.0], group="A-123")
        self.assertEqual(persistence(train, test).tolist(), [15.0])


class MainFeaturesTest(unittest.TestCase):
    def test_no_target_or_time_among_the_inputs(self):
        columns = main_features(constructed_runs()["training"]).columns
        self.assertEqual(len(columns), 1 + 6 + 13 * 4 + 5)
        self.assertNotIn(RATE, columns)
        self.assertNotIn("start_time", columns)


class WearFormsTest(unittest.TestCase):
    def test_reset_and_dresser_change(self):
        table = run_table([1, 2, 3, 4], [0.0] * 4)
        for column in USAGE:
            table[f"{column}_last"] = [5.0, 6.0, 1.0, 3.0]
        table["USAGE_OF_DRESSER_TABLE_last"] = [100.0, 110.0, 120.0, 130.0]
        first, second = add_wear_forms([table.iloc[[0, 2]].reset_index(drop=True),
                                        table.iloc[[1, 3]].reset_index(drop=True)])
        self.assertEqual(first["USAGE_OF_DRESSER_TABLE_last_within"].tolist(), [0.0, 0.0])
        self.assertEqual(second["USAGE_OF_DRESSER_TABLE_last_within"].tolist(), [10.0, 10.0])
        self.assertEqual(first["USAGE_OF_MEMBRANE_last_difference"].tolist(), [5.0, 1.0])
        self.assertEqual(second["USAGE_OF_MEMBRANE_last_difference"].tolist(), [1.0, 2.0])


class ShuffleTimesTest(unittest.TestCase):
    def test_times_stay_in_their_group(self):
        tables = [pd.concat([run_table([1.0, 2.0, 3.0], [0.0] * 3),
                             run_table([7.0, 8.0], [0.0] * 2, group="B-456")]),
                  run_table([4.0, 5.0], [0.0] * 2)]
        shuffled = pd.concat(shuffle_times(tables, seed=3))
        for group, times in [("A-123", [1, 2, 3, 4, 5]), ("B-456", [7, 8])]:
            part = shuffled[shuffled["group"] == group]
            self.assertEqual(sorted(part["shuffled_time"]), times)
        self.assertFalse(np.array_equal(shuffled["shuffled_time"], shuffled["start_time"]))


if __name__ == "__main__":
    unittest.main()
