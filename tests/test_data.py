import unittest

import pandas as pd

from benchmark.data import (RATE, SIGNALS, USAGE, load_runs, select_training_runs,
                            summarize_runs)
from tests.helpers import constructed_folder


def signal_rows(chambers, stage="A"):
    table = pd.DataFrame({"TIMESTAMP": [10.0, 11.0, 14.0], "WAFER_ID": 7, "STAGE": stage,
                          "CHAMBER": chambers})
    for column in USAGE + SIGNALS:
        table[column] = [1.0, 2.0, 6.0]
    return table


class SummarizeRunsTest(unittest.TestCase):
    def test_statistics_of_one_run(self):
        run = summarize_runs(signal_rows([1, 2, 3])).iloc[0]
        self.assertEqual(run["start_time"], 10.0)
        self.assertEqual(run["duration"], 4.0)
        self.assertEqual(run["USAGE_OF_DRESSER_last"], 6.0)
        self.assertEqual(run["WAFER_ROTATION_mean"], 3.0)
        self.assertEqual(run["WAFER_ROTATION_max"], 6.0)

    def test_chamber_group_follows_stage_and_chambers(self):
        groups = [summarize_runs(signal_rows(chambers, stage)).iloc[0]["group"]
                  for chambers, stage in [([1, 2, 3], "A"), ([4, 5, 6], "A"), ([4, 5, 6], "B")]]
        self.assertEqual(groups, ["A-123", "A-456", "B-456"])

    def test_single_row_run_has_no_missing_values(self):
        run = summarize_runs(signal_rows([4, 5, 6]).head(1))
        self.assertFalse(run.isna().any().any())


class LoadRunsTest(unittest.TestCase):
    def test_sets_and_extreme_run(self):
        runs = load_runs(constructed_folder().name)
        self.assertEqual({name: len(table) for name, table in runs.items()},
                         {"training": 120, "test": 30, "validation": 30})
        kept = select_training_runs(runs["training"], "extreme_runs_removed", 4000)
        self.assertEqual(len(kept), 119)
        self.assertLess(kept[RATE].max(), 4000)
        self.assertEqual(len(select_training_runs(runs["training"], "all_runs", 4000)), 120)


if __name__ == "__main__":
    unittest.main()
