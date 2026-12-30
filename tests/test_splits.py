import unittest

import pandas as pd

from benchmark.data import RUN
from benchmark.splits import (FIXED_SPLITS, RANDOM_SPLITS, later_run_mask, make_split,
                              random_folds, split_seeds, split_table)
from tests.helpers import constructed_runs, run_table, settings


def keys(table):
    return set(table[RUN].itertuples(index=False, name=None))


class SplitTest(unittest.TestCase):
    def test_training_and_test_runs_are_disjoint(self):
        for name in FIXED_SPLITS + RANDOM_SPLITS:
            for seed in split_seeds(name, settings()):
                train, test = make_split(name, constructed_runs(), settings(), seed)
                self.assertTrue(len(train) and len(test), name)
                self.assertFalse(keys(train) & keys(test), name)

    def test_chronological_split_tests_the_latest_runs_of_each_group(self):
        train, test = make_split("chronological", constructed_runs(), settings())
        for group, part in test.groupby("group"):
            earlier = train[train["group"] == group]["start_time"]
            self.assertLess(earlier.max(), part["start_time"].min())

    def test_matched_split_has_the_chamber_group_training_size(self):
        for group in ["A-123", "A-456"]:
            train, _ = make_split(f"chamber_group_{group}", constructed_runs(), settings())
            matched, _ = make_split(f"random_matched_{group}", constructed_runs(), settings(), 100)
            self.assertEqual(len(train), len(matched))

    def test_later_runs_do_not_depend_on_the_row_order(self):
        table = run_table([5, 1, 4, 2, 3], [0.0] * 5)
        self.assertEqual(later_run_mask(table, 0.2).tolist(), [True] + [False] * 4)

    def test_folds_differ_by_at_most_one_run(self):
        sizes = pd.Series(random_folds(1977, 1000, 5)).value_counts()
        self.assertLessEqual(sizes.max() - sizes.min(), 1)


class SplitTableTest(unittest.TestCase):
    def test_table_lists_the_runs_of_the_split(self):
        for name in ["random", "random_matched_A-123", "chronological"]:
            table = split_table(name, constructed_runs(), settings())
            seed = split_seeds(name, settings())[0]
            column = "role" if seed is None else f"seed_{seed}"
            for role, part in zip(["train", "test"],
                                  make_split(name, constructed_runs(), settings(), seed)):
                self.assertEqual(keys(table[table[column] == role]), keys(part))


if __name__ == "__main__":
    unittest.main()
