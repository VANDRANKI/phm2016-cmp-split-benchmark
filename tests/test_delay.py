import unittest

import numpy as np

from analysis.measurement_delay import available_runs, latest_measured
from tests.helpers import run_table


class DelayTest(unittest.TestCase):
    def setUp(self):
        self.training = run_table([1, 2, 3, 4, 5, 6], [10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        self.later = np.array([False] * 4 + [True] * 2)

    def test_previous_run_at_two_delays(self):
        self.assertEqual(latest_measured(self.training, self.later, 0, 1).tolist(), [40.0, 50.0])
        self.assertEqual(latest_measured(self.training, self.later, 2, 1).tolist(), [20.0, 30.0])

    def test_mean_of_latest_runs(self):
        self.assertEqual(latest_measured(self.training, self.later, 0, 2).tolist(), [35.0, 45.0])

    def test_models_see_no_run_inside_the_delay(self):
        self.assertEqual(available_runs(self.training, 5, 0).tolist(),
                         [True] * 4 + [False] * 2)
        self.assertEqual(available_runs(self.training, 5, 2).tolist(),
                         [True] * 2 + [False] * 4)


if __name__ == "__main__":
    unittest.main()
