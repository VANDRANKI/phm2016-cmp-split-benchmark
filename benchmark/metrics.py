"""Scores of a prediction and the block bootstrap of the later period."""
import numpy as np

from benchmark.data import GROUPS


def mean_squared_error(measured, predicted):
    return float(np.mean((measured - predicted) ** 2))


def r2_within_group(measured, predicted, group):
    """One minus the squared error over the spread of the runs around their group means."""
    spread = sum(np.sum((measured[group == name] - measured[group == name].mean()) ** 2)
                 for name in np.unique(group))
    return float(1 - np.sum((measured - predicted) ** 2) / spread)


def scores(measured, predicted, group):
    """Errors in the removal-rate units of the data set, pooled and per chamber group."""
    measured, predicted = np.asarray(measured, float), np.asarray(predicted, float)
    group = np.asarray(group)
    result = {"n_test": len(measured), "mse": mean_squared_error(measured, predicted),
              "mae": float(np.mean(np.abs(measured - predicted))),
              "r2": float(1 - np.sum((measured - predicted) ** 2)
                          / np.sum((measured - measured.mean()) ** 2)),
              "r2_within_group": r2_within_group(measured, predicted, group)}
    stage_a = np.char.startswith(group.astype(str), "A")
    for name, member in [("mse_stage_A", stage_a), ("mse_stage_B", ~stage_a)] + [
            (f"mse_{name}", group == name) for name in GROUPS]:
        result[name] = (mean_squared_error(measured[member], predicted[member])
                        if member.any() else np.nan)
    return result


def skill(mse, reference_mse):
    """One minus the error over the error of a reference on the same runs."""
    return 1 - mse / reference_mse


def block_bootstrap(squared_error, block_length, resamples, seed):
    """5th and 95th percentile of the mean squared error over blocks of consecutive runs."""
    rng = np.random.default_rng(seed)
    count = len(squared_error)
    starts = np.arange(count - block_length + 1)
    blocks = int(np.ceil(count / block_length))
    means = []
    for _ in range(resamples):
        chosen = rng.choice(starts, blocks)
        rows = (chosen[:, None] + np.arange(block_length)).ravel()[:count]
        means.append(squared_error[rows].mean())
    return np.percentile(means, [5, 95])
