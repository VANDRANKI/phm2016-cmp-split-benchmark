"""Model inputs built from the run table."""
import numpy as np
import pandas as pd

from benchmark.data import GROUPS, PRESSURES, RATE, STATISTICS, USAGE

USAGE_LAST = [f"{column}_last" for column in USAGE]


def group_codes(runs):
    """One-hot codes for stage and chamber group."""
    codes = pd.DataFrame(index=runs.index)
    for stage in ["A", "B"]:
        codes[f"stage_{stage}"] = (runs["STAGE"] == stage).astype(float)
    for group in GROUPS:
        codes[f"group_{group}"] = (runs["group"] == group).astype(float)
    return codes


def process_columns(runs):
    endings = tuple(f"_{name}" for name in STATISTICS)
    return ["duration"] + [c for c in runs.columns if c.endswith(endings)]


def main_features(runs):
    """Run duration, last usage counters, signal statistics and group codes."""
    process = process_columns(runs)
    columns = process[:1] + USAGE_LAST + process[1:]
    return pd.concat([runs[columns], group_codes(runs)], axis=1)


def preston_features(runs):
    """Usage counters, each mean pressure times mean stage rotation, and group codes."""
    features = runs[USAGE_LAST].copy()
    for column in PRESSURES:
        features[f"{column}_times_speed"] = runs[f"{column}_mean"] * runs["STAGE_ROTATION_mean"]
    return pd.concat([features, group_codes(runs)], axis=1)


def group_mean(train, runs):
    """Training mean of each run's chamber group, or of its stage for an unseen group."""
    by_group = train.groupby("group")[RATE].mean()
    by_stage = train.groupby("STAGE")[RATE].mean()
    overall = train[RATE].mean()
    return np.array([by_group.get(group, by_stage.get(stage, overall))
                     for group, stage in zip(runs["group"], runs["STAGE"])])


def stage_mean(train, runs):
    by_stage = train.groupby("STAGE")[RATE].mean()
    return np.array([by_stage.get(stage, train[RATE].mean()) for stage in runs["STAGE"]])


def earlier_rates(train, runs, count):
    """Removal rates of the latest earlier training runs of the same chamber group.

    Returns an array with one row per run and the nearest run first. A run is never its own
    neighbor. Missing neighbors take the group mean of the training runs.
    """
    rates = np.full((len(runs), count), np.nan)
    for group, members in train.groupby("group"):
        members = members.sort_values("start_time")
        times = members["start_time"].to_numpy()
        values = members[RATE].to_numpy()
        for row in np.flatnonzero(runs["group"].to_numpy() == group):
            position = np.searchsorted(times, runs["start_time"].to_numpy()[row], side="left")
            nearest = values[max(position - count, 0):position][::-1]
            rates[row, :len(nearest)] = nearest
    return np.where(np.isnan(rates), group_mean(train, runs)[:, None], rates)


def persistence(train, runs):
    """Removal rate of the latest earlier training run of the same chamber group."""
    return earlier_rates(train, runs, 1)[:, 0]

