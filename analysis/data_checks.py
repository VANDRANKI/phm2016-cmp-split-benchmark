"""Chamber groups, time ranges and removal-rate structure of the challenge data."""
import numpy as np
import pandas as pd

from benchmark.data import GROUPS, RATE, RUN


def set_table(runs):
    """Runs per chamber group of each set and their overlap with the training set."""
    training = runs["training"]
    trained = set(training[RUN].itertuples(index=False, name=None))
    limits = training.groupby("group").agg(first=("start_time", "min"), last=("end_time", "max"))
    rows = []
    for name, table in runs.items():
        for group in GROUPS:
            part = table[table["group"] == group]
            inside = ((part["start_time"] >= limits.loc[group, "first"])
                      & (part["end_time"] <= limits.loc[group, "last"]))
            shared = [key in trained for key in part[RUN].itertuples(index=False, name=None)]
            rows.append({"set": name, "group": group, "runs": len(part),
                         "inside_training_period": int(inside.sum()),
                         "shared_with_training": sum(shared) if name != "training" else ""})
    return pd.DataFrame(rows)


def rate_table(training):
    """Correlation of consecutive runs and variance share, without the extreme runs."""
    rows = []
    rate = training[RATE]
    within = ((rate - training.groupby("group")[RATE].transform("mean")) ** 2).sum()
    share = 1 - within / ((rate - rate.mean()) ** 2).sum()
    rows.append({"quantity": "share of variance between chamber groups", "group": "all",
                 "value": share})
    for group, part in training.groupby("group"):
        ordered = part.sort_values("start_time")[RATE].to_numpy()
        rows.append({"quantity": "correlation of consecutive runs", "group": group,
                     "value": np.corrcoef(ordered[:-1], ordered[1:])[0, 1]})
    return pd.DataFrame(rows)
