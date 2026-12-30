"""Training and test runs of every split.

random                      a random 20% of the training runs is tested
random_matched_A-123/A-456  as random, with the training size of the chamber group split
chronological               the latest 20% of the runs of each chamber group is tested
chamber_group_A-123/A-456   one chamber group of stage A is tested, the other trains
official_test               the organizers' test set
official_validation         the organizers' validation set
"""
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.data import RATE, RUN, RUN_SETS, select_training_runs

HELD_OUT = ["A-123", "A-456"]
RANDOM_SPLITS = ["random"] + [f"random_matched_{group}" for group in HELD_OUT]
FIXED_SPLITS = (["chronological"] + [f"chamber_group_{group}" for group in HELD_OUT]
                + ["official_test", "official_validation"])


def split_seeds(name, settings):
    """Seeds of a random split, or a single None for a split without a random part."""
    if name == "random":
        return settings["splits"]["random_seeds"]
    if name.startswith("random_matched_"):
        return settings["splits"]["matched_seeds"]
    return [None]


def later_run_mask(training, test_share):
    """True for the latest runs of each chamber group."""
    later = np.zeros(len(training), bool)
    for _, members in training.groupby("group"):
        members = members.sort_values("start_time")
        later[members.index[int(round((1 - test_share) * len(members))):]] = True
    return later


def random_folds(count, seed, folds):
    """Fold number of each run, with folds of nearly equal size."""
    return np.random.default_rng(seed).permutation(count) % folds


def make_split(name, runs, settings, seed=None):
    """Return the training and test runs of a split.

    runs holds the tables training, test and validation.
    """
    training = runs["training"]
    test_share = settings["splits"]["test_share"]
    if name == "official_test":
        return training, runs["test"]
    if name == "official_validation":
        return training, runs["validation"]
    if name == "chronological":
        later = later_run_mask(training, test_share)
        return (training[~later].sort_values(["group", "start_time"]).reset_index(drop=True),
                training[later].sort_values("start_time").reset_index(drop=True))
    stage_a = training[training["STAGE"] == "A"]
    if name.startswith("chamber_group_"):
        held_out = stage_a["group"] == name.removeprefix("chamber_group_")
        return (stage_a[~held_out].reset_index(drop=True),
                stage_a[held_out].reset_index(drop=True))
    order = np.random.default_rng(seed).permutation(len(training))
    test_size = int(round(test_share * len(training)))
    if name == "random":
        tested = np.zeros(len(training), bool)
        tested[order[:test_size]] = True
        return (training[~tested].reset_index(drop=True),
                training[tested].reset_index(drop=True))
    if name.startswith("random_matched_"):
        group = name.removeprefix("random_matched_")
        train_size = int((stage_a["group"] != group).sum())
        return (training.iloc[order[test_size:test_size + train_size]].reset_index(drop=True),
                training.iloc[order[:test_size]].reset_index(drop=True))
    raise ValueError(f"unknown split {name}")


def split_table(name, runs, settings):
    """Run identifiers of a split with the role of each run."""
    if name in FIXED_SPLITS:
        parts = zip(["train", "test"], make_split(name, runs, settings))
        table = pd.concat([part.assign(role=role) for role, part in parts])
        table["order"] = table.groupby(["role", "group"])["start_time"].rank(method="first")
        table["order"] = table["order"].astype(int)
        return (table.sort_values(["role", "group", "order"], ascending=[False, True, True])
                [RUN + ["group", "role", "order"]])
    table = runs["training"][RUN + ["group"]].copy()
    keys = pd.MultiIndex.from_frame(table[RUN])
    for seed in split_seeds(name, settings):
        roles = pd.Series("unused", index=keys)
        for role, part in zip(["train", "test"], make_split(name, runs, settings, seed)):
            roles[pd.MultiIndex.from_frame(part[RUN])] = role
        table[f"seed_{seed}"] = roles.to_numpy()
    return table


def fold_table(training, settings):
    """Fold number of every training run for each fold seed."""
    table = training[RUN + ["group"]].copy()
    for seed in settings["splits"]["fold_seeds"]:
        table[f"seed_{seed}"] = random_folds(len(training), seed, settings["splits"]["folds"])
    return table


def delay_table(training, settings):
    """Position of every training run in its chamber group and the runs that are scored."""
    table = training.assign(
        scored=later_run_mask(training, settings["splits"]["test_share"]).astype(int),
        order=training.groupby("group")["start_time"].rank(method="first").astype(int))
    return table.sort_values(["group", "order"])[RUN + ["group", "order", "scored"]]


def write_splits(all_runs, settings, folder):
    """Write the run identifiers of every split of both run sets."""
    limit = settings["removal_rate_limit"]
    for run_set in RUN_SETS:
        target = Path(folder) / run_set
        target.mkdir(parents=True, exist_ok=True)
        runs = dict(all_runs, training=select_training_runs(all_runs["training"], run_set, limit))
        for name in RANDOM_SPLITS + FIXED_SPLITS:
            write_table(split_table(name, runs, settings), target / f"{name}.csv")
    training = all_runs["training"]
    kept = select_training_runs(training, "extreme_runs_removed", limit)
    target = Path(folder) / "extreme_runs_removed"
    write_table(fold_table(kept, settings), target / "random_five_fold.csv")
    write_table(delay_table(kept, settings), target / "measurement_delay.csv")
    extreme = training[training[RATE] > limit].sort_values(RUN)
    write_table(extreme[RUN + ["group"]], Path(folder) / "removed_extreme_runs.csv")


def write_table(table, path):
    table.to_csv(path, index=False, lineterminator="\n")
