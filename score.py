"""Score a file of predictions on one of the splits.

    python score.py --data data --split chronological --predictions my_predictions.csv

The file holds WAFER_ID, STAGE and one column of predictions per model, with one row for every
test run of the split. Files of a random split need a seed column with the seeds of
config/settings.yaml. Files of the measurement_delay split need a delay column. On the other
splits a seed column may number repeated fits of a model. Skills compare the error with the
error of the chamber group mean and of persistence on the same runs.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from benchmark.data import RATE, RUN, RUN_SETS, load_runs, select_training_runs
from benchmark.features import group_mean, persistence
from benchmark.metrics import mean_squared_error, scores, skill
from benchmark.splits import FIXED_SPLITS, RANDOM_SPLITS, make_split, split_seeds

SETTINGS = Path(__file__).resolve().parent / "config" / "settings.yaml"
DELAY_SPLIT = "measurement_delay"


def check_columns(predictions, split, settings):
    """Return the name of the repeat column, or None, after checking its values."""
    absent = [column for column in RUN if column not in predictions]
    if absent:
        raise SystemExit(f"The file has no column {', '.join(absent)}.")
    if not [column for column in predictions if column not in RUN + ["seed", "delay"]]:
        raise SystemExit("The file has no column of predictions.")
    if "delay" in predictions and split != DELAY_SPLIT:
        raise SystemExit(f"Only {DELAY_SPLIT} takes a delay column.")
    if split == DELAY_SPLIT:
        repeat, expected = "delay", settings["measurement_delay"]["delays"]
    elif split in RANDOM_SPLITS:
        repeat, expected = "seed", split_seeds(split, settings)
    elif "seed" in predictions:
        repeat, expected = "seed", predictions["seed"].dropna().unique()
    else:
        return None
    if repeat not in predictions:
        raise SystemExit(f"{split} needs a {repeat} column.")
    if predictions[repeat].isna().any() or set(predictions[repeat]) != set(expected):
        raise SystemExit(f"The {repeat} column of {split} must hold exactly these values: "
                         f"{', '.join(str(value) for value in expected)}.")
    return repeat


def align(test, predictions):
    """Return the predictions in the order of the test runs."""
    if predictions.duplicated(RUN).any():
        raise SystemExit("The predictions hold a run more than once.")
    merged = test[RUN].merge(predictions, on=RUN, how="left")
    models = merged.drop(columns=RUN)
    missing = int((~np.isfinite(models.to_numpy(float))).any(axis=1).sum())
    if missing:
        raise SystemExit(f"{missing} of {len(test)} test runs have no finite prediction.")
    if len(predictions) != len(test):
        raise SystemExit(f"{len(predictions) - len(test)} predictions are for runs outside the "
                         "test part. Check --split and --run-set.")
    return models


def score_predictions(predictions, split, runs, settings):
    """Return one row of scores per model, and per seed or delay when the file has them."""
    repeat = check_columns(predictions, split, settings)
    parts = predictions.groupby(repeat) if repeat else [(None, predictions)]
    rows = []
    for value, part in parts:
        if split in RANDOM_SPLITS:
            train, test = make_split(split, runs, settings, int(value))
        else:
            train, test = make_split("chronological" if split == DELAY_SPLIT else split, runs,
                                     settings)
        aligned = align(test, part.drop(columns=repeat) if repeat else part)
        references = {"group_mean": group_mean(train, test)}
        if split != DELAY_SPLIT:
            references["persistence"] = persistence(train, test)
        for model in aligned:
            row = {repeat: value} if repeat else {}
            row.update({"model": model, **scores(test[RATE], aligned[model], test["group"])})
            for name, predicted in references.items():
                row[f"skill_vs_{name}"] = skill(row["mse"],
                                                mean_squared_error(test[RATE], predicted))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data", help="folder written by download_data.py")
    parser.add_argument("--split", required=True,
                        choices=FIXED_SPLITS + RANDOM_SPLITS + [DELAY_SPLIT])
    parser.add_argument("--predictions", required=True, help="CSV file with the predictions")
    parser.add_argument("--run-set", choices=RUN_SETS, default=RUN_SETS[0],
                        help="training runs used for the models (default %(default)s)")
    parser.add_argument("--out", help="CSV file for the scores")
    arguments = parser.parse_args()
    settings = yaml.safe_load(SETTINGS.read_text(encoding="utf-8"))
    runs = load_runs(arguments.data)
    runs["training"] = select_training_runs(runs["training"], arguments.run_set,
                                            settings["removal_rate_limit"])
    table = score_predictions(pd.read_csv(arguments.predictions), arguments.split, runs, settings)
    if arguments.out:
        table.to_csv(arguments.out, index=False)
    columns = [c for c in ["seed", "delay", "model", "n_test", "mse", "mae", "r2",
                           "r2_within_group", "skill_vs_group_mean", "skill_vs_persistence"]
               if c in table]
    print(f"split {arguments.split}, run set {arguments.run_set}")
    print(table[columns].to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
