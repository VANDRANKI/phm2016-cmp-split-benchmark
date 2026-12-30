"""The main comparison with fewer signals and fixed model settings.

It reads the zip files directly and draws its own random splits, so it checks the result without
the code of the benchmark folder.
"""
import io
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold

SIGNALS = ["PRESSURIZED_CHAMBER_PRESSURE", "MAIN_OUTER_AIR_BAG_PRESSURE",
           "CENTER_AIR_BAG_PRESSURE", "RETAINER_RING_PRESSURE", "RIPPLE_AIR_BAG_PRESSURE",
           "SLURRY_FLOW_LINE_A", "SLURRY_FLOW_LINE_B", "SLURRY_FLOW_LINE_C", "WAFER_ROTATION",
           "STAGE_ROTATION", "HEAD_ROTATION", "EDGE_AIR_BAG_PRESSURE"]
COUNTERS = ["USAGE_OF_BACKING_FILM", "USAGE_OF_DRESSER", "USAGE_OF_POLISHING_TABLE",
            "USAGE_OF_DRESSER_TABLE", "USAGE_OF_MEMBRANE", "USAGE_OF_PRESSURIZED_SHEET"]
KEY = ["WAFER_ID", "STAGE"]
TARGET = "AVG_REMOVAL_RATE"
RATE_FILES = {"training": "CMP-training-removalrate.csv",
              "test": "orig_CMP-test-removalrate.csv",
              "validation": "orig_CMP-validation-removalrate.csv"}


def read_zip_files(folder):
    """Return the joined time series and the removal rates of each set."""
    series, rates = {name: [] for name in RATE_FILES}, {}
    for path in sorted(Path(folder).glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                name = PurePosixPath(member).name
                if "__MACOSX" in member or not name.endswith(".csv"):
                    continue
                if "removalrate" in name:
                    for part, file_name in RATE_FILES.items():
                        if name == file_name:
                            rates[part] = pd.read_csv(io.BytesIO(archive.read(member)))
                    continue
                part = next(key for key in RATE_FILES if key in name)
                series[part].append(pd.read_csv(io.BytesIO(archive.read(member))))
    return {part: pd.concat([t for t in tables if len(t)], ignore_index=True)
            for part, tables in series.items()}, rates


def run_features(series, rates):
    grouped = series.groupby(KEY, sort=False)
    statistics = grouped[SIGNALS].agg(["mean", "std", "min", "max"])
    statistics.columns = ["_".join(column) for column in statistics.columns]
    table = pd.concat([statistics, grouped[COUNTERS].last()], axis=1)
    table["length"] = grouped["TIMESTAMP"].max() - grouped["TIMESTAMP"].min()
    inputs = list(table.columns)
    table["begin"] = grouped["TIMESTAMP"].min()
    table["first_half"] = grouped["CHAMBER"].first() <= 3
    table = table.reset_index().merge(rates[KEY + [TARGET]], on=KEY)
    table["group"] = table["STAGE"] + np.where(table["first_half"], "-123", "-456")
    return table, inputs


def input_matrix(table, inputs):
    codes = [(table["group"] == name).to_numpy(float) for name in ["A-123", "A-456", "B-456"]]
    return np.column_stack([table[inputs].fillna(0.0).to_numpy(float), *codes])


def build(name, seed, settings, jobs):
    if name == "random_forest":
        return RandomForestRegressor(**settings[name], random_state=seed, n_jobs=jobs)
    return GradientBoostingRegressor(**settings[name], random_state=seed)


def error(model, inputs, rate):
    return float(np.mean((model.predict(inputs) - rate) ** 2))


def run(folder, settings, limit, jobs):
    """Return the errors of both tree models under every design."""
    series, rates = read_zip_files(folder)
    tables = {}
    for part in RATE_FILES:
        tables[part], names = run_features(series[part], rates[part])
    training = tables["training"]
    training = training[training[TARGET] <= limit].reset_index(drop=True)
    inputs, rate = input_matrix(training, names), training[TARGET].to_numpy()
    later = np.zeros(len(training), bool)
    for _, members in training.groupby("group"):
        members = members.sort_values("begin")
        later[members.index[int(round(0.8 * len(members))):]] = True
    rows = []
    for name in ["gradient_boosting", "random_forest"]:
        errors = []
        for seed in settings["seeds"]:
            order = np.random.RandomState(seed).permutation(len(rate))
            size = int(0.8 * len(rate))
            train, test = order[:size], order[size:]
            model = build(name, seed, settings, jobs).fit(inputs[train], rate[train])
            errors.append(error(model, inputs[test], rate[test]))
        rows.append((name, "random", np.mean(errors), min(errors), max(errors)))
        errors = []
        for seed in settings["fold_seeds"]:
            predicted = np.zeros(len(rate))
            for train, test in KFold(5, shuffle=True, random_state=seed).split(inputs):
                model = build(name, seed, settings, jobs).fit(inputs[train], rate[train])
                predicted[test] = model.predict(inputs[test])
            errors.append(float(np.mean((predicted[later] - rate[later]) ** 2)))
        rows.append((name, "later runs, random folds", np.mean(errors), min(errors),
                     max(errors)))
        model = build(name, 0, settings, jobs).fit(inputs[~later], rate[~later])
        rows.append((name, "chronological", error(model, inputs[later], rate[later]), np.nan,
                     np.nan))
        model = build(name, 0, settings, jobs).fit(inputs, rate)
        for part in ["test", "validation"]:
            table = tables[part]
            rows.append((name, f"official_{part}", error(model, input_matrix(table, names),
                                                         table[TARGET].to_numpy()), np.nan, np.nan))
    return pd.DataFrame(rows, columns=["model", "design", "mse", "mse_min", "mse_max"])
