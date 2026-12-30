"""Read the challenge files into one table with a row per run.

A run is one wafer in one polishing stage, identified by WAFER_ID and STAGE.
"""
from pathlib import Path

import pandas as pd

USAGE = ["USAGE_OF_BACKING_FILM", "USAGE_OF_DRESSER", "USAGE_OF_POLISHING_TABLE",
         "USAGE_OF_DRESSER_TABLE", "USAGE_OF_MEMBRANE", "USAGE_OF_PRESSURIZED_SHEET"]
PRESSURES = ["PRESSURIZED_CHAMBER_PRESSURE", "MAIN_OUTER_AIR_BAG_PRESSURE",
             "CENTER_AIR_BAG_PRESSURE", "RETAINER_RING_PRESSURE", "RIPPLE_AIR_BAG_PRESSURE",
             "EDGE_AIR_BAG_PRESSURE"]
SIGNALS = PRESSURES + ["SLURRY_FLOW_LINE_A", "SLURRY_FLOW_LINE_B", "SLURRY_FLOW_LINE_C",
                       "WAFER_ROTATION", "STAGE_ROTATION", "HEAD_ROTATION",
                       "DRESSING_WATER_STATUS"]
STATISTICS = ["mean", "std", "min", "max"]
GROUPS = ["A-123", "A-456", "B-456"]
RATE = "AVG_REMOVAL_RATE"
RUN = ["WAFER_ID", "STAGE"]
RUN_SETS = ["extreme_runs_removed", "all_runs"]


def find(folder, pattern):
    """Return the first path below folder that matches pattern, in sorted order."""
    matches = [p for p in sorted(Path(folder).rglob(pattern)) if "__MACOSX" not in p.parts]
    if not matches:
        raise SystemExit(f"No {pattern} below {folder}. Run download_data.py first.")
    return matches[0]


def read_signals(folder):
    """Return the time series of all runs in a folder as one table."""
    files = sorted(p for p in Path(folder).glob("*.csv") if "removalrate" not in p.name.lower())
    tables = [table for table in map(pd.read_csv, files) if len(table)]
    signals = pd.concat(tables, ignore_index=True)
    signals["CHAMBER"] = signals["CHAMBER"].astype(float).astype(int)
    return signals.sort_values(RUN + ["TIMESTAMP"])


def summarize_runs(signals):
    """Return one row per run: times, last usage counters, signal statistics, chamber group."""
    grouped = signals.groupby(RUN, sort=False)
    runs = grouped["TIMESTAMP"].agg(start_time="min", end_time="max")
    runs["duration"] = runs["end_time"] - runs["start_time"]
    for column in USAGE:
        runs[f"{column}_last"] = grouped[column].last()
    for column in SIGNALS:
        statistics = grouped[column].agg(STATISTICS)
        statistics.columns = [f"{column}_{name}" for name in STATISTICS]
        runs = runs.join(statistics)
    first_chambers = grouped["CHAMBER"].max() <= 3
    stages = runs.index.get_level_values("STAGE")
    runs["group"] = [f"{stage}-{'123' if first else '456'}"
                     for stage, first in zip(stages, first_chambers)]
    # A run with a single row has no standard deviation.
    return runs.reset_index().fillna(0.0)


def attach_removal_rate(runs, rate_file):
    rates = pd.read_csv(rate_file)
    rates[RATE] = pd.to_numeric(rates[RATE], errors="coerce")
    merged = runs.merge(rates.dropna(subset=[RATE]), on=RUN, how="inner")
    if len(merged) != len(runs):
        raise ValueError(f"{rate_file}: {len(merged)} of {len(runs)} runs have a removal rate")
    return merged


def load_runs(folder):
    """Return the organizers' training, test and validation runs."""
    sources = {"training": "CMP-training-removalrate.csv",
               "test": "orig_CMP-test-removalrate.csv",
               "validation": "orig_CMP-validation-removalrate.csv"}
    return {name: attach_removal_rate(summarize_runs(read_signals(find(folder, name))),
                                      find(folder, rate_file))
            for name, rate_file in sources.items()}


def select_training_runs(training, run_set, limit):
    """Return the training runs of a run set."""
    if run_set == "all_runs":
        return training
    return training[training[RATE] <= limit].reset_index(drop=True)
