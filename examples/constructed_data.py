"""Write small constructed files in the format of the challenge data.

The removal rate depends on the pressure, the rotation, the wear of the dresser and a slow
drift. One training run has a rate far above the limit.
"""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.data import RATE, SIGNALS, USAGE

GROUP_LEVEL = {"A-123": 150.0, "A-456": 70.0, "B-456": 85.0}
ROWS_PER_RUN = 6


def constructed_runs(count, seed):
    """Return the time series and removal rates of count runs per chamber group."""
    rng = np.random.default_rng(seed)
    series, rates = [], []
    for number, (group, level) in enumerate(GROUP_LEVEL.items()):
        chambers = [int(digit) for digit in group[2:]]
        for index in range(count):
            wafer = 1000 * (number + 1) + index
            start = 1000.0 * index + 10.0 * number
            pressure, speed = rng.normal(100, 5), rng.normal(50, 2)
            table = pd.DataFrame({
                "MACHINE_ID": 2, "MACHINE_DATA": 1,
                "TIMESTAMP": start + np.arange(ROWS_PER_RUN), "WAFER_ID": wafer,
                "STAGE": group[0], "CHAMBER": np.repeat(chambers, ROWS_PER_RUN // 3)})
            for column in SIGNALS:
                table[column] = rng.normal(10, 1, ROWS_PER_RUN)
            table["MAIN_OUTER_AIR_BAG_PRESSURE"] += pressure
            table["STAGE_ROTATION"] += speed
            for position, column in enumerate(USAGE):
                table[column] = float(index % (25 + 5 * position))
            table["USAGE_OF_DRESSER_TABLE"] = float(index)
            series.append(table)
            rates.append({"WAFER_ID": wafer, "STAGE": group[0],
                          RATE: level + 0.01 * (pressure * speed - 5000)
                          - 0.2 * (index % 30) + 5 * np.sin(index / 15) + rng.normal(0, 1)})
    return pd.concat(series, ignore_index=True), pd.DataFrame(rates)


def write_zip(path, files):
    with zipfile.ZipFile(path, "w") as archive:
        for name, table in files.items():
            archive.writestr(name, table.to_csv(index=False))
    with zipfile.ZipFile(path) as archive:
        archive.extractall(path.with_suffix(""))


def write_files(folder, count=60, seed=0):
    """Write and unpack three zip files with the layout of the challenge files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    series, rates = constructed_runs(count, seed)
    wafers = rates["WAFER_ID"].to_numpy()
    part = np.where(wafers % 6 == 4, "test", np.where(wafers % 6 == 5, "validation", "training"))
    rates.loc[np.flatnonzero(part == "training")[0], RATE] = 4200.0
    split = {name: (series[series["WAFER_ID"].isin(wafers[part == name])], rates[part == name])
             for name in ["training", "test", "validation"]}
    write_zip(folder / "challenge.zip", {
        "CMP-data/training/CMP-training-000.csv": split["training"][0],
        "CMP-data/test/CMP-test-000.csv": split["test"][0],
        "CMP-training-removalrate.csv": split["training"][1]})
    write_zip(folder / "challenge_validation.zip", {
        "validation/CMP-validation-000.csv": split["validation"][0]})
    write_zip(folder / "challenge_answers.zip", {
        "orig_CMP-test-removalrate.csv": split["test"][1],
        "orig_CMP-validation-removalrate.csv": split["validation"][1]})
