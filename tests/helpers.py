"""Small run tables and the constructed data set for the tests."""
import tempfile
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

from benchmark.data import RATE, load_runs, select_training_runs
from examples.constructed_data import write_files

ROOT = Path(__file__).resolve().parents[1]


def settings():
    return yaml.safe_load((ROOT / "examples" / "settings.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def constructed_folder():
    folder = tempfile.TemporaryDirectory()
    write_files(folder.name)
    return folder


@lru_cache(maxsize=1)
def constructed_runs():
    runs = load_runs(constructed_folder().name)
    runs["training"] = select_training_runs(runs["training"], "extreme_runs_removed", 4000)
    return runs


def run_table(times, rates, group="A-123", first_wafer=1):
    return pd.DataFrame({"WAFER_ID": range(first_wafer, first_wafer + len(times)),
                         "STAGE": group[0], "group": group, "start_time": times, RATE: rates})
