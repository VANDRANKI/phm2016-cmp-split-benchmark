"""How fast a removal-rate measurement loses its value for the runs that follow.

Each later run is predicted from runs measured at least h runs earlier in its chamber group.
The models are fitted again before every block of later runs on the runs that started before
the block, without the last h of each group. Their settings are tuned once on the earlier runs.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

from benchmark.data import RATE, RUN
from benchmark.features import group_codes, group_mean, main_features
from benchmark.metrics import mean_squared_error, scores, skill
from benchmark.models import linear_model, tuned_model
from benchmark.splits import later_run_mask

MODELS = [("main", "gradient_boosting"), ("main", "random_forest"), ("main", "linear"),
          ("group+time", "gradient_boosting"), ("group+time", "random_forest")]


def model_inputs(runs, inputs):
    if inputs == "main":
        return main_features(runs).to_numpy(float)
    return pd.concat([group_codes(runs), runs["start_time"]], axis=1).to_numpy(float)


def tune(training, later, inputs, name, settings):
    """Unfitted model with the settings chosen on the earlier runs."""
    if name == "linear":
        return linear_model()
    earlier = training[~later].reset_index(drop=True)
    search = tuned_model(name, settings).fit(model_inputs(earlier, inputs),
                                             earlier[RATE].to_numpy())
    return clone(search.best_estimator_)


def runs_by_group(training):
    """Row numbers of each chamber group in time order. training is sorted by start time."""
    return {name: np.flatnonzero(training["group"].to_numpy() == name)
            for name in np.unique(training["group"])}


def available_runs(training, start, delay):
    """True for the runs of each group that started before start, less the last delay runs."""
    times = training["start_time"].to_numpy()
    available = np.zeros(len(training), bool)
    for rows in runs_by_group(training).values():
        seen = rows[times[rows] < start]
        available[seen[:max(len(seen) - delay, 0)]] = True
    return available


def refit_predictions(training, later, inputs, model, delay, block_length):
    values, rate = model_inputs(training, inputs), training[RATE].to_numpy()
    rows = np.flatnonzero(later)
    predicted = np.zeros(len(training))
    for first in range(0, len(rows), block_length):
        block = rows[first:first + block_length]
        start = training["start_time"].to_numpy()[block].min()
        available = available_runs(training, start, delay)
        predicted[block] = clone(model).fit(values[available], rate[available]).predict(
            values[block])
    return predicted[rows]


def latest_measured(training, later, delay, count):
    """Mean of the latest count runs measured at least delay runs earlier in the group."""
    rate = training[RATE].to_numpy()
    predicted = np.zeros(len(training))
    for rows in runs_by_group(training).values():
        for position in np.flatnonzero(later[rows]):
            last = max(position - 1 - delay, 0)
            predicted[rows[position]] = rate[rows[max(last - count + 1, 0):last + 1]].mean()
    return predicted[later]


def run(training, settings, jobs):
    """Return the scores for every delay and the predictions of the refitted models."""
    training = training.sort_values("start_time").reset_index(drop=True)
    later = later_run_mask(training, settings["splits"]["test_share"])
    delays = settings["measurement_delay"]["delays"]
    block_length = settings["measurement_delay"]["block_length"]
    tested, earlier = training[later], training[~later]
    trained_mean = group_mean(earlier, tested)
    reference_mse = mean_squared_error(tested[RATE], trained_mean)
    last_rate = earlier.groupby("group")[RATE].last()
    entries = [("none", "last_training_run", "", tested["group"].map(last_rate).to_numpy()),
               ("none", "group_mean", "", trained_mean)]
    for delay in delays:
        entries.append(("none", "previous_run", delay, latest_measured(training, later, delay, 1)))
        entries.append(("none", "mean_of_5_runs", delay,
                        latest_measured(training, later, delay, 5)))
    models = Parallel(n_jobs=jobs)(delayed(tune)(training, later, inputs, name, settings)
                                   for inputs, name in MODELS)
    tasks = [(inputs, name, model, delay) for (inputs, name), model in zip(MODELS, models)
             for delay in delays]
    refitted = Parallel(n_jobs=jobs)(
        delayed(refit_predictions)(training, later, inputs, model, delay, block_length)
        for inputs, name, model, delay in tasks)
    tables = {delay: tested[RUN].assign(delay=delay) for delay in delays}
    for (inputs, name, _, delay), predicted in zip(tasks, refitted):
        entries.append((inputs, name, delay, predicted))
        tables[delay][f"{inputs}:{name}"] = predicted
    rows = []
    for inputs, name, delay, predicted in entries:
        row = scores(tested[RATE], predicted, tested["group"])
        rows.append({"inputs": inputs, "model": name, "delay": delay, **row,
                     "skill_vs_group_mean": skill(row["mse"], reference_mse)})
    return pd.DataFrame(rows), pd.concat(tables.values())
