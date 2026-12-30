"""What the time stamp of a run predicts without any process input.

Every model receives the stage and chamber group. The inputs then add the start time of the
run, the start times shuffled within each chamber group, the wear counters, or the wear
counters with the start time.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from benchmark.data import RATE, RUN
from benchmark.features import USAGE_LAST, group_codes, group_mean, persistence
from benchmark.metrics import mean_squared_error, scores, skill
from benchmark.models import TUNED_MODELS, make_model
from benchmark.splits import later_run_mask, random_folds

INPUTS = ["group", "group+time", "group+time_shuffled", "group+wear", "group+wear+time"]
DESIGNS = ["random", "chronological", "official_test", "official_validation"]
MODELS = ["linear"] + TUNED_MODELS


def shuffle_times(tables, seed):
    """Permute the start times within each chamber group over all tables together."""
    times = np.concatenate([table["start_time"] for table in tables])
    groups = np.concatenate([table["group"] for table in tables])
    rng = np.random.RandomState(seed)
    for group in pd.unique(groups):
        rows = np.flatnonzero(groups == group)
        times[rows] = times[rng.permutation(rows)]
    ends = np.cumsum([len(table) for table in tables])
    return [table.assign(shuffled_time=part)
            for table, part in zip(tables, np.split(times, ends[:-1]))]


def model_inputs(runs, inputs):
    columns = [group_codes(runs)]
    if "wear" in inputs:
        columns.append(runs[USAGE_LAST])
    if inputs.endswith("time"):
        columns.append(runs["start_time"])
    if inputs.endswith("time_shuffled"):
        columns.append(runs["shuffled_time"])
    return pd.concat(columns, axis=1).to_numpy(float)


def predict(train, test, inputs, name, seed, settings):
    model = make_model(name, settings, random_state=seed)
    model.fit(model_inputs(train, inputs), train[RATE].to_numpy())
    return model.predict(model_inputs(test, inputs))


def random_design(training, later, inputs, name, seed, fold_seed, settings):
    """Out-of-fold predictions of the later runs."""
    folds = random_folds(len(training), fold_seed, settings["splits"]["folds"])
    predicted = np.zeros(len(training))
    for fold in np.unique(folds):
        tested = folds == fold
        predicted[tested] = predict(training[~tested], training[tested], inputs, name, seed,
                                    settings)
    return predicted[later]


def design_parts(design, training, test, validation, later):
    if design == "official_test":
        return training, test
    if design == "official_validation":
        return training, validation
    return training[~later], training[later]


def run(runs, settings, jobs):
    """Return the scores and the predictions of every design, input set, model and seed."""
    names = ["training", "test", "validation"]
    later = later_run_mask(runs["training"], settings["splits"]["test_share"])
    tasks, calls = [], []
    for seed, fold_seed in zip(settings["clock_test"]["seeds"], settings["splits"]["fold_seeds"],
                               strict=True):
        tables = shuffle_times([runs[name] for name in names], seed)
        for inputs in INPUTS:
            for name in MODELS:
                for design in DESIGNS:
                    train, test = design_parts(design, *tables, later)
                    tasks.append((seed, design, inputs, name))
                    if design == "random":
                        calls.append(delayed(random_design)(tables[0], later, inputs, name, seed,
                                                            fold_seed, settings))
                    else:
                        calls.append(delayed(predict)(train, test, inputs, name, seed, settings))
    predictions = Parallel(n_jobs=jobs)(calls)
    rows, tables = [], {}
    for (seed, design, inputs, name), predicted in zip(tasks, predictions):
        train, test = design_parts(design, *(runs[key] for key in names), later)
        row = scores(test[RATE], predicted, test["group"])
        for label, reference in [("persistence", persistence), ("group_mean", group_mean)]:
            reference_mse = mean_squared_error(test[RATE], reference(train, test))
            row[f"skill_vs_{label}"] = skill(row["mse"], reference_mse)
        rows.append({"seed": seed, "design": design, "inputs": inputs, "model": name, **row})
        table = tables.setdefault((design, seed), test[RUN].assign(seed=seed))
        table[f"{inputs}:{name}"] = predicted
    by_design = {design: pd.concat([tables[key] for key in tables if key[0] == design])
                 for design in DESIGNS}
    return pd.DataFrame(rows), by_design
