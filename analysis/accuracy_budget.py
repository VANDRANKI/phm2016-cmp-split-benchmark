"""Which inputs carry the accuracy, and whether it holds in the later period.

Every input set holds the stage and chamber group. The wear counters enter as recorded, within
the current consumable, or as the increase since the previous run of the group.
"""
from functools import partial

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from benchmark.data import RATE, RUN
from benchmark.features import (USAGE_LAST, group_codes, group_mean, persistence,
                                process_columns)
from benchmark.metrics import mean_squared_error, scores, skill
from benchmark.models import TUNED_MODELS, make_model
from benchmark.splits import later_run_mask, random_folds

INPUTS = ["group", "group+wear", "group+wear_within", "group+wear_difference", "group+process",
          "all"]
DESIGNS = ["random", "chronological", "official_test"]
MODELS = ["linear"] + TUNED_MODELS
DRESSER, DRESSER_TABLE = "USAGE_OF_DRESSER_last", "USAGE_OF_DRESSER_TABLE_last"


def add_wear_forms(tables):
    """Add both derived forms of the wear counters, in time order over all tables.

    The dresser table counter never resets, so its within-consumable form counts from the
    latest change of the dresser. The other counters restart when a consumable is changed.
    """
    joined = pd.concat(tables, keys=range(len(tables)))
    for column in USAGE_LAST:
        joined[f"{column}_within"] = joined[column]
        joined[f"{column}_difference"] = np.nan
    for _, members in joined.groupby("group"):
        members = members.sort_values("start_time")
        dresser = members[DRESSER].to_numpy()
        changed = np.r_[False, dresser[1:] < dresser[:-1] - 1e-6]
        latest_change = np.maximum.accumulate(np.where(changed, np.arange(len(members)), 0))
        counts = members[DRESSER_TABLE].to_numpy()
        joined.loc[members.index, f"{DRESSER_TABLE}_within"] = counts - counts[latest_change]
        for column in USAGE_LAST:
            counts = members[column].to_numpy()
            increase = np.r_[counts[0], np.diff(counts)]
            joined.loc[members.index, f"{column}_difference"] = np.where(
                increase < -1e-6, counts, increase)
    return [joined.loc[number] for number in range(len(tables))]


def model_inputs(runs, inputs):
    columns = [group_codes(runs)]
    if inputs in ("group+wear", "all"):
        columns.append(runs[USAGE_LAST])
    if inputs in ("group+process", "all"):
        columns.append(runs[process_columns(runs)])
    for form in ["within", "difference"]:
        if inputs == f"group+wear_{form}":
            columns.append(runs[[f"{column}_{form}" for column in USAGE_LAST]])
    return pd.concat(columns, axis=1).to_numpy(float)


def predict(train, test, inputs, name, settings):
    model = make_model(name, settings).fit(model_inputs(train, inputs), train[RATE].to_numpy())
    return model.predict(model_inputs(test, inputs))


def out_of_fold(training, folds, predictor):
    """Predict each fold from the other folds."""
    predicted = np.zeros(len(training))
    for fold in np.unique(folds):
        tested = folds == fold
        predicted[tested] = predictor(training[~tested].reset_index(drop=True),
                                      training[tested].reset_index(drop=True))
    return predicted


def predict_design(design, training, test, later, folds, predictor):
    if design == "random":
        return out_of_fold(training, folds, predictor)[later]
    if design == "official_test":
        return predictor(training, test)
    return predictor(training[~later].reset_index(drop=True),
                     training[later].reset_index(drop=True))


def run(runs, settings, jobs):
    """Return the scores and the predictions of every design, input set and model."""
    training, test, _ = add_wear_forms([runs[name] for name in
                                        ["training", "test", "validation"]])
    later = later_run_mask(training, settings["splits"]["test_share"])
    folds = random_folds(len(training), settings["splits"]["fold_seeds"][0],
                         settings["splits"]["folds"])
    tasks = [(design, inputs, name) for design in DESIGNS for inputs in INPUTS
             for name in MODELS]
    predictions = Parallel(n_jobs=jobs)(
        delayed(predict_design)(design, training, test, later, folds,
                                partial(predict, inputs=inputs, name=name, settings=settings))
        for design, inputs, name in tasks)
    rows, tables = [], {}
    for design in DESIGNS:
        tested = test if design == "official_test" else training[later]
        references = {name: predict_design(design, training, test, later, folds, reference)
                      for name, reference in [("persistence", persistence),
                                              ("group_mean", group_mean)]}
        errors = {name: mean_squared_error(tested[RATE], predicted)
                  for name, predicted in references.items()}
        entries = [((name, "none"), predicted) for name, predicted in references.items()]
        entries += [((name, inputs), predicted) for (part, inputs, name), predicted
                    in zip(tasks, predictions) if part == design]
        tables[design] = tested[RUN].copy()
        for (name, inputs), predicted in entries:
            row = scores(tested[RATE], predicted, tested["group"])
            rows.append({"design": design, "inputs": inputs, "model": name, **row,
                         "skill_vs_persistence": skill(row["mse"], errors["persistence"]),
                         "skill_vs_group_mean": skill(row["mse"], errors["group_mean"])})
            if inputs != "none":
                tables[design][f"{inputs}:{name}"] = predicted
    return pd.DataFrame(rows), tables
