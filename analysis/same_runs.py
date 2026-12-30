"""The later runs scored under a random and under a chronological split.

Both designs predict the latest 20% of the runs of each chamber group, so the difference does
not come from testing different wafers.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis.split_comparison import fit_and_predict, prediction_table
from benchmark.data import RATE
from benchmark.metrics import mean_squared_error
from benchmark.splits import later_run_mask, random_folds


def predict_part(training, tested, settings):
    test = training[tested].reset_index(drop=True)
    predictions, _ = fit_and_predict(training[~tested].reset_index(drop=True), test, settings)
    return test, predictions


def fold_errors(training, later, settings, seed, fold):
    """Predictions of the later runs that fall in one random fold."""
    tested = random_folds(len(training), seed, settings["splits"]["folds"]) == fold
    test, predictions = predict_part(training, tested, settings)
    kept = later[tested]
    return (test[kept].assign(seed=seed),
            {key: predicted[kept] for key, predicted in predictions.items()})


def run(training, settings, jobs):
    """Return the pooled scores, the scores by chamber group and the random fold predictions."""
    later = later_run_mask(training, settings["splits"]["test_share"])
    seeds, folds = settings["splits"]["fold_seeds"], range(settings["splits"]["folds"])
    parts = Parallel(n_jobs=jobs)(delayed(fold_errors)(training, later, settings, seed, fold)
                                  for seed in seeds for fold in folds)
    out_of_fold = pd.concat([test for test, _ in parts], ignore_index=True)
    test, chronological = predict_part(training, later, settings)
    measured, group = test[RATE].to_numpy(), test["group"].to_numpy()
    pooled, by_group, random = [], [], {}
    for key, predicted in chronological.items():
        random[key] = np.concatenate([predictions[key] for _, predictions in parts])
        errors = (out_of_fold[["seed", "group"]]
                  .assign(error=(out_of_fold[RATE] - random[key]) ** 2))
        by_seed = errors.groupby("seed")["error"].mean()
        later_mse = mean_squared_error(measured, predicted)
        label = {"model": key[0], "features": key[1]}
        pooled.append({**label, "n_test": len(test), "random_mse": by_seed.mean(),
                       "random_min": by_seed.min(), "random_max": by_seed.max(),
                       "later_mse": later_mse, "later_to_random": later_mse / by_seed.mean()})
        for name in np.unique(group):
            member = group == name
            group_errors = errors[errors["group"] == name].groupby("seed")["error"].mean()
            by_group.append({**label, "group": name, "n_test": int(member.sum()),
                             "random_mse": group_errors.mean(),
                             "later_mse": mean_squared_error(measured[member],
                                                             predicted[member]),
                             "variance_of_runs": float(np.var(measured[member])),
                             "mean_of_runs": float(np.mean(measured[member]))})
    predictions = prediction_table(out_of_fold, random)
    predictions.insert(2, "seed", out_of_fold["seed"])
    return pd.DataFrame(pooled), pd.DataFrame(by_group), predictions
