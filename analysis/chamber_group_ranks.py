"""Rank correlation inside a chamber group that was held out of training.

It separates a shift in the removal-rate level from a trend that carries over to the group.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from analysis.split_comparison import fit_and_predict
from benchmark.data import RATE
from benchmark.metrics import mean_squared_error
from benchmark.splits import HELD_OUT, make_split


def rank_table(group, runs, settings):
    train, test = make_split(f"chamber_group_{group}", runs, settings)
    measured = test[RATE].to_numpy()
    predictions, _ = fit_and_predict(train, test, settings)
    rows = []
    for (model, features), predicted in predictions.items():
        varies = np.std(predicted) > 1e-9
        rows.append({"held_out": group, "model": model, "features": features,
                     "n_test": len(test),
                     "spearman": spearmanr(predicted, measured).statistic if varies else np.nan,
                     "mse": mean_squared_error(measured, predicted),
                     "mean_predicted": float(np.mean(predicted)),
                     "mean_measured": float(np.mean(measured)),
                     "median_measured": float(np.median(measured)),
                     "median_of_training_group": float(train[RATE].median())})
    return pd.DataFrame(rows)


def run(runs, settings, jobs):
    return pd.concat(Parallel(n_jobs=jobs)(delayed(rank_table)(group, runs, settings)
                                           for group in HELD_OUT), ignore_index=True)
