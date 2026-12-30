"""The same models scored under every split.

Two sets of inputs are used. "main" holds the run statistics, the last usage counters and the
group codes. "main+neighbors" adds the removal rates of the nearest earlier training runs of
the same chamber group.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression

from benchmark.data import RATE, RUN
from benchmark.features import (earlier_rates, group_mean, main_features, persistence,
                                preston_features, stage_mean)
from benchmark.metrics import block_bootstrap, scores, skill
from benchmark.models import TUNED_MODELS, chosen_parameter, tuned_model
from benchmark.splits import FIXED_SPLITS, RANDOM_SPLITS, make_split, split_seeds

REFERENCES = {"stage_mean": stage_mean, "group_mean": group_mean, "persistence": persistence}


def fit_and_predict(train, test, settings):
    """Fit every model on the training runs and predict the test runs.

    Returns the predictions by (model, features) and the settings chosen by tuning.
    """
    predictions = {(name, "none"): reference(train, test)
                   for name, reference in REFERENCES.items()}
    chosen = []
    count = settings["features"]["neighbors"]
    neighbors = [earlier_rates(train, part, count) for part in (train, test)]
    preston = [preston_features(part).to_numpy() for part in (train, test)]
    main = [main_features(part).to_numpy() for part in (train, test)]
    rate = train[RATE].to_numpy()
    for features in ["main", "main+neighbors"]:
        if features == "main+neighbors":
            preston = [np.hstack(parts) for parts in zip(preston, neighbors)]
            main = [np.hstack(parts) for parts in zip(main, neighbors)]
        model = LinearRegression().fit(preston[0], rate)
        predictions["preston_linear", features] = model.predict(preston[1])
        for name in TUNED_MODELS:
            model = tuned_model(name, settings).fit(main[0], rate)
            predictions[name, features] = model.predict(main[1])
            parameter, value = chosen_parameter(model)
            chosen.append({"model": name, "features": features, "parameter": parameter,
                           "value": value})
    return predictions, chosen


def score_table(test, predictions):
    """One row of scores per model with the skill against the stage mean and persistence."""
    rows = [{"model": model, "features": features,
             **scores(test[RATE], predicted, test["group"])}
            for (model, features), predicted in predictions.items()]
    table = pd.DataFrame(rows)
    for reference in ["stage_mean", "persistence"]:
        reference_mse = table.loc[table["model"] == reference, "mse"].iloc[0]
        table[f"skill_vs_{reference}"] = skill(table["mse"], reference_mse)
    return table


def prediction_table(test, predictions):
    """Predictions with one column per model.

    Persistence is left out because it repeats measured removal rates of the challenge data.
    """
    table = test[RUN].copy()
    for (model, features), predicted in predictions.items():
        if model != "persistence":
            table[model + ("+neighbors" if features == "main+neighbors" else "")] = predicted
    return table


def evaluate_split(name, seed, runs, settings):
    train, test = make_split(name, runs, settings, seed)
    predictions, chosen = fit_and_predict(train, test, settings)
    table = score_table(test, predictions)
    if name == "chronological":
        bounds = [block_bootstrap((test[RATE].to_numpy() - predicted) ** 2,
                                  settings["bootstrap"]["block_length"],
                                  settings["bootstrap"]["resamples"],
                                  settings["bootstrap"]["seed"])
                  for predicted in predictions.values()]
        table["mse_p05"], table["mse_p95"] = np.transpose(bounds)
    label = {"split": name, "seed": "" if seed is None else seed}
    predicted = prediction_table(test, predictions)
    if seed is not None:
        predicted.insert(2, "seed", seed)
    table.insert(0, "n_train", len(train))
    return (table.assign(**label), pd.DataFrame(chosen).assign(**label), predicted)


def run(runs, settings, jobs):
    """Evaluate every split and return the scores, chosen settings and predictions."""
    tasks = [(name, seed) for name in FIXED_SPLITS + RANDOM_SPLITS
             for seed in split_seeds(name, settings)]
    results = Parallel(n_jobs=jobs)(delayed(evaluate_split)(name, seed, runs, settings)
                                    for name, seed in tasks)
    table = pd.concat([result[0] for result in results], ignore_index=True)
    chosen = pd.concat([result[1] for result in results], ignore_index=True)
    leading = ["split", "seed", "n_train", "model", "features"]
    table = table[leading + [c for c in table.columns if c not in leading]]
    chosen = chosen[["split", "seed", "model", "features", "parameter", "value"]]
    predictions = {}
    for (name, _), result in zip(tasks, results):
        predictions.setdefault(name, []).append(result[2])
    return table, chosen, {name: pd.concat(parts) for name, parts in predictions.items()}


def summarize(table):
    """One row per model and inputs with the errors under every split side by side.

    The chamber group splits test stage A only, so their ratio uses the stage A error of the
    random split with the same training size.
    """
    rows = []
    for (model, features), part in table.groupby(["model", "features"], sort=False):
        by_split = {name: rows_ for name, rows_ in part.groupby("split")}
        random, later = by_split["random"], by_split["chronological"].iloc[0]
        row = {"model": model, "features": features, "random_mse": random["mse"].mean(),
               "random_p05": np.percentile(random["mse"], 5),
               "random_p95": np.percentile(random["mse"], 95),
               "later_mse": later["mse"], "later_p05": later["mse_p05"],
               "later_p95": later["mse_p95"],
               "later_to_random": later["mse"] / random["mse"].mean()}
        for group in ["A-123", "A-456"]:
            held_out = by_split[f"chamber_group_{group}"].iloc[0]["mse"]
            matched = by_split[f"random_matched_{group}"]["mse_stage_A"].mean()
            row.update({f"chamber_{group}_mse": held_out, f"matched_{group}_mse": matched,
                        f"chamber_{group}_to_matched": held_out / matched})
        for name in ["official_test", "official_validation"]:
            row[f"{name}_mse"] = by_split[name].iloc[0]["mse"]
        for reference in ["stage_mean", "persistence"]:
            column = f"skill_vs_{reference}"
            row[f"random_{column}"] = random[column].mean()
            row[f"later_{column}"] = later[column]
            row[f"official_test_{column}"] = by_split["official_test"].iloc[0][column]
        rows.append(row)
    return pd.DataFrame(rows)
