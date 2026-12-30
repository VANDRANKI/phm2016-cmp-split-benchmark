# Test-set design on the PHM 2016 CMP data

This repository holds our code for the PHM 2016 analysis in the article "A critical review of
validation practices for machine learning in chemical mechanical planarization". The analysis
fits one fixed set of models to the removal-rate data of the PHM Society 2016 Data Challenge and
changes only how training and test runs are separated. The repository gives the run identifiers
of every split, the predictions of the baseline models, a scorer for new predictions, and the
analysis plan with its later changes. It does not contain the challenge data.

## Contents

| Item | Where |
|---|---|
| Analysis scripts | `run_analysis.py`, `benchmark/`, `analysis/` |
| Model parameters and seeds | `config/settings.yaml` |
| Parameters chosen by tuning in every split | `results/<run set>/tuned_parameters.csv` |
| Run identifiers of every split | `splits/` |
| Baseline predictions | `predictions/` |
| Scoring script | `score.py` |
| Scores of every split, model and input set | `results/` |
| Archived data addresses and SHA-256 checksums | `config/data_files.csv` |
| Analysis plan and its changes | `ANALYSIS_PLAN.md` |

## Repository structure

```
download_data.py   downloads the challenge files, checks them and unpacks them
run_analysis.py    runs the analyses, or a small constructed example
score.py           scores a file of predictions on any split
config/            settings of the analyses, data addresses and checksums
benchmark/         run table, model inputs, splits, models and scores
analysis/          one module per analysis
splits/            WAFER_ID and STAGE of the runs in every split
predictions/       predictions of the baseline models for every test run
results/           scores behind the figures and tables of the article
examples/          constructed data that run without the challenge files
tests/             unit tests
```

## Requirements

Python 3.11 to 3.13.

```
pip install -r requirements.txt
```

The scores of the random forest, and slightly those of `preston_linear`, depend on the package
versions, so `requirements.txt` fixes them. The random forest also depends on the order of the
rows and columns, because the order changes the drawn samples and the tuning folds. Its error on
the later period is therefore 28.0 in `split_scores.csv`, 28.4 in `same_runs.csv` and 32.1 in
`accuracy_budget.csv` for the same runs and inputs.

Nearest neighbors on inputs with repeated values meets ties, and the choice among tied runs
differs between computers. This affects `nearest_neighbors` on the chamber group alone, where all
runs of a group are tied, and less strongly on the group with the wear counters.

## Data

The data were published by the PHM Society on its
[2016 data challenge page](https://www.phmsociety.org/events/conference/phm/16/data-challenge).
The links to the data files on that page no longer work. We used the Internet Archive captures
of the same links.

| File | Bytes | SHA-256 |
|---|---|---|
| [2016 PHM DATA CHALLENGE CMP DATA SET.zip](https://web.archive.org/web/20180413091420id_/https://www.phmsociety.org/sites/phmsociety.org/files/2016%20PHM%20DATA%20CHALLENGE%20CMP%20DATA%20SET.zip) | 9438089 | `3d504c5051c9d84a17b4f1e84c740b8261d4e2820048533547afa7809cd85922` |
| [2016 PHM DATA CHALLENGE CMP VALIDATION DATA SET.zip](https://web.archive.org/web/20180413091303id_/https://www.phmsociety.org/sites/phmsociety.org/files/2016%20PHM%20DATA%20CHALLENGE%20CMP%20VALIDATION%20DATA%20SET.zip) | 1776897 | `60847f7a2022500302200cf9e1de8e046d5644d842799db3a956e1059645fe86` |
| [PHM16TestValidationAnswers.zip](https://web.archive.org/web/20180413091339id_/https://www.phmsociety.org/sites/phmsociety.org/files/PHM16TestValidationAnswers.zip) | 9025 | `38375303c98d6b8a01516719abbef7d51903f64986c930b521cb91c8755352ee` |

```
python download_data.py --data data
```

The command downloads the three files, compares their checksums and unpacks them. If the archive
refuses the request, save the files in `data/` with a browser and run the command again.

We found no license or terms of use for these files, so we do not redistribute them. No file in
this repository holds a measured removal rate of a run. The predictions of the persistence
reference repeat measured rates, so they are left out. `score.py` computes them from the
downloaded data.

## Runs and splits

A run is one wafer in one polishing stage, identified by `WAFER_ID` and `STAGE`. Each run passes
through chambers 1 to 3 or 4 to 6, which gives the chamber groups A-123, A-456 and B-456.

Two run sets are used. `extreme_runs_removed` leaves out the four training runs with a removal
rate above 4000, listed in `splits/removed_extreme_runs.csv`, and is the one interpreted in the
article. `all_runs` keeps them. The table gives the sizes for `extreme_runs_removed`.

| Split | Training runs | Test runs | Test |
|---|---|---|---|
| `random` | 1582 | 395 | random 20% of the training set, seeds 0 to 19 |
| `chronological` | 1581 | 396 | latest 20% of each chamber group |
| `chamber_group_A-123` | 798 | 364 | stage A runs of group A-123 |
| `chamber_group_A-456` | 364 | 798 | stage A runs of group A-456 |
| `random_matched_A-123` | 798 | 395 | as `random` with fewer training runs, seeds 100 to 119 |
| `random_matched_A-456` | 364 | 395 | as `random` with fewer training runs, seeds 100 to 119 |
| `official_test` | 1977 | 424 | organizers' test set |
| `official_validation` | 1977 | 424 | organizers' validation set |

Files of the random splits have one column per seed with the role of each run. In the other files
the column `role` gives the role. The column `order` gives the position in time among the runs
with the same role and chamber group. The matched splits mark runs in neither part as `unused`.

`random_five_fold.csv` holds the fold of each run in the random 5-fold splits, and
`measurement_delay.csv` gives the position of each run in its chamber group and marks the later
runs that are scored in the delay analysis.

## Models

| Model | Fixed parameters | Tuned parameter |
|---|---|---|
| `preston_linear` | least squares on usage counters, each mean pressure times stage rotation, and group codes | none |
| `ridge` | standardized inputs | `alpha` 0.1, 1, 10, 100 |
| `random_forest` | 200 trees, `max_features` 0.33 | `min_samples_leaf` 1, 5 |
| `gradient_boosting` | 200 trees, `max_depth` 3 | `learning_rate` 0.05, 0.1 |
| `nearest_neighbors` | standardized inputs | `n_neighbors` 5, 10, 20 |

Tuning uses 5-fold cross-validation inside the training part. All other parameters keep the
scikit-learn defaults.

The inputs `main` hold the mean, standard deviation, minimum and maximum of each signal in the
run. They also hold the duration of the run, the last value of each usage counter, and codes for
stage and chamber group. `main+neighbors` adds the removal rates of the three nearest earlier training
runs of the same chamber group. In the prediction files `+neighbors` marks these models.

The references are the training mean of the stage, the training mean of the chamber group, and
persistence, which repeats the latest earlier training run of the chamber group.

## How to run

```
python run_analysis.py --data data --out outputs
```

This writes new `splits`, `predictions` and `results` folders to `outputs/`. It takes about
40 minutes with `--jobs 5` on a desktop computer. Each job is a separate process, so the number of
jobs should stay small on a computer with little memory. A single part can be run with
`--stages`.

| Stage | Module | Writes to `results/` |
|---|---|---|
| `splits` | `benchmark/splits.py`, `analysis/data_checks.py` | `chamber_groups_of_sets.csv`, `removal_rate_structure.csv` |
| `comparison` | `analysis/split_comparison.py` | `<run set>/split_scores.csv`, `split_summary.csv`, `tuned_parameters.csv` |
| `same_runs` | `analysis/same_runs.py` | `same_runs.csv`, `same_runs_by_group.csv` |
| `chamber_groups` | `analysis/chamber_group_ranks.py` | `chamber_group_ranks.csv` |
| `clock` | `analysis/clock_test.py` | `clock_test.csv` |
| `budget` | `analysis/accuracy_budget.py` | `accuracy_budget.csv` |
| `delay` | `analysis/measurement_delay.py` | `measurement_delay.csv` |
| `separate` | `analysis/separate_implementation.py` | `separate_implementation.csv` |

The splits and the `comparison` stage follow the analysis plan. The other analyses and
`removal_rate_structure.csv` were added after the first results were seen, as `ANALYSIS_PLAN.md`
records.

## Scoring predictions

```
python score.py --data data --split chronological --predictions predictions/extreme_runs_removed/chronological.csv
```

A file of predictions holds `WAFER_ID`, `STAGE` and one column per model, with one row for every
test run. Files for a random split also hold `seed`, and files for `measurement_delay` hold
`delay`. On the other splits a `seed` column may number repeated fits. Add `--run-set all_runs` for the run set with all training runs. The scorer prints the
mean squared error, the mean absolute error, the pooled R², the R² within the chamber groups, and
the skill against the chamber group mean and persistence. On the chronological split, persistence
is one fixed run per chamber group and a weak reference. The delay analysis replaces it.

The stored predictions can be scored with these splits.

| File in `predictions/` | `--split` |
|---|---|
| `<run set>/<split>.csv` | the split in the file name |
| `clock_test/<design>.csv`, `accuracy_budget/<design>.csv` | the design in the file name |
| `clock_test/random.csv`, `accuracy_budget/random.csv`, `same_runs_random.csv` | `chronological`, because they hold random 5-fold predictions of the same later runs |
| `measurement_delay.csv` | `measurement_delay` |

A model should be fitted, tuned and selected on the training runs of the split only. The removal
rates of earlier training runs may be used as inputs.

## Main results

Mean squared error in the removal-rate units of the data set, `extreme_runs_removed`, inputs
`main`.

| Model | Random | Later period | Later / random | Official test | Official validation | A-123 held out | A-456 held out |
|---|---|---|---|---|---|---|---|
| `stage_mean` | 822.5 | 797.7 | 0.97 | 815.3 | 788.8 | 6124 | 6153 |
| `group_mean` | 56.0 | 46.0 | 0.82 | 51.6 | 59.6 | 6124 | 6153 |
| `persistence` | 15.0 | 24.3 | 1.62 | 13.0 | 14.1 | 6124 | 6153 |
| `preston_linear` | 30.4 | 47.7 | 1.57 | 31.2 | 31.0 | 6330 | 6212 |
| `ridge` | 28.9 | 44.8 | 1.55 | 32.4 | 29.1 | 364042 | 6136 |
| `random_forest` | 13.4 | 28.0 | 2.09 | 15.6 | 17.2 | 6518 | 6171 |
| `gradient_boosting` | 11.7 | 21.2 | 1.81 | 11.7 | 12.0 | 6421 | 6173 |
| `nearest_neighbors` | 65.4 | 52.5 | 0.80 | 45.8 | 37.5 | 6559 | 6163 |

The random column is the mean over 20 seeds. The other splits are single splits.

## Example and tests

```
python run_analysis.py --example
python -m unittest discover -s tests -t .
```

The example runs every stage on small constructed data in about one minute and needs no
download.

## License

The code is under the MIT license, see `LICENSE`. The license does not cover the challenge data.
