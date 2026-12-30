# Analysis plan and its changes

The plan was written before the challenge data were read. This file gives that plan in edited
form, then every later change with its reason. Changes made before any result existed are kept
apart from the decisions and analyses that came after the results were seen. Each table follows
the order in which the changes were made.

The work was done in this order.

1. First version of the plan.
2. Challenge files obtained from the Internet Archive and stored, not opened beyond their structure.
3. Plan amended before any data row was read. This is the version given below.
4. Identifiers and time stamps checked, no removal rate read.
5. Results of the main analysis, all runs.
6. Results of the sensitivity analysis, four extreme runs removed.
7. Added analyses.
8. All analyses run again with fixed package versions to store the run identifiers of the random splits, the tuned parameters and the predictions. The scores of the article came back unchanged, except for the separate implementation (last table of this file) and nearest neighbors on tied inputs (README).

## 1. The plan

### Question

On one public CMP data set, with fixed features and fixed models, how much does the reported
removal-rate error change when only the separation of training and test data changes?

### Conditions for the analysis

- The official files of the PHM Society 2016 Data Challenge must be available, and their terms
  must allow an analysis for publication.
- If no terms are stated, we cite the PHM Society as the source and do not redistribute
  the files.
- The files must hold a wafer identifier, a time stamp or run order, a chamber and stage
  identifier, and the removal rate per wafer. A split that needs a missing item is dropped and
  the drop is reported.
- If the files cannot be obtained or their terms forbid the analysis, only the published numbers
  are compared and this plan is closed with the reason.

### Checks from identifiers and time stamps only

These checks come before any model is run, and no removal rate is read.

- Tabulate chamber against stage. If each chamber occurs in one stage only, training for the
  chamber split uses the other chambers of the same stage.
- Compare the organizers' test and validation sets with the training set. Find the share of runs
  inside the training time range and the share of chambers present in training. Find the overlap
  of wafer identifiers. If both sets lie inside the training time range and chambers, they are treated as samples of
  the same period and not as an independent test. If they lie after the training period, they
  can count as an independent test.

### Data handling

- The unit is one wafer run (wafer identifier and stage). The target is the removal rate as
  provided.
- Main features are the mean, standard deviation, minimum and maximum of each time-series signal
  in the run. They also include the duration of the run, the cumulative usage variables, and
  one-hot codes of the categorical identifiers. No feature uses the target.
- Secondary features add the removal rates of the three nearest earlier runs in the same chamber,
  taken from the training part only. If fewer than three exist, the training mean of the chamber
  fills the gap. A random split should flatter a model most here, because it puts close neighbors
  in time on both sides.
- The main analysis removes no outlier. A sensitivity analysis applies the rule most often stated
  by published studies of these data, fixed before it is run.
- Scaling and any feature selection are fitted on the training part only.

### Splits

| Split | Design | What it represents |
|---|---|---|
| Random | Random 80/20 split of runs, 20 repeats with recorded seeds | The common practice |
| Chronological | Train on the earliest 80% of runs and test on the latest 20% within each chamber | Use on later wafers |
| Chamber | Leave one chamber out, all chambers in turn, training on the same stage if chambers are nested in stages | Transfer to another chamber of the same tool |
| Official test | Organizers' training set, scored on their test set | The competition test set |
| Official validation | Organizers' training set, scored on their validation set | The set of the final competition score |
| Random, matched size | As random, with the training size of the chronological and chamber splits, 20 repeats | Separates the effect of training size from the effect of the split |

### Models

Mean predictor per stage, a Preston-like linear regression on pressure times speed and usage
terms, ridge regression, random forest, gradient boosting and k-nearest neighbors. Settings are
chosen by 5-fold cross-validation inside the training part of each split and never on the test
part.

### Metrics

Mean squared error (MSE) in the removal-rate units of the data set, with mean absolute error and
R² on the test part. Random splits are reported as the mean and the 5th to 95th percentile over
the 20 repeats. Stages are also reported separately.

### Results to report

- Primary result. For each model and feature set, the ratio of the test MSE under the
  chronological and chamber splits to the test MSE under the random split, reported in full
  whatever its size. No claim is made beyond this data set.
- Secondary results. (i) Skill against the mean predictor on the same test part, which is
  1 - MSE(model) / MSE(mean predictor). (ii) Ratios with matched training size. (iii) Uncertainty
  of the chronological split by a moving-block bootstrap over consecutive test runs, with block
  length 20, 1,000 resamples and a fixed seed. (iv) The spread across held-out chambers and across
  the 20 random repeats.
- The official test and validation sets are reported separately. Published numbers are compared
  only with the set they used.

## 2. Changes before any result existed

No error of any model had been seen when these changes were made.

| Change | Reason |
|---|---|
| The chamber split is defined for groups of chambers. A run passes through chambers 1, 2 and 3 or through chambers 4, 5 and 6. With the stage this gives the groups A-123, A-456 and B-456. The split holds out one group of stage A and trains on the other. Stage B has one group and gets no chamber split. | Structure found in the identifier check |
| The official sets are treated as samples of the training period. All 424 test runs and 423 of the 424 validation runs lie inside the training time range of their own stage and chamber group. No run is shared with the training set. | Rule fixed in the plan |
| "The same chamber" in the secondary features means the same stage and chamber group. | Follows from the first change |
| Persistence is added as a reference for every split. It repeats the removal rate of the latest earlier training run of the same chamber group. Skill against persistence is reported next to skill against the mean predictor. | It is the naive reference used in published studies of these data. Without it the analysis cannot say how much of a score comes from nearness in time |
| Details that the plan left open were fixed in code before its first run. (1) The random, chronological and chamber splits use the organizers' training set only (1981 runs). The official splits train on all of it. (2) The one-hot codes are stage and chamber group. MACHINE_ID is constant, and MACHINE_DATA is not used because its meaning is not documented. (3) Usage variables enter as their last value in the run, and the time of a run is its first time stamp. (4) The Preston-like model uses the usage variables, each mean pressure times the mean stage rotation, and the codes. (5) Search grids were ridge penalty 0.1, 1, 10 and 100, random forest with 300 trees, share of features 0.33 or 1.0 and minimum leaf size 1 or 5, gradient boosting with 300 trees of depth 3 and learning rate 0.03 or 0.1, and 5, 10 or 20 neighbors. (6) In the chamber split the held-out group has no training neighbors, so the neighbor rates and persistence take the training mean of the stage. (7) A matched random split draws a random 20% test part and then takes a random training part of the matched size from the other runs, with seeds 100 to 119. | Implementation details |
| Disclosure. While the file format was checked, the first data row of the training rate file and of the test answer file was displayed, one removal rate each. No error was computed. | Record |
| The rule of the sensitivity analysis was fixed. Training runs with a removal rate above 4000 are removed before any split. There are four such runs. | Twelve of the published studies in our review state that they remove these four runs, by a threshold of 4000 or by Grubbs' test. The count was first given as 12 of 35 studies and later corrected to 12 of 34. A trial run to find code errors had started when the rule was fixed, and its numbers were not looked at |
| Random repeats run in parallel. | Run time only |
| Smaller models. The random forest has 200 trees, share of features 0.33 and minimum leaf size 1 or 5. Gradient boosting has 200 trees, depth 3 and learning rate 0.05 or 0.1. The other grids are unchanged. The random split matched to the chronological training size is dropped, because the two training sizes differ by one run (1584 and 1585). | Computing time. Earlier runs were stopped before they wrote any output |
| The chamber split tests stage A only, so its ratio uses the stage A error of the random split with the same training size. | Comparing a stage A error with an error over both stages would mix the split with the stage |

## 3. Decisions after the results were seen

| Decision | Reason |
|---|---|
| The article interprets the planned sensitivity analysis, with the four extreme runs removed. Both analyses are reported in full. | The four runs dominate the main analysis. In the 20 random splits, the MSE of the random forest is 27,000 to 73,000 when one of them falls in the test part and about 500 to 4,000 otherwise. The ratios of the main analysis therefore mostly reflect where four runs fell |
| The fixed persistence value is no longer used to judge the later period. | In the chronological split it repeats a single run per chamber group. The measurement delay analysis replaces it |

## 4. Analyses added after the results were seen

These analyses are not part of the plan. All of them leave out the four extreme runs. Except for
the separate implementation, they use the models and search grids of the plan. The planned splits
and their results did not change.

| Analysis | Reason |
|---|---|
| Separate implementation of the main comparison with other code, fewer signals and fixed model settings. | It tests whether the result depends on the implementation |
| Same runs. The latest 20% of the runs of each chamber group are predicted out of fold under random 5-fold splits (5 seeds) and under the chronological split. The errors are also compared with the variance of these runs within each group. | The later runs might simply be harder to predict |
| Rank correlation between prediction and measurement inside the held-out chamber group. | It separates a shift in level from a trend that carries over |
| Accuracy budget. The inputs are the chamber group alone, the group with the wear counters in three forms, the group with the process signals, and all of them. Least squares is added to the models. | It shows which inputs carry the accuracy and whether it holds in the later period |
| Share of the removal-rate variance that lies between the chamber groups. | It shows how much a model gains from the chamber group alone |
| Clock test. The inputs are the chamber group with the time stamp of the run, with the time stamps shuffled within the group as a negative control, and with the wear counters. Five seeds set the models, the folds and the shuffle. | It tests whether the time of a run, without any process input, already explains the scores |
| Measurement delay. Each later run is predicted from runs measured at least h runs earlier in its group, for h from 0 to 100. Models are fitted again before every block of five runs. Their parameters are tuned once on the earliest 80% of runs and then held. A model does not see the runs of its own block, so its effective delay is h to h + 4 runs. The previous-run reference has a delay of exactly h. | It shows how fast a measurement loses its value |
| Correlation of consecutive runs within each chamber group. | It supports the figure on time dependence in the raw data |

### Differences from exploratory versions

Exploratory versions of three added analyses and a separate implementation of the main comparison
were run before the versions given here. They used other settings. The table gives the test MSE of
both.

| Analysis | Settings of the exploratory or separate version | Quantity | That version | This repository |
|---|---|---|---|---|
| Separate implementation | Fewer signals, fixed model settings, 10 random splits | Gradient boosting, random split | 11.6 | 11.7 |
| | | Gradient boosting, later period | 21.8 | 21.2 |
| | | Gradient boosting, official test | 11.6 | 11.7 |
| | | Random forest, later period | 33.8 | 28.0 |
| Accuracy budget | One gradient boosting model with fixed settings, random design scored on all training runs, persistence from the full training set | Chamber group only, random | 55.2 | 37.1 |
| | | All inputs, later period | 25.8 | 21.4 |
| | | Wear counters, later period | 27.9 | 31.2 |
| Clock test | Random forest with 300 trees, all features and minimum leaf size 2 | Time stamp, official test | 8.18 | 8.52 |
| | | Time stamp, official validation | 8.82 | 9.17 |
| | | Shuffled time stamps, official test | 71.0 | 59.5 |
| | | Shuffled time stamps, official validation | 75.5 | 68.6 |
| Measurement delay | Models fitted again before blocks of 40 runs, other features | Gradient boosting at h = 0 | 19.9 | 14.4 |

The values of the separate implementation are those of `results/separate_implementation.csv`. With
the earlier package versions of its first run, the two later-period values were 21.0 and 34.2.

The accuracy budget here scores the random design on the later runs only, which explains much of
the first difference. The order of the input sets is the same in both versions. In the exploratory
clock test the wear counters added nothing to the time stamp. Here that holds for the later period
(32.3 against 21.5). On the official test the counters score slightly better than the time stamp
(7.99 against 8.52). The values of the previous run in the delay analysis are the same in both
versions.
