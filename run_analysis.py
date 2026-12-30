"""Run the analyses and write the run lists, predictions and scores.

    python run_analysis.py --data data --out outputs
    python run_analysis.py --data data --out outputs --stages splits clock
    python run_analysis.py --example
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from analysis import (accuracy_budget, chamber_group_ranks, clock_test, data_checks,
                      measurement_delay, same_runs, separate_implementation, split_comparison)
from benchmark.data import RUN, RUN_SETS, load_runs, select_training_runs
from benchmark.splits import write_splits

ROOT = Path(__file__).resolve().parent
STAGES = ["splits", "comparison", "same_runs", "chamber_groups", "clock", "budget", "delay",
          "separate"]


def write(table, path, digits=4):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format=f"%.{digits}f", lineterminator="\n")


def write_predictions(tables, folder):
    for name, table in tables.items():
        repeat = [column for column in ["seed", "delay"] if column in table]
        write(table.sort_values(repeat + RUN), folder / f"{name}.csv")


def run_stages(data, out, settings, stages, jobs):
    out = Path(out)
    results, predictions = out / "results", out / "predictions"
    loaded = load_runs(data)
    limit = settings["removal_rate_limit"]
    run_sets = {name: dict(loaded, training=select_training_runs(loaded["training"], name, limit))
                for name in RUN_SETS}
    runs = run_sets["extreme_runs_removed"]
    training = runs["training"]
    if "splits" in stages:
        write_splits(loaded, settings, out / "splits")
        write(data_checks.set_table(loaded), results / "chamber_groups_of_sets.csv")
        write(data_checks.rate_table(training), results / "removal_rate_structure.csv")
        print("splits written", flush=True)
    if "comparison" in stages:
        for name, tables in run_sets.items():
            scores, chosen, predicted = split_comparison.run(tables, settings, jobs)
            write(scores, results / name / "split_scores.csv")
            write(split_comparison.summarize(scores), results / name / "split_summary.csv")
            chosen.to_csv(results / name / "tuned_parameters.csv", index=False,
                          lineterminator="\n")
            write_predictions(predicted, predictions / name)
            print(f"split comparison, {name}: done", flush=True)
    if "same_runs" in stages:
        pooled, by_group, predicted = same_runs.run(training, settings, jobs)
        write(pooled, results / "same_runs.csv")
        write(by_group, results / "same_runs_by_group.csv")
        write_predictions({"same_runs_random": predicted}, predictions)
        print("same runs: done", flush=True)
    if "chamber_groups" in stages:
        write(chamber_group_ranks.run(runs, settings, jobs), results / "chamber_group_ranks.csv")
        print("chamber group ranks: done", flush=True)
    if "clock" in stages:
        scores, predicted = clock_test.run(runs, settings, jobs)
        write(scores, results / "clock_test.csv")
        write_predictions(predicted, predictions / "clock_test")
        print("clock test: done", flush=True)
    if "budget" in stages:
        scores, predicted = accuracy_budget.run(runs, settings, jobs)
        write(scores, results / "accuracy_budget.csv")
        write_predictions(predicted, predictions / "accuracy_budget")
        print("accuracy budget: done", flush=True)
    if "delay" in stages:
        scores, predicted = measurement_delay.run(training, settings, jobs)
        write(scores, results / "measurement_delay.csv")
        write_predictions({"measurement_delay": predicted}, predictions)
        print("measurement delay: done", flush=True)
    if "separate" in stages:
        write(separate_implementation.run(data, settings["separate_implementation"], limit, jobs),
              results / "separate_implementation.csv")
        print("separate implementation: done", flush=True)


def run_example(jobs):
    """Run every stage on constructed data with small models."""
    from examples.constructed_data import write_files
    out = ROOT / "outputs" / "example"
    write_files(out / "data")
    settings = yaml.safe_load((ROOT / "examples" / "settings.yaml").read_text(encoding="utf-8"))
    run_stages(out / "data", out, settings, STAGES, jobs)
    summary = pd.read_csv(out / "results" / "extreme_runs_removed" / "split_summary.csv")
    print(summary[["model", "features", "random_mse", "later_mse", "later_to_random"]]
          .round(2).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data", help="folder written by download_data.py")
    parser.add_argument("--out", default="outputs", help="folder for the new files")
    parser.add_argument("--settings", default=ROOT / "config" / "settings.yaml")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes")
    parser.add_argument("--example", action="store_true",
                        help="run all stages on small constructed data")
    arguments = parser.parse_args()
    if arguments.example:
        run_example(arguments.jobs)
        return
    settings = yaml.safe_load(Path(arguments.settings).read_text(encoding="utf-8"))
    run_stages(arguments.data, arguments.out, settings, arguments.stages, arguments.jobs)


if __name__ == "__main__":
    main()
