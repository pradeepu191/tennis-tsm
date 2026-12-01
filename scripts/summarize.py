"""Summarize cross-validation runs.

Usage: python scripts/summarize.py mbv2_tsm_hflip mbv2_noshift_hflip
       python scripts/summarize.py --split test mbv2_tsm_hflip mbv2_noshift_hflip
Reads results/<config>_f<fold>[_s<seed>]_<split>.json and ..._prefix_<split>.csv and prints
  1. per config: one line per run, mean and standard deviation, pooled accuracy over all clips
  2. the paired difference between the FIRST config and each other one, matched on (fold, seed)
  3. the early-recognition table: mean accuracy across runs at each observed fraction
  4. the paired difference with seeds averaged inside each fold first. Runs that share a fold
     share their validation subjects, so this fold-level number is the one to report.

With --split test every model is scored on the same 8 test subjects, so the spread across runs
reflects training noise only, not subject noise.
"""
import argparse
import csv
import json
import os
import re
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
TAG = ""  # run-name tag from train.py --tag (e.g. "_mps"); set by --tag


def run_files(config, suffix):
    """Map (fold, seed) -> path for files named <config>_f<fold>[_s<seed>]<suffix>."""
    pattern = re.compile("^" + re.escape(config) + r"_f(\d+)(?:_s(\d+))?" + re.escape(TAG + suffix) + "$")
    found = {}
    for name in sorted(os.listdir(RESULTS)):
        match = pattern.match(name)
        if match:
            seed = int(match.group(2)) if match.group(2) is not None else None
            found[(int(match.group(1)), seed)] = os.path.join(RESULTS, name)
    return found


def load_runs(config, split):
    runs = {}
    for (fold, _), path in run_files(config, f"_{split}.json").items():
        with open(path) as f:
            result = json.load(f)
        runs[(fold, result["seed"])] = result
    return runs


def load_prefix(config, split):
    """Map (mode, fraction) -> list of accuracies, one per run."""
    table = {}
    for path in run_files(config, f"_prefix_{split}.csv").values():
        with open(path) as f:
            for row in csv.DictReader(f):
                table.setdefault((row["mode"], float(row["fraction"])), []).append(float(row["accuracy"]))
    return table


def load_prefix_by_run(config, split):
    """Map (fold, seed) -> {(mode, fraction): accuracy}."""
    runs = {}
    for (fold, seed), path in run_files(config, f"_prefix_{split}.csv").items():
        with open(path) as f:
            # unsuffixed files are seed 0, as in load_runs
            runs[(fold, seed or 0)] = {(row["mode"], float(row["fraction"])): float(row["accuracy"])
                                       for row in csv.DictReader(f)}
    return runs


def mean_std(values):
    if len(values) < 2:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} +/- {statistics.stdev(values):.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--tag", default="", help="only runs trained with train.py --tag TAG, e.g. mps")
    parser.add_argument("configs", nargs="+")
    args = parser.parse_args()
    global TAG
    TAG = f"_{args.tag}" if args.tag else ""
    configs, split = args.configs, args.split
    print(f"split: {split}")

    all_runs = {}
    for config in configs:
        runs = load_runs(config, split)
        all_runs[config] = runs
        print(f"== {config}: {len(runs)} runs")
        if not runs:
            print()
            continue
        correct, total = 0, 0
        for (fold, seed), result in sorted(runs.items()):
            confusion = result["confusion"]
            n = sum(sum(row) for row in confusion)
            correct += sum(confusion[i][i] for i in range(len(confusion)))
            total += n
            print(f"   fold {fold} seed {seed} | {n:4d} clips | acc {result['accuracy']:.3f} | macro-F1 {result['macro_f1']:.3f}")
        print(f"   accuracy  {mean_std([r['accuracy'] for r in runs.values()])}   (mean +/- std across runs)")
        print(f"   macro-F1  {mean_std([r['macro_f1'] for r in runs.values()])}")
        print(f"   pooled accuracy over all evaluated clips: {correct / total:.3f} ({correct}/{total})")
        print()

    first = configs[0]
    for other in configs[1:]:
        shared = sorted(set(all_runs[first]) & set(all_runs[other]))
        if not shared:
            continue
        print(f"== paired: {first} minus {other}, matched on (fold, seed), {len(shared)} pairs")
        for metric in ["accuracy", "macro_f1"]:
            diffs = [all_runs[first][key][metric] - all_runs[other][key][metric] for key in shared]
            wins = sum(d > 0 for d in diffs)
            line = f"   {metric:9s} mean diff {statistics.mean(diffs):+.3f}"
            if len(diffs) >= 2:
                # standard error of the mean difference: std / sqrt(n)
                line += f" (std err {statistics.stdev(diffs) / len(diffs) ** 0.5:.3f})"
            print(line + f" | first ahead in {wins} of {len(diffs)} | diffs " + " ".join(f"{d:+.3f}" for d in diffs))
        folds = sorted(set(fold for fold, _ in shared))
        if len(folds) >= 2 and len(shared) > len(folds):
            print(f"   seeds averaged within fold ({len(folds)} folds), the number to report:")
            for metric in ["accuracy", "macro_f1"]:
                per_fold = []
                for fold in folds:
                    values = [all_runs[first][key][metric] - all_runs[other][key][metric] for key in shared if key[0] == fold]
                    per_fold.append(statistics.mean(values))
                stderr = statistics.stdev(per_fold) / len(per_fold) ** 0.5
                wins = sum(d > 0 for d in per_fold)
                print(f"   {metric:9s} mean diff {statistics.mean(per_fold):+.3f} (std err {stderr:.3f}) | first ahead in "
                      f"{wins} of {len(per_fold)} folds | " + " ".join(f"{d:+.3f}" for d in per_fold))
        print()

    prefix = {config: load_prefix(config, split) for config in configs}
    keys = sorted(set(key for table in prefix.values() for key in table), key=lambda k: (k[0] != "stream", k[1]))
    if keys:
        print("== early recognition: mean accuracy across runs, by fraction of the clip observed")
        print(f"   {'mode':9s} {'fraction':>8s} " + " ".join(f"{c[-18:]:>18s}" for c in configs))
        for mode, fraction in keys:
            cells = []
            for config in configs:
                values = prefix[config].get((mode, fraction))
                cells.append(f"{statistics.mean(values):18.3f}" if values else f"{'-':>18s}")
            print(f"   {mode:9s} {fraction:8.2f} " + " ".join(cells))

    # same fold-level paired difference as above, at each observed fraction (stream = online TSM protocol)
    by_run = {config: load_prefix_by_run(config, split) for config in configs}
    for other in configs[1:]:
        shared = sorted(set(by_run[first]) & set(by_run[other]))
        folds = sorted(set(fold for fold, _ in shared))
        if len(folds) < 2:
            continue
        print(f"\n== early recognition, paired: {first} minus {other}, stream mode, seeds averaged within fold")
        for fraction in sorted(set(f for key in shared for m, f in by_run[first][key] if m == "stream")):
            per_fold = [statistics.mean(by_run[first][key][("stream", fraction)] - by_run[other][key][("stream", fraction)]
                                        for key in shared if key[0] == fold) for fold in folds]
            stderr = statistics.stdev(per_fold) / len(per_fold) ** 0.5
            print(f"   fraction {fraction:.2f} | mean diff {statistics.mean(per_fold):+.3f} (std err {stderr:.3f}) | "
                  f"first ahead in {sum(d > 0 for d in per_fold)} of {len(per_fold)} folds")


if __name__ == "__main__":
    main()
