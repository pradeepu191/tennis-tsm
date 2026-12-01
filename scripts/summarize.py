"""Summarize cross-validation runs from results/<config>_f<fold>[_s<seed>]_val.json.

Usage: python scripts/summarize.py mbv2_tsm_hflip mbv2_noshift_hflip
For each config: one line per run, mean and standard deviation across runs, and the pooled
accuracy over every validation clip. With two or more configs, also the paired difference
between the first two, matched on (fold, seed).
"""
import glob
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_runs(config):
    runs = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "results", f"{config}_f*_val.json"))):
        with open(path) as f:
            result = json.load(f)
        if result.get("base_config") != config or result.get("fold") is None:
            continue
        runs[(result["fold"], result["seed"])] = result
    return runs


def mean_std(values):
    if len(values) < 2:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} +/- {statistics.stdev(values):.3f}"


def main():
    configs = sys.argv[1:]
    if not configs:
        print(__doc__)
        return
    all_runs = {}
    for config in configs:
        runs = load_runs(config)
        all_runs[config] = runs
        print(f"== {config}: {len(runs)} runs")
        if not runs:
            continue
        correct, total = 0, 0
        for (fold, seed), result in sorted(runs.items()):
            confusion = result["confusion"]
            n = sum(sum(row) for row in confusion)
            hits = sum(confusion[i][i] for i in range(len(confusion)))
            correct += hits
            total += n
            print(f"   fold {fold} seed {seed} | {n:4d} clips | acc {result['accuracy']:.3f} | macro-F1 {result['macro_f1']:.3f}")
        print(f"   accuracy  {mean_std([r['accuracy'] for r in runs.values()])}   (mean +/- std across runs)")
        print(f"   macro-F1  {mean_std([r['macro_f1'] for r in runs.values()])}")
        print(f"   pooled accuracy over all validation clips: {correct / total:.3f} ({correct}/{total})")
        print()

    if len(configs) >= 2:
        a, b = configs[0], configs[1]
        shared = sorted(set(all_runs[a]) & set(all_runs[b]))
        if shared:
            print(f"== paired: {a} minus {b}, matched on (fold, seed), {len(shared)} pairs")
            for metric in ["accuracy", "macro_f1"]:
                diffs = [all_runs[a][key][metric] - all_runs[b][key][metric] for key in shared]
                wins = sum(d > 0 for d in diffs)
                line = f"   {metric:9s} mean diff {statistics.mean(diffs):+.3f}"
                if len(diffs) >= 2:
                    # standard error of the mean difference: std / sqrt(n)
                    stderr = statistics.stdev(diffs) / len(diffs) ** 0.5
                    line += f" (std err {stderr:.3f})"
                print(line + f" | {a} ahead in {wins} of {len(diffs)} | diffs " + " ".join(f"{d:+.3f}" for d in diffs))


if __name__ == "__main__":
    main()
