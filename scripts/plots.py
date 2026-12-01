"""Report figures from results/: early recognition curves and accuracy vs latency.

Usage: python scripts/plots.py                                  # fixed split, seeds 0-2, tag mps
       python scripts/plots.py --suffix hflip --folds           # e.g. *_hflip_f<k>_s0_mps runs

Writes to results/figures/:
  early_recognition.png  accuracy vs fraction observed, stream mode, measured from the clip start
                         (left) and from the estimated swing onset (right); mean +/- std over runs
  accuracy_latency.png   mean accuracy (+/- std) vs 1-thread CPU per-frame latency (bench rows)
  *.csv                  the exact numbers behind each figure (table view)
Runs are found as results/<config>[_f<k>]_s<seed>_<tag>_{val,earliness_val}.json.
"""
import argparse
import csv
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

# Categorical slots 1-4 of the validated reference palette, in fixed order.
# Two sit below 3:1 contrast on white, so every series also gets a line style and a direct label.
SERIES = [
    ("mbv2_noshift", "MobileNetV2, no shift", "#2a78d6", "--"),
    ("mbv2_tsm", "MobileNetV2 + TSM", "#eb6834", "-"),
    ("mbv3s_noshift", "MobileNetV3-S, no shift", "#1baf7a", "--"),
    ("mbv3s_tsm", "MobileNetV3-S + TSM", "#eda100", "-"),
]
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e6e5e1"


def find_runs(config, kind, tag, folds):
    fold = r"_f\d+" if folds else ""
    pattern = re.compile(rf"^{re.escape(config)}{fold}_s\d+_{re.escape(tag)}_{kind}\.json$")
    return sorted(p for p in glob.glob(os.path.join(RESULTS, f"{config}_*{kind}.json"))
                  if pattern.match(os.path.basename(p)))


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def early_recognition(suffix, tag, folds, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    rows = []
    for ax, align, title in [(axes[0], "clip", "Measured from clip start"),
                             (axes[1], "onset", "Measured from swing onset")]:
        for config, label, color, dash in SERIES:
            paths = find_runs(config + suffix, "earliness_val", tag, folds)
            runs = [json.load(open(p)) for p in paths]
            runs = [r for r in runs if align in r]
            if not runs:
                continue
            grid = np.array(runs[0]["grid"])
            acc = np.array([r[align]["accuracy"] for r in runs])
            mean, std = acc.mean(axis=0), acc.std(axis=0, ddof=1) if len(acc) > 1 else np.zeros(len(grid))
            ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
            ax.plot(grid, mean, color=color, linestyle=dash, linewidth=2, label=label)
            for g, m, s in zip(grid, mean, std):
                rows.append([align, config + suffix, len(runs), g, round(m, 4), round(s, 4)])
        style(ax, title, "fraction observed", "accuracy (val)" if align == "clip" else "")
        ax.set_xlim(0, 1)
        ax.set_ylim(0.2, 0.85)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(f"Early recognition, stream mode (mean ± std over runs{', ' + suffix.strip('_') if suffix else ''})",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(os.path.join(out_dir, f"early_recognition{suffix}.png"), dpi=160, facecolor="#fcfcfb")
    with open(os.path.join(out_dir, f"early_recognition{suffix}.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["align", "config", "runs", "fraction", "accuracy_mean", "accuracy_std"]] + rows)
    return len(rows)


def accuracy_latency(suffix, tag, folds, out_dir):
    with open(os.path.join(RESULTS, "runs.csv")) as f:
        bench = [r for r in csv.DictReader(f) if r["split"] == "bench" and "x1thr" in r["notes"]]
    latency = {}
    for r in bench:  # last 1-thread row per config wins
        latency[r["config"]] = (float(r["median_latency_ms"]), float(r["macs_g"]))
    fig, ax = plt.subplots(figsize=(6, 4))
    rows = []
    for config, label, color, _ in SERIES:
        accs = [json.load(open(p))["accuracy"] for p in find_runs(config + suffix, "val", tag, folds)]
        if not accs or config not in latency:
            continue
        ms, macs = latency[config]
        mean, std = np.mean(accs), (np.std(accs, ddof=1) if len(accs) > 1 else 0.0)
        marker = "o" if "tsm" in config else "s"
        ax.errorbar(ms, mean, yerr=std, fmt=marker, color=color, markersize=9, capsize=4, linewidth=2,
                    markeredgecolor="#fcfcfb", markeredgewidth=2)
        # backbones sit at different latencies: MobileNetV3-S labels go left, MobileNetV2 labels right,
        # so no label crosses the other backbone's error bars
        left = config.startswith("mbv3s")
        ax.annotate(f"{label}\n{macs:.2f} GMACs/frame", (ms, mean), xytext=(-12 if left else 12, 0),
                    textcoords="offset points", ha="right" if left else "left", va="center", fontsize=8, color=INK)
        rows.append([config + suffix, len(accs), round(mean, 4), round(std, 4), ms, macs])
    style(ax, f"Accuracy vs CPU latency (1 thread, incl. preprocessing){' - ' + suffix.strip('_') if suffix else ''}",
          "median per-frame latency (ms)", "accuracy (val, mean ± std)")
    if rows:
        xs = [r[4] for r in rows]
        ax.set_xlim(min(xs) - 1.6, max(xs) + 1.6)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"accuracy_latency{suffix}.png"), dpi=160, facecolor="#fcfcfb")
    with open(os.path.join(out_dir, f"accuracy_latency{suffix}.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["config", "runs", "accuracy_mean", "accuracy_std", "latency_ms", "gmacs"]] + rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", default="", help="config suffix, e.g. hflip -> mbv2_tsm_hflip")
    parser.add_argument("--tag", default="mps")
    parser.add_argument("--folds", action="store_true", help="cross-validation runs (_f<k>)")
    args = parser.parse_args()
    suffix = f"_{args.suffix}" if args.suffix else ""
    out_dir = os.path.join(RESULTS, "figures")
    os.makedirs(out_dir, exist_ok=True)
    n1 = early_recognition(suffix, args.tag, args.folds, out_dir)
    n2 = accuracy_latency(suffix, args.tag, args.folds, out_dir)
    print(f"wrote {out_dir}: early_recognition{suffix} ({n1} points), accuracy_latency{suffix} ({n2} configs)")


if __name__ == "__main__":
    main()
