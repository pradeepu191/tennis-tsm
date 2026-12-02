"""Report figure from results/: early recognition curves.

Usage: python scripts/plots.py                                  # fixed split, seeds 0-2, tag mps
       python scripts/plots.py --suffix hflip --folds           # e.g. *_hflip_f<k>_s0_mps runs

Writes to results/figures/:
  early_recognition.png  accuracy vs fraction of the clip observed, stream mode; mean +/- std over runs
  *.csv                  the exact numbers behind each figure (table view)
Runs are found as results/<config>[_f<k>]_s<seed>_<tag>_earliness_val.json.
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
    fig, ax = plt.subplots(figsize=(6, 4))
    rows = []
    for config, label, color, dash in SERIES:
        runs = [json.load(open(p)) for p in find_runs(config + suffix, "earliness_val", tag, folds)]
        if not runs:
            continue
        grid = np.array(runs[0]["grid"])
        acc = np.array([r["clip"]["accuracy"] for r in runs])
        mean, std = acc.mean(axis=0), acc.std(axis=0, ddof=1) if len(acc) > 1 else np.zeros(len(grid))
        ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
        ax.plot(grid, mean, color=color, linestyle=dash, linewidth=2, label=label)
        for g, m, s in zip(grid, mean, std):
            rows.append([config + suffix, len(runs), g, round(m, 4), round(s, 4)])
    style(ax, "", "fraction of clip observed", "accuracy (val)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.2, 0.85)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(f"Early recognition, stream mode (mean ± std over runs{', ' + suffix.strip('_') if suffix else ''})",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(os.path.join(out_dir, f"early_recognition{suffix}.png"), dpi=160, facecolor="#fcfcfb")
    with open(os.path.join(out_dir, f"early_recognition{suffix}.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["config", "runs", "fraction", "accuracy_mean", "accuracy_std"]] + rows)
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
    print(f"wrote {out_dir}: early_recognition{suffix} ({n1} points)")


if __name__ == "__main__":
    main()
