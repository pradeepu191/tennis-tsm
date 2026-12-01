"""Early action recognition: accuracy vs. fraction of the clip observed.

Usage: python eval/prefix.py --ckpt checkpoints/mbv2_tsm/best.pt
Writes results/<name>_prefix_<split>.csv with one row per (mode, fraction).

Two modes, both reported:

  stream    One pass over the usual T frames of the full clip. The prediction at fraction f is
            the mean of the per-frame logits of the first floor(f*T) frames. Because the model
            is causal, those logits never saw a later frame, so this is exactly what a
            streaming deployment would output at that moment. Frame rate is fixed, compute
            grows with time. This is the headline number.

  resample  Re-sample T frames from inside the first f of the clip and classify as usual.
            Compute is constant, but the model sees a higher frame rate than it trained on.
            This is an upper-ish bound on what a model with a prefix-specific sampler could do.

Caveat: THETIS clips are about 5 s (82 frames at 17 fps in the one we inspected) and contain
setup time before the swing, so "25% of the clip" is not "25% of the stroke". Inspect clips
and state this when reporting.

--align onset adds stream_onset / resample_onset rows where the fraction is measured from the
estimated swing onset (data/onset.py, needs <frames_root>/onsets.csv) to the end of the clip.

Earliness: the smallest observed fraction (grid of 5% steps, stream mode, counting the sampled
frames whose source index falls before the cutoff in real clip time) at which accuracy
reaches eval.earliness_ratio (default 0.9) of the model's own full-clip accuracy. Written to
results/<name>_earliness_<split>.json.
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import json  # noqa: E402

import numpy as np  # noqa: E402

from data.dataset import prefix_cutoff, sample_indices  # noqa: E402
from data.onset import load_onsets  # noqa: E402
from engine import load_checkpoint, make_loader, metrics, pick_device, predict  # noqa: E402

GRID = [round(0.05 * i, 2) for i in range(1, 21)]


def stream_frames_used(dataset, fraction, onsets):
    """Per clip: how many of the T sampled frames lie inside the observed prefix (at least 1)."""
    used = []
    for clip_id, _, available in dataset.clips:
        cutoff = prefix_cutoff(available, fraction, onsets.get(clip_id, 0) if onsets else 0)
        indices = sample_indices(available, dataset.num_frames)
        used.append(max(1, sum(i < cutoff for i in indices)))
    return used


def stream_predict(frame_logits, used):
    """Running causal mean of the first used[i] frame logits for clip i."""
    return np.array([frame_logits[i, :k].mean(dim=0).argmax().item() for i, k in enumerate(used)])


def earliness(accuracies, full, ratio):
    """First grid fraction whose accuracy reaches ratio * full, else None."""
    for fraction, acc in zip(GRID, accuracies):
        if acc >= ratio * full:
            return fraction
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--frames-root")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--align", choices=["none", "onset"], default="none",
                        help="also report prefixes measured from the swing onset")
    args = parser.parse_args()

    device = pick_device(args.device)
    model, cfg, _ = load_checkpoint(args.ckpt, device)
    if args.frames_root:
        cfg["data"]["frames_root"] = args.frames_root
    fractions = cfg["eval"]["prefix_fractions"]
    num_frames = cfg["data"]["num_frames"]

    onsets = load_onsets(cfg["data"]["frames_root"]) if args.align == "onset" else None
    ratio = cfg["eval"].get("earliness_ratio", 0.9)
    rows = []

    # stream mode: one forward pass, truncate the running average
    loader = make_loader(cfg, args.split, persistent=False)
    num_classes = len(loader.dataset.classes)
    frame_logits, labels = predict(model, loader, device)
    for fraction in fractions:
        k = max(1, int(fraction * num_frames))
        preds = frame_logits[:, :k].mean(dim=1).argmax(dim=1)
        result = metrics(labels.numpy(), preds.numpy(), num_classes)
        rows.append(["stream", fraction, k, result["accuracy"], result["macro_f1"]])
    if onsets is not None:
        for fraction in fractions:
            used = stream_frames_used(loader.dataset, fraction, onsets)
            result = metrics(labels.numpy(), stream_predict(frame_logits, used), num_classes)
            rows.append(["stream_onset", fraction, float(np.mean(used)), result["accuracy"], result["macro_f1"]])

    # earliness on a fine grid, stream mode only (one pass, so the grid is free)
    full_acc = metrics(labels.numpy(), frame_logits.mean(dim=1).argmax(dim=1).numpy(), num_classes)["accuracy"]
    early = {"ratio": ratio, "full_accuracy": full_acc, "grid": GRID}
    for name, align in [("clip", None), ("onset", onsets)]:
        if name == "onset" and onsets is None:
            continue
        accs = [metrics(labels.numpy(), stream_predict(frame_logits, stream_frames_used(loader.dataset, f, align)),
                        num_classes)["accuracy"] for f in GRID]
        early[name] = {"accuracy": accs, "earliest_fraction": earliness(accs, full_acc, ratio)}

    # resample mode: a fresh loader per fraction
    modes = [("resample", None)] + ([("resample_onset", onsets)] if onsets is not None else [])
    for mode, align in modes:
        for fraction in fractions:
            loader = make_loader(cfg, args.split, prefix_fraction=fraction, onsets=align, persistent=False)
            frame_logits, labels = predict(model, loader, device)
            preds = frame_logits.mean(dim=1).argmax(dim=1)
            result = metrics(labels.numpy(), preds.numpy(), num_classes)
            rows.append([mode, fraction, num_frames, result["accuracy"], result["macro_f1"]])

    print(f"{cfg['name']} | {args.split}")
    print(f"{'mode':14s} {'fraction':>8s} {'frames':>6s} {'acc':>6s} {'mF1':>6s}")
    for mode, fraction, k, acc, f1 in rows:
        print(f"{mode:14s} {fraction:8.2f} {k:6.2f} {acc:6.3f} {f1:6.3f}")
    for name in ["clip", "onset"]:
        if name in early:
            print(f"earliest {name}-aligned fraction reaching {ratio:.0%} of full accuracy "
                  f"({full_acc:.3f}): {early[name]['earliest_fraction']}")

    out_path = os.path.join(ROOT, "results", f"{cfg['name']}_prefix_{args.split}.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config", "mode", "fraction", "frames_used", "accuracy", "macro_f1"])
        for mode, fraction, k, acc, f1 in rows:
            writer.writerow([cfg["name"], mode, fraction, k, f"{acc:.4f}", f"{f1:.4f}"])
    early_path = os.path.join(ROOT, "results", f"{cfg['name']}_earliness_{args.split}.json")
    with open(early_path, "w") as f:
        json.dump(early, f, indent=2)
    print("wrote", out_path, "and", early_path)


if __name__ == "__main__":
    main()
