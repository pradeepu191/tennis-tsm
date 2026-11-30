"""Error breakdown: which of the 12 original THETIS shot types and which subjects get misclassified.

Usage: python eval/errors.py --ckpt checkpoints/mbv2_tsm/best.pt --split val
Prints
  1. a 12 x 5 table: original shot type (rows) vs predicted class (cols), with recall per row
  2. per-subject accuracy, with skill level and the number of forehand<->backhand flips
and writes results/<name>_errors_<split>.csv listing every misclassified clip, most confident
mistakes first, so they can be inspected by eye in the frames folder.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import load_checkpoint, make_loader, pick_device, predict  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--frames-root")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = pick_device(args.device)
    model, cfg, _ = load_checkpoint(args.ckpt, device)
    if args.frames_root:
        cfg["data"]["frames_root"] = args.frames_root

    loader = make_loader(cfg, args.split)  # shuffle is off, so predictions line up with dataset.meta
    classes = loader.dataset.classes
    meta = loader.dataset.meta
    frame_logits, labels = predict(model, loader, device)
    probs = torch.softmax(frame_logits.mean(dim=1), dim=1)
    preds = probs.argmax(dim=1)

    # 1. original shot type vs predicted class
    table = defaultdict(lambda: [0] * len(classes))
    for i, row in enumerate(meta):
        table[row["fine_label"]][int(preds[i])] += 1
    print(f"{cfg['name']} | {args.split} | {len(meta)} clips")
    print()
    print(f"{'shot type':22s} {'true':9s} " + " ".join(f"{c[:8]:>8s}" for c in classes) + "   recall")
    order = sorted(table, key=lambda fine: (classes.index(next(r["label"] for r in meta if r["fine_label"] == fine)), fine))
    for fine in order:
        true_class = next(r["label"] for r in meta if r["fine_label"] == fine)
        counts = table[fine]
        recall = counts[classes.index(true_class)] / sum(counts)
        print(f"{fine:22s} {true_class:9s} " + " ".join(f"{n:8d}" for n in counts) + f"   {recall:.2f}")

    # 2. per subject
    fore, back = classes.index("forehand"), classes.index("backhand")
    by_subject = defaultdict(lambda: {"n": 0, "hit": 0, "flips": 0, "skill": ""})
    for i, row in enumerate(meta):
        entry = by_subject[int(row["subject"])]
        entry["skill"] = row["skill"]
        entry["n"] += 1
        truth, pred = int(labels[i]), int(preds[i])
        if truth == pred:
            entry["hit"] += 1
        if (truth == fore and pred == back) or (truth == back and pred == fore):
            entry["flips"] += 1
    print()
    print(f"{'subject':>7s} {'skill':9s} {'clips':>5s} {'acc':>6s} {'fore<->back flips':>18s}")
    for subject in sorted(by_subject, key=lambda s: by_subject[s]["hit"] / by_subject[s]["n"]):
        entry = by_subject[subject]
        print(f"{'p' + str(subject):>7s} {entry['skill']:9s} {entry['n']:5d} {entry['hit'] / entry['n']:6.2f} {entry['flips']:18d}")

    # 3. every mistake, most confident first
    mistakes = []
    for i, row in enumerate(meta):
        truth, pred = int(labels[i]), int(preds[i])
        if truth != pred:
            mistakes.append([row["clip_id"], row["subject"], row["skill"], row["fine_label"],
                             classes[truth], classes[pred], f"{float(probs[i, pred]):.3f}", f"{float(probs[i, truth]):.3f}"])
    mistakes.sort(key=lambda m: -float(m[6]))
    out_path = os.path.join(ROOT, "results", f"{cfg['name']}_errors_{args.split}.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "subject", "skill", "fine_label", "true", "pred", "p_pred", "p_true"])
        writer.writerows(mistakes)
    print()
    print(f"{len(mistakes)} mistakes written to {out_path}")


if __name__ == "__main__":
    main()
