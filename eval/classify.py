"""Trimmed-stroke classification on held-out subjects.

Usage: python eval/classify.py --ckpt checkpoints/mbv2_tsm/best.pt
Prints accuracy, macro-F1, per-class recall and the confusion matrix, writes
results/<name>_<split>.json, and appends a row to results/runs.csv.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import append_run, git_commit, load_checkpoint, make_loader, metrics, pick_device, predict  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--frames-root")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    device = pick_device(args.device)
    model, cfg, checkpoint = load_checkpoint(args.ckpt, device)
    if args.frames_root:
        cfg["data"]["frames_root"] = args.frames_root

    loader = make_loader(cfg, args.split)
    classes = loader.dataset.classes
    frame_logits, labels = predict(model, loader, device)
    preds = frame_logits.mean(dim=1).argmax(dim=1)
    result = metrics(labels.numpy(), preds.numpy(), len(classes))

    # accuracy by skill level (THETIS p1-p31 beginners, p32-p55 experts)
    by_skill = {}
    for skill in ["beginner", "expert"]:
        hits, total = 0, 0
        for i, row in enumerate(loader.dataset.meta):
            if row.get("skill") == skill:
                total += 1
                hits += int(preds[i] == labels[i])
        if total > 0:
            by_skill[skill] = hits / total
    result["accuracy_by_skill"] = by_skill

    print(f"{cfg['name']} | {args.split} | {len(labels)} clips | epoch {checkpoint['epoch']}")
    print(f"accuracy {result['accuracy']:.3f} | macro-F1 {result['macro_f1']:.3f} | by skill {by_skill}")
    for name, recall in zip(classes, result["per_class_recall"]):
        print(f"  recall {name:9s} {recall:.3f}")
    print("confusion (rows true, cols predicted):", classes)
    for row in result["confusion"]:
        print("  ", row)

    result.update({"base_config": cfg.get("base_name", cfg["name"]), "fold": cfg["data"].get("fold"), "seed": cfg["seed"],
                   "config": cfg["name"], "split": args.split, "classes": classes,
                   "train_commit": checkpoint["commit"], "epoch": checkpoint["epoch"]})
    out_path = os.path.join(ROOT, "results", f"{cfg['name']}_{args.split}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    append_run(cfg, git_commit(), args.split, result, args.notes)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
