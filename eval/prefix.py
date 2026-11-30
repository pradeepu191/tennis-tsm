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
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import load_checkpoint, make_loader, metrics, pick_device, predict  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--frames-root")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = pick_device(args.device)
    model, cfg, _ = load_checkpoint(args.ckpt, device)
    if args.frames_root:
        cfg["data"]["frames_root"] = args.frames_root
    fractions = cfg["eval"]["prefix_fractions"]
    num_frames = cfg["data"]["num_frames"]

    rows = []

    # stream mode: one forward pass, truncate the running average
    loader = make_loader(cfg, args.split)
    num_classes = len(loader.dataset.classes)
    frame_logits, labels = predict(model, loader, device)
    for fraction in fractions:
        k = max(1, int(fraction * num_frames))
        preds = frame_logits[:, :k].mean(dim=1).argmax(dim=1)
        result = metrics(labels.numpy(), preds.numpy(), num_classes)
        rows.append(["stream", fraction, k, result["accuracy"], result["macro_f1"]])

    # resample mode: a fresh loader per fraction
    for fraction in fractions:
        loader = make_loader(cfg, args.split, prefix_fraction=fraction)
        frame_logits, labels = predict(model, loader, device)
        preds = frame_logits.mean(dim=1).argmax(dim=1)
        result = metrics(labels.numpy(), preds.numpy(), num_classes)
        rows.append(["resample", fraction, num_frames, result["accuracy"], result["macro_f1"]])

    print(f"{cfg['name']} | {args.split}")
    print(f"{'mode':9s} {'fraction':>8s} {'frames':>6s} {'acc':>6s} {'mF1':>6s}")
    for mode, fraction, k, acc, f1 in rows:
        print(f"{mode:9s} {fraction:8.2f} {k:6d} {acc:6.3f} {f1:6.3f}")

    out_path = os.path.join(ROOT, "results", f"{cfg['name']}_prefix_{args.split}.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config", "mode", "fraction", "frames_used", "accuracy", "macro_f1"])
        for mode, fraction, k, acc, f1 in rows:
            writer.writerow([cfg["name"], mode, fraction, k, f"{acc:.4f}", f"{f1:.4f}"])
    print("wrote", out_path)


if __name__ == "__main__":
    main()
