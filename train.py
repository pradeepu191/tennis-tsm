"""Fine-tune a backbone (with or without causal shift) on THETIS stroke clips.

Usage: python train.py --config configs/mbv2_tsm.yaml
Writes checkpoints/<name>/best.pt (best validation macro-F1) and checkpoints/<name>/log.csv.
The test split is never touched here.
"""
import argparse
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import load_config
from engine import git_commit, make_loader, metrics, pick_device, predict
from models import build_model


def clip_loss(frame_logits, labels, kind):
    """kind "clip": CE on the mean of all T frame logits (TSN/TSM consensus).
    kind "per_frame": mean over t of CE on the running mean of frames 0..t, i.e. the prediction
    a causal stream would show at every step, so early frames are trained to be decisive too.
    """
    if kind == "clip":
        return F.cross_entropy(frame_logits.mean(dim=1), labels)
    if kind == "per_frame":
        t = frame_logits.shape[1]
        steps = torch.arange(1, t + 1, device=frame_logits.device, dtype=frame_logits.dtype).view(1, t, 1)
        running = frame_logits.cumsum(dim=1) / steps
        return F.cross_entropy(running.flatten(0, 1), labels.repeat_interleave(t))
    raise ValueError(f"unknown train.loss {kind}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--frames-root")
    parser.add_argument("--out", default="checkpoints")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, help="override train.epochs (smoke tests)")
    parser.add_argument("--batch-size", type=int, help="override train.batch_size (smoke tests only)")
    parser.add_argument("--seed", type=int, help="override the config seed, adds _s<seed> to the run name")
    parser.add_argument("--fold", type=int, help="cross-validation fold (0-4), adds _f<fold> to the run name")
    parser.add_argument("--workers", type=int, help="override train.num_workers")
    parser.add_argument("--no-pretrained", action="store_true", help="skip the ImageNet download (smoke tests)")
    parser.add_argument("--tag", help="suffix for the run name, e.g. the device, so runs never overwrite each other")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.frames_root:
        cfg["data"]["frames_root"] = args.frames_root
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    if args.workers is not None:
        cfg["train"]["num_workers"] = args.workers
    if args.no_pretrained:
        cfg["model"]["pretrained"] = "none"
    cfg["base_name"] = cfg["name"]
    if args.fold is not None:
        cfg["data"]["fold"] = args.fold
        cfg["name"] += f"_f{args.fold}"
    if args.seed is not None:
        cfg["seed"] = args.seed
        cfg["name"] += f"_s{args.seed}"
    if args.tag:
        cfg["name"] += f"_{args.tag}"
    train_cfg = cfg["train"]

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    device = pick_device(args.device)
    train_loader = make_loader(cfg, "train", train=True)
    val_loader = make_loader(cfg, "val")
    classes = train_loader.dataset.classes
    num_classes = len(classes)

    model = build_model(cfg).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=train_cfg["lr"],
        momentum=train_cfg["momentum"],
        weight_decay=train_cfg["weight_decay"],
    )
    total_steps = train_cfg["epochs"] * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    out_dir = os.path.join(args.out, cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    commit = git_commit()
    print(f"{cfg['name']} | device {device} | commit {commit} | "
          f"{len(train_loader.dataset)} train / {len(val_loader.dataset)} val clips | "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params")

    log_path = os.path.join(out_dir, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_acc", "val_macro_f1", "seconds"])

    best_f1 = -1.0
    for epoch in range(1, train_cfg["epochs"] + 1):
        start = time.time()
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for clips, labels in train_loader:
            clips, labels = clips.to(device), labels.to(device)
            frame_logits = model.forward_frames(clips)
            logits = frame_logits.mean(dim=1)
            loss = clip_loss(frame_logits, labels, train_cfg.get("loss", "clip"))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)

        frame_logits, val_labels = predict(model, val_loader, device)
        val = metrics(val_labels.numpy(), frame_logits.mean(dim=1).argmax(dim=1).numpy(), num_classes)
        seconds = time.time() - start

        marker = ""
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            marker = "  <- best"
            torch.save(
                {"model": model.state_dict(), "cfg": cfg, "classes": classes, "epoch": epoch, "val": val, "commit": commit},
                os.path.join(out_dir, "best.pt"),
            )
        print(f"epoch {epoch:3d} | loss {loss_sum / seen:.4f} | train acc {correct / seen:.3f} | "
              f"val acc {val['accuracy']:.3f} | val macro-F1 {val['macro_f1']:.3f} | {seconds:.0f}s{marker}")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{loss_sum / seen:.4f}", f"{correct / seen:.4f}",
                                    f"{val['accuracy']:.4f}", f"{val['macro_f1']:.4f}", f"{seconds:.1f}"])

    print(f"best val macro-F1 {best_f1:.3f} -> {os.path.join(out_dir, 'best.pt')}")


if __name__ == "__main__":
    main()
