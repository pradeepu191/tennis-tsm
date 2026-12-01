"""Shared helpers for train.py and the eval scripts: device, loaders, inference, metrics, logging."""
import csv
import datetime
import os
import subprocess

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader

from data.dataset import StrokeClips
from models import build_model

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS_CSV = os.path.join(ROOT, "results", "runs.csv")


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def git_commit():
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    commit = result.stdout.strip() or "unknown"
    # results/ is excluded: evaluation itself appends to the tracked results/runs.csv, which
    # would otherwise mark every run after the first as "-dirty" although the code is unchanged.
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!results"],
                           cwd=ROOT, capture_output=True, text=True)
    if dirty.stdout.strip():
        commit += "-dirty"
    return commit


def make_loader(cfg, split, train=False, prefix_fraction=1.0, workers=None, onsets=None, persistent=True):
    """persistent=False for loaders iterated once: their workers then shut down when the pass ends,
    instead of in a garbage-collection finalizer, which can deadlock on macOS when one script
    creates many loaders in a row (eval/prefix.py)."""
    dataset = StrokeClips(cfg, split, train=train, prefix_fraction=prefix_fraction, onsets=onsets)
    if workers is None:
        workers = cfg["train"]["num_workers"]
    return DataLoader(
        dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=train,
        drop_last=train,
        num_workers=workers,
        persistent_workers=persistent and workers > 0,
    )


def load_checkpoint(path, device):
    """Rebuild the model from the config stored in the checkpoint. Returns (model, cfg, checkpoint)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint["cfg"]
    cfg["model"]["pretrained"] = "none"  # weights come from the checkpoint
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), cfg, checkpoint


@torch.no_grad()
def predict(model, loader, device):
    """Return per-frame logits (N, T, K) and labels (N,) for every clip in the loader."""
    model.eval()
    all_logits, all_labels = [], []
    for clips, labels in loader:
        all_logits.append(model.forward_frames(clips.to(device)).float().cpu())
        all_labels.append(labels)
    return torch.cat(all_logits), torch.cat(all_labels)


def metrics(y_true, y_pred, num_classes):
    labels = list(range(num_classes))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class_recall": recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def append_run(cfg, commit, split, result, notes=""):
    """Append one row to results/runs.csv. Latency columns are left blank for bench/ to fill."""
    with open(RUNS_CSV) as f:
        header = next(csv.reader(f))
    row = {
        "date": datetime.date.today().isoformat(),
        "config": cfg["name"],
        "git_commit": commit,
        "split": split,
        "num_frames": cfg["data"]["num_frames"],
        "shift": cfg["model"]["shift"],
        "shift_div": cfg["model"]["shift_div"],
        "accuracy": f"{result['accuracy']:.4f}",
        "macro_f1": f"{result['macro_f1']:.4f}",
        "notes": notes,
    }
    with open(RUNS_CSV, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=header, restval="").writerow(row)
