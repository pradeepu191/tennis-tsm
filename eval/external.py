"""Evaluate trained checkpoints on the frozen external dataset; write metrics and plots."""
import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from data.dataset import StrokeClips, sample_indices
from data.prepare_external import sha256, write_csv
from engine import append_run, git_commit, metrics, pick_device, predict
from models import build_model

GRID = [i / 20 for i in range(1, 21)]
CORE_CONFIGS = ["mbv2_tsm_hflip", "mbv2_noshift_hflip", "mbv3s_tsm", "mbv3s_noshift"]


def configure_precision(allow_tf32=False):
    """Use full FP32 by default: TF32 can flip close predictions on this small set."""
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32


def core_config(cfg):
    """Use saved training settings, since older V3 names do not imply flip augmentation."""
    if (not cfg["train"].get("hflip", False) or cfg["data"]["num_frames"] != 8
            or cfg["data"]["resolution"] != 224
            or cfg["data"].get("canonicalize_handedness", False)
            or cfg["model"].get("dropout", .2) != .2
            or (cfg["model"]["shift"] == "causal" and cfg["model"]["shift_div"] != 8)):
        return None
    backbone = {"mobilenet_v2": "mbv2", "mobilenet_v3_small": "mbv3s"}.get(cfg["model"]["backbone"])
    if backbone is None:
        return None
    shift = "tsm" if cfg["model"]["shift"] == "causal" else "noshift"
    return f"{backbone}_{shift}" + ("_hflip" if backbone == "mbv2" else "")


def verify_dataset(root):
    report = json.loads((root / "preparation.json").read_text())
    for name, expected in (report["files_sha256"] | report["frame_sha256"]).items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path) != expected:
            raise ValueError(f"Prepared dataset changed: {name}. Prepare a new version.")
    return report


def external_config(cfg, root):
    cfg = deepcopy(cfg)
    cfg["data"].update({"frames_root": str(root / "frames"), "splits": str(root / "splits.json"),
                        "label_map": str(root / "label_map.yaml"), "canonicalize_handedness": False})
    cfg["train"].update({"num_workers": 0, "batch_size": 4})
    return cfg


class ExternalClips(StrokeClips):
    def __init__(self, cfg, fraction=1., mirror=False):
        super().__init__(cfg, "external", train=False, prefix_fraction=fraction)
        self.mirror = mirror

    def __getitem__(self, index):
        clip, label = super().__getitem__(index)
        return (clip.flip(-1) if self.mirror else clip), label


def stream_predictions(logits, counts, fraction):
    """Abstain (-1) until a sampled frame actually exists before the time cutoff."""
    used = [sum(index < int(count * fraction) for index in sample_indices(count, logits.shape[1]))
            for count in counts]
    predictions = np.array([int(logits[i, :k].mean(0).argmax()) if k else -1
                            for i, k in enumerate(used)])
    return predictions, used


def prefix_metrics(model, cfg, device, logits, labels, dataset, mirror):
    rows = []
    counts = [clip[2] for clip in dataset.clips]
    for fraction in GRID:
        predictions, used = stream_predictions(logits, counts, fraction)
        score = metrics(labels, predictions, len(dataset.classes))
        rows.append({"mode": "stream", "fraction": fraction, "accuracy": score["accuracy"],
                     "macro_f1": score["macro_f1"], "coverage": float(np.mean(np.array(used) > 0)),
                     "mean_frames_used": float(np.mean(used))})
    for fraction in GRID:
        if fraction == 1.:
            prefix_logits = logits
        else:
            loader = DataLoader(ExternalClips(cfg, fraction, mirror), batch_size=4, num_workers=0)
            prefix_logits, _ = predict(model, loader, device)
        predictions = prefix_logits.mean(1).argmax(1).numpy()
        score = metrics(labels, predictions, len(dataset.classes))
        rows.append({"mode": "resample", "fraction": fraction, "accuracy": score["accuracy"],
                     "macro_f1": score["macro_f1"], "coverage": 1.,
                     "mean_frames_used": cfg["data"]["num_frames"]})
    return rows


def evaluate_checkpoint(path, root, device, mirror=False, handedness=None):
    root, path = Path(root).resolve(), Path(path).resolve()
    report = verify_dataset(root)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    original_cfg = deepcopy(checkpoint["cfg"])
    inference_cfg = deepcopy(original_cfg)
    inference_cfg["model"]["pretrained"] = "none"
    model = build_model(inference_cfg)
    model.load_state_dict(checkpoint["model"])
    model = model.to(device).eval()
    classes = report["classes"]
    # Check the checkpoint's original class mapping before replacing dataset paths.
    mapping = Path(original_cfg["data"].get("label_map", "data/label_map.yaml"))
    if not mapping.is_absolute():
        mapping = ROOT / mapping
    if not mapping.is_file():
        raise ValueError(f"Cannot verify checkpoint class order; label map missing: {mapping}")
    if yaml.safe_load(mapping.read_text())["classes"] != classes:
        raise ValueError("Checkpoint and external class orders differ")
    if original_cfg["model"]["num_classes"] != len(classes):
        raise ValueError("Checkpoint class count differs")
    canonical = original_cfg["data"].get("canonicalize_handedness", False)
    if canonical and handedness not in ("L", "R"):
        raise ValueError("This checkpoint canonicalizes handedness; pass --handedness L or R")
    effective_mirror = mirror ^ (canonical and handedness == "L")
    cfg = external_config(original_cfg, root)
    dataset = ExternalClips(cfg, mirror=effective_mirror)
    if len(dataset) != report["num_clips"]:
        raise ValueError("Prepared clip count differs from loader")
    logits, labels = predict(model, DataLoader(dataset, batch_size=4, num_workers=0), device)
    labels = labels.numpy()
    predictions = logits.mean(1).argmax(1).numpy()
    result = metrics(labels, predictions, len(classes))
    result.update({"config": cfg["name"], "base_config": cfg.get("base_name", cfg["name"]),
                   "fold": cfg["data"].get("fold"), "seed": cfg["seed"],
                   "backbone": cfg["model"]["backbone"], "shift": cfg["model"]["shift"],
                   "num_frames": cfg["data"]["num_frames"], "num_clips": len(dataset),
                   "training_hflip": original_cfg["train"].get("hflip", False),
                   "core_config": core_config(original_cfg),
                   "checkpoint_config": deepcopy(checkpoint["cfg"]),
                   "classes": classes, "checkpoint": str(path), "checkpoint_sha256": sha256(path),
                   "train_commit": checkpoint.get("commit", "unknown"), "epoch": checkpoint.get("epoch"),
                   "eval_commit": git_commit(), "device": str(device), "torch_version": str(torch.__version__),
                   "precision": {"cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                                 "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32},
                   "preparation_sha256": sha256(root / "preparation.json"),
                   "eval_source_sha256": {name: sha256(ROOT / name) for name in
                                          ["eval/external.py", "data/dataset.py", "models/build.py",
                                           "models/temporal_shift.py", "engine.py"]},
                   "preprocessing": report["preprocessing"], "mirror_sensitivity": mirror,
                   "effective_mirror": effective_mirror, "canonicalize_handedness": canonical})
    per_clip = [{"clip_id": clip[0], "true": classes[int(label)], "predicted": classes[int(pred)],
                 "correct": int(label == pred)}
                for clip, label, pred in zip(dataset.clips, labels, predictions)]
    prefix = prefix_metrics(model, cfg, device, logits, labels, dataset, effective_mirror)
    result["earliest_fraction_at_90pct_full_accuracy"] = next(
        (row["fraction"] for row in prefix if row["mode"] == "stream" and row["coverage"] == 1.
         and row["accuracy"] >= 0.9 * result["accuracy"]), None) if result["accuracy"] > 0 else None
    return result, per_clip, prefix, cfg


def plot_results(out, records):
    # Keep caches local and select a headless backend before importing pyplot.
    os.environ.setdefault("MPLCONFIGDIR", str(out / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = defaultdict(list)
    for result, prefix, run_dir in records:
        group = f"{result['base_config']} (flip={result['training_hflip']})"
        groups[group].append((result, prefix))
        fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
        matrix = np.array(result["confusion"])
        ax.imshow(matrix, cmap="Blues", vmin=0)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, str(value), ha="center", va="center")
        ax.set(xticks=range(5), yticks=range(5), xticklabels=result["classes"],
               yticklabels=result["classes"], xlabel="Predicted", ylabel="True",
               title=f"{result['config']} — external, n={result['num_clips']}")
        fig.savefig(run_dir / "confusion.png", dpi=160)
        plt.close(fig)
    summary = []
    for name, runs in groups.items():
        summary.append({"config": name, "checkpoints": len(runs),
                        "accuracy_mean": float(np.mean([r[0]["accuracy"] for r in runs])),
                        "accuracy_std": float(np.std([r[0]["accuracy"] for r in runs])),
                        "macro_f1_mean": float(np.mean([r[0]["macro_f1"] for r in runs])),
                        "macro_f1_std": float(np.std([r[0]["macro_f1"] for r in runs]))})
    write_csv(out / "summary.csv", summary)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    x = np.arange(len(summary))
    axes[0].bar(x - .18, [r["accuracy_mean"] for r in summary], .36, label="Accuracy",
                yerr=[r["accuracy_std"] for r in summary])
    axes[0].bar(x + .18, [r["macro_f1_mean"] for r in summary], .36, label="Macro-F1",
                yerr=[r["macro_f1_std"] for r in summary])
    axes[0].set(xticks=x, xticklabels=[r["config"] for r in summary], ylim=(0, 1),
                title="External clips: mean ± population SD over checkpoints")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend()
    for name, runs in groups.items():
        curves = np.array([[row["accuracy"] for row in prefix if row["mode"] == "stream"]
                           for _, prefix in runs])
        axes[1].plot(GRID, curves.mean(0), marker=".", label=name)
    axes[1].set(xlabel="Fraction of observed clip", ylabel="Accuracy", ylim=(0, 1),
                title="Causal stream: no future frames; abstentions count as errors")
    axes[1].legend(fontsize=8)
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "recordings/external_tennis/prepared_25")
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-tf32", action="store_true",
                        help="opt into reduced-precision CUDA operations; default is full FP32")
    parser.add_argument("--mirror", action="store_true", help="separate mirrored sensitivity run")
    parser.add_argument("--handedness", choices=["L", "R"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    configure_precision(args.allow_tf32)
    for path in args.checkpoints:
        if not path.is_file():
            parser.error(f"Checkpoint missing: {path}")
    if len({sha256(path) for path in args.checkpoints}) != len(args.checkpoints):
        parser.error("Duplicate checkpoint contents; each trained checkpoint must be counted once")
    verify_dataset(args.data_root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    split = "external_mirrored" if args.mirror else "external"
    out = args.out or ROOT / "results/external_tennis" / f"{stamp}_{split}"
    out.mkdir(parents=True, exist_ok=False)
    device = pick_device(args.device)
    records = []
    for index, path in enumerate(args.checkpoints):
        print(f"Evaluating {path} on {device}", flush=True)
        result, predictions, prefix, cfg = evaluate_checkpoint(
            path, args.data_root, device, args.mirror, args.handedness)
        run_dir = out / f"run_{index:03d}_{result['checkpoint_sha256'][:12]}"
        run_dir.mkdir()
        (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        write_csv(run_dir / "predictions.csv", predictions)
        write_csv(run_dir / "prefix.csv", prefix)
        append_run(cfg, result["eval_commit"], split, result,
                   f"external dataset={result['preparation_sha256']}; checkpoint={result['checkpoint_sha256']}; output={run_dir}")
        records.append((result, prefix, run_dir))
        print(f"{cfg['name']}: accuracy={result['accuracy']:.3f}, macro-F1={result['macro_f1']:.3f}", flush=True)
    plot_results(out, records)
    missing = sorted(set(CORE_CONFIGS) - {record[0]["core_config"] for record in records})
    (out / "evaluation_status.json").write_text(json.dumps(
        {"missing_core_configs": missing, "complete_core_comparison": not missing,
         "orientation": split, "checkpoints_evaluated": len(records)}, indent=2) + "\n")
    print(f"Wrote {out}")
    if missing:
        print("Core comparison still missing:", ", ".join(missing))


if __name__ == "__main__":
    main()
