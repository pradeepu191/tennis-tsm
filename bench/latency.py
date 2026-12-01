"""Streaming inference benchmark: per-frame latency, FPS, peak memory, params, MACs.

Measures stream mode (one frame in, one prediction out, feature caches updated), which is
what the proposal reports. With bench.include_preprocessing the timer also covers turning a raw
camera frame (uint8 BGR, 640x480 like THETIS) into the model input: BGR->RGB, center crop,
resize, normalize, exactly as eval does (data.dataset.crop_and_resize).

Usage: python bench/latency.py --config configs/mbv2_tsm.yaml [--threads 1] [--device cpu]
Appends one row (split "bench") to results/runs.csv unless --no-log.
"""
import argparse
import copy
import csv
import datetime
import os
import resource
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import load_config  # noqa: E402
from data.dataset import preprocess_frame  # noqa: E402
from engine import RUNS_CSV, git_commit  # noqa: E402
from models import build_model  # noqa: E402
from models.temporal_shift import set_mode  # noqa: E402


def peak_rss_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes on macOS, KiB on Linux


def per_frame_macs(model, res):
    """MACs of one frame through the backbone. The shift itself adds no MACs."""
    from thop import profile

    backbone = copy.deepcopy(model.backbone).cpu()
    set_mode(backbone, "stream")
    macs, _ = profile(backbone, inputs=(torch.zeros(1, 3, res, res),), verbose=False)
    return macs


def preprocess(raw_bgr, res, device):
    return preprocess_frame(raw_bgr, res).to(device)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", help="override bench.device (cpu | mps | cuda)")
    parser.add_argument("--no-log", action="store_true", help="do not append to results/runs.csv")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["model"]["pretrained"] = "none"  # weights do not affect timing
    bench = cfg["bench"]
    device = torch.device(args.device or bench["device"])
    torch.set_num_threads(args.threads)
    res = cfg["data"]["resolution"]

    model = build_model(cfg).eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    macs_g = per_frame_macs(model, res) / 1e9
    model.to(device)
    set_mode(model, "stream")

    rng = np.random.default_rng(0)
    raw = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)  # content does not affect timing
    fixed_input = preprocess(raw, res, device)

    times = []
    with torch.no_grad():
        for i in range(bench["warmup_frames"] + bench["timed_frames"]):
            sync(device)
            start = time.perf_counter()
            x = preprocess(raw, res, device) if bench["include_preprocessing"] else fixed_input
            logits = model(x)
            sync(device)
            if i >= bench["warmup_frames"]:
                times.append(time.perf_counter() - start)
    assert logits.shape == (1, cfg["model"]["num_classes"])
    pre = []
    for _ in range(bench["timed_frames"]):
        sync(device)
        start = time.perf_counter()
        preprocess(raw, res, device)
        sync(device)
        pre.append(time.perf_counter() - start)
    pre_ms = 1000 * sorted(pre)[len(pre) // 2]

    times.sort()
    median_ms = 1000 * times[len(times) // 2]
    p95_ms = 1000 * times[int(0.95 * len(times))]
    fps = 1000 / median_ms
    peak_mb = peak_rss_mb()
    print(f"{cfg['name']} | {device} x{args.threads} threads | preprocessing {bench['include_preprocessing']}")
    print(f"median {median_ms:.2f} ms, p95 {p95_ms:.2f} ms, {fps:.1f} FPS (preprocessing alone {pre_ms:.2f} ms)")
    print(f"params {params_m:.2f} M, {macs_g:.3f} GMACs/frame, peak RSS {peak_mb:.0f} MB (whole process)")

    if not args.no_log:
        with open(RUNS_CSV) as f:
            header = next(csv.reader(f))
        notes = f"{device} x{args.threads}thr, preproc={bench['include_preprocessing']}, p95={p95_ms:.2f}ms, preproc_only={pre_ms:.2f}ms"
        row = {
            "date": datetime.date.today().isoformat(), "config": cfg["name"], "git_commit": git_commit(),
            "split": "bench", "num_frames": cfg["data"]["num_frames"], "shift": cfg["model"]["shift"],
            "shift_div": cfg["model"]["shift_div"], "median_latency_ms": f"{median_ms:.3f}", "fps": f"{fps:.1f}",
            "peak_mem_mb": f"{peak_mb:.0f}", "params_m": f"{params_m:.3f}", "macs_g": f"{macs_g:.4f}",
            "notes": "; ".join(x for x in [notes, args.notes] if x),
        }
        with open(RUNS_CSV, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=header, restval="").writerow(row)
        print("appended to", RUNS_CSV)


if __name__ == "__main__":
    main()
