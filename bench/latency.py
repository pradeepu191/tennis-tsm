"""Streaming inference benchmark: per-frame latency, FPS, throughput, memory, params, MACs.

Measures stream mode (one frame in, one prediction out, feature caches updated), which is how the
official online TSM demo runs (mit-han-lab/temporal-shift-module, online_demo/main.py).
Protocol from the TSM paper (Lin et al., ICCV 2019): batch-1 latency averaged over many runs after
warm-up (Sec. 3.3 uses 200 warm-up and 1000 timed runs: pass --warmup 200 --runs 1000), throughput
at batch 16 (Sec. 5.4). Reported:
  latency     mean / median / p95 per frame, model only (paper and demo exclude data I/O) and with
              preprocessing (raw 640x480 uint8 BGR frame -> model input, exactly as eval)
  throughput  clips/s and frames/s at batch 16, T frames per clip (clip mode, as in the paper)
  memory      online shift cache (paper Sec. 4.2), peak activation (largest layer input+output, one
              frame), peak RSS of the whole process
  params, MACs per frame (thop; the shift itself has no MACs)

Usage: python bench/latency.py --config configs/mbv2_tsm.yaml [--threads 1] [--warmup 200 --runs 1000]
Appends one row (split "bench") to results/runs.csv unless --no-log.
"""
import argparse
import copy
import csv
import datetime
import os
import resource
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import load_config  # noqa: E402
from data.dataset import preprocess_frame  # noqa: E402
from engine import RUNS_CSV, git_commit  # noqa: E402
from models import build_model  # noqa: E402
from models.temporal_shift import CausalShift, set_mode  # noqa: E402


def peak_rss_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes on macOS, KiB on Linux


def per_frame_macs(model, res):
    from thop import profile

    backbone = copy.deepcopy(model.backbone)
    set_mode(backbone, "stream")
    macs, _ = profile(backbone, inputs=(torch.zeros(1, 3, res, res),), verbose=False)
    return macs


def peak_activation_mb(model, frame):
    """Largest (input + output) of any leaf layer for one frame, float32: the activation peak the
    course measures for layer-by-layer inference (MobileNetV2 peaks early, at high resolution)."""
    peak = 0

    def hook(module, inputs, output):
        nonlocal peak
        size = sum(t.numel() for t in inputs if torch.is_tensor(t)) + output.numel()
        peak = max(peak, size * 4)

    leaves = [m for m in model.modules() if not list(m.children())]
    handles = [m.register_forward_hook(hook) for m in leaves]
    with torch.no_grad():
        model(frame)
    for h in handles:
        h.remove()
    return peak / 2**20


def cache_mb(model):
    """Bytes held by the online shift caches after one frame (zero for no-shift models)."""
    return sum(m.cache.numel() * m.cache.element_size() for m in model.modules()
               if isinstance(m, CausalShift) and m.cache is not None) / 2**20


def timed(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append(1000 * (time.perf_counter() - start))
    times.sort()
    return statistics.mean(times), times[len(times) // 2], times[int(0.95 * len(times))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, help="override bench.warmup_frames (paper: 200)")
    parser.add_argument("--runs", type=int, help="override bench.timed_frames (paper: 1000)")
    parser.add_argument("--throughput-batch", type=int, default=16, help="paper Sec. 5.4 uses 16")
    parser.add_argument("--no-log", action="store_true", help="do not append to results/runs.csv")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["model"]["pretrained"] = "none"  # weights do not affect timing
    bench = cfg["bench"]
    warmup = args.warmup if args.warmup is not None else bench["warmup_frames"]
    runs = args.runs if args.runs is not None else bench["timed_frames"]
    torch.set_num_threads(args.threads)
    res, num_frames = cfg["data"]["resolution"], cfg["data"]["num_frames"]

    model = build_model(cfg).eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    macs_g = per_frame_macs(model, res) / 1e9

    raw = np.random.default_rng(0).integers(0, 256, size=(480, 640, 3), dtype=np.uint8)  # THETIS size
    frame = preprocess_frame(raw, res)  # (1, 1, 3, res, res)

    set_mode(model, "stream")
    with torch.no_grad():
        model(frame)
        cache = cache_mb(model)
        model_only = timed(lambda: model(frame), warmup, runs)
        set_mode(model, "stream")  # fresh caches for the second pass
        with_pre = timed(lambda: model(preprocess_frame(raw, res)), warmup, runs)
        pre_only = timed(lambda: preprocess_frame(raw, res), warmup // 4, runs // 4)
        set_mode(model, "stream")
        activation = peak_activation_mb(model, frame)
        peak_mb = peak_rss_mb()  # streaming peak, before the batch-16 throughput pass

        set_mode(model, "clip")
        batch = frame.expand(args.throughput_batch, num_frames, -1, -1, -1).contiguous()
        clip_ms = timed(lambda: model(batch), max(1, warmup // 20), max(5, runs // 50))[0]
    clips_per_s = args.throughput_batch / (clip_ms / 1000)

    fps = 1000 / with_pre[1]
    print(f"{cfg['name']} | cpu x{args.threads} threads | {warmup} warm-up, {runs} timed runs")
    print(f"per frame, model only:       mean {model_only[0]:.2f} ms, median {model_only[1]:.2f}, p95 {model_only[2]:.2f}")
    print(f"per frame, + preprocessing:  mean {with_pre[0]:.2f} ms, median {with_pre[1]:.2f}, p95 {with_pre[2]:.2f}"
          f"  ({fps:.1f} FPS; preprocessing alone {pre_only[1]:.2f} ms)")
    print(f"throughput, batch {args.throughput_batch} x {num_frames} frames: {clips_per_s:.1f} clips/s, "
          f"{clips_per_s * num_frames:.0f} frames/s")
    print(f"params {params_m:.2f} M, {macs_g:.3f} GMACs/frame")
    print(f"memory: shift cache {cache:.3f} MB, peak activation {activation:.2f} MB, peak RSS {peak_mb:.0f} MB")

    if not args.no_log:
        with open(RUNS_CSV) as f:
            header = next(csv.reader(f))
        notes = (f"cpu x{args.threads}thr, {warmup}+{runs} runs, latency/fps include preprocessing, "
                 f"model_only_mean={model_only[0]:.2f}ms, mean={with_pre[0]:.2f}ms, p95={with_pre[2]:.2f}ms, "
                 f"preproc={pre_only[1]:.2f}ms, b{args.throughput_batch}_clips_per_s={clips_per_s:.1f}, "
                 f"cache={cache:.3f}MB, peak_act={activation:.2f}MB")
        row = {
            "date": datetime.date.today().isoformat(), "config": cfg["name"], "git_commit": git_commit(),
            "split": "bench", "num_frames": num_frames, "shift": cfg["model"]["shift"],
            "shift_div": cfg["model"]["shift_div"], "median_latency_ms": f"{with_pre[1]:.3f}", "fps": f"{fps:.1f}",
            "peak_mem_mb": f"{peak_mb:.0f}", "params_m": f"{params_m:.3f}", "macs_g": f"{macs_g:.4f}",
            "notes": "; ".join(x for x in [notes, args.notes] if x),
        }
        with open(RUNS_CSV, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=header, restval="").writerow(row)
        print("appended to", RUNS_CSV)


if __name__ == "__main__":
    main()
