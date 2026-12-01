"""Streaming inference benchmark: per-frame latency, FPS, peak memory, params, MACs.

Measures stream mode (one frame in, one prediction out, feature caches updated), which is
what the proposal reports. Latency includes preprocessing when bench.include_preprocessing is set.
"""
import argparse
import os
import sys
import time

import psutil
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import load_config  # noqa: E402
from models import build_model  # noqa: E402
from models.temporal_shift import set_mode  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["model"]["pretrained"] = "none"  # weights do not affect timing
    bench = cfg["bench"]
    torch.set_num_threads(args.threads)

    model = build_model(cfg).eval()
    set_mode(model, "stream")
    res = cfg["data"]["resolution"]
    frame = torch.randn(1, 1, 3, res, res)  # (N=1, T=1, C, H, W)

    process = psutil.Process()
    times = []
    with torch.no_grad():
        for i in range(bench["warmup_frames"] + bench["timed_frames"]):
            start = time.perf_counter()
            # TODO (Denley, days 7-12): add real preprocessing (decode, resize, normalize) inside the timer
            model(frame)
            if i >= bench["warmup_frames"]:
                times.append(time.perf_counter() - start)

    times.sort()
    median_ms = 1000 * times[len(times) // 2]
    p95_ms = 1000 * times[int(0.95 * len(times))]
    print(f"{cfg['name']}: median {median_ms:.2f} ms, p95 {p95_ms:.2f} ms, {1000 / median_ms:.1f} FPS")
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M, RSS {process.memory_info().rss / 2**20:.0f} MB")
    # TODO: MACs via thop, peak (not current) memory, append to results/runs.csv


if __name__ == "__main__":
    main()
