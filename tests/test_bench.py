"""Benchmark memory helpers, checked against the official online TSM demo.
Run: python -m pytest tests/"""
import importlib.util
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import build_model  # noqa: E402
from models.temporal_shift import CausalShift, set_mode  # noqa: E402

spec = importlib.util.spec_from_file_location("latency", os.path.join(ROOT, "bench", "latency.py"))
latency = importlib.util.module_from_spec(spec)
spec.loader.exec_module(latency)


def mbv2(shift):
    cfg = {"data": {"num_frames": 8},
           "model": {"backbone": "mobilenet_v2", "pretrained": "none", "shift": shift, "shift_div": 8, "num_classes": 5}}
    return build_model(cfg).eval()


def test_cache_matches_official_online_demo():
    # online_demo/main.py allocates exactly these 10 shift buffers for MobileNetV2 at 224x224
    official = [(1, 3, 56, 56), (1, 4, 28, 28), (1, 4, 28, 28), (1, 8, 14, 14), (1, 8, 14, 14), (1, 8, 14, 14),
                (1, 12, 14, 14), (1, 12, 14, 14), (1, 20, 7, 7), (1, 20, 7, 7)]
    model = mbv2("causal")
    set_mode(model, "stream")
    with torch.no_grad():
        model(torch.zeros(1, 1, 3, 224, 224))
    caches = [tuple(m.cache.shape) for m in model.modules() if isinstance(m, CausalShift)]
    assert caches == official
    assert abs(latency.cache_mb(model) - sum(torch.Size(s).numel() for s in official) * 4 / 2**20) < 1e-9


def test_no_shift_has_no_cache_and_same_activation_peak():
    frame = torch.zeros(1, 1, 3, 224, 224)
    plain, shifted = mbv2("none"), mbv2("causal")
    set_mode(shifted, "stream")
    assert latency.cache_mb(plain) == 0
    # first layers (stem conv at 112x112 with 32 channels) dominate; the shift adds no activation
    peak = latency.peak_activation_mb(plain, frame)
    assert abs(peak - latency.peak_activation_mb(shifted, frame)) < 1e-9
    assert peak >= (3 * 224 * 224 + 32 * 112 * 112) * 4 / 2**20
