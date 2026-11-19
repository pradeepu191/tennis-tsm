"""Clip mode and stream mode must compute the same thing. Run: python -m pytest tests/"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.temporal_shift import CausalShift, causal_shift, set_mode  # noqa: E402


def test_shift_is_causal():
    t, c = 8, 16
    x = torch.randn(t, c, 4, 4)
    out = causal_shift(x, num_frames=t, shift_div=8)
    fold = c // 8
    assert torch.equal(out[0, :fold], torch.zeros_like(out[0, :fold]))
    assert torch.equal(out[1:, :fold], x[:-1, :fold])
    assert torch.equal(out[:, fold:], x[:, fold:])
    # changing a future frame must not change earlier outputs
    x2 = x.clone()
    x2[5] += 1
    out2 = causal_shift(x2, num_frames=t, shift_div=8)
    assert torch.equal(out[:5], out2[:5])


def test_clip_matches_stream():
    t, c = 8, 16
    layer = CausalShift(torch.nn.Conv2d(c, c, 3, padding=1), num_frames=t).eval()
    x = torch.randn(t, c, 4, 4)
    with torch.no_grad():
        clip_out = layer(x)
        set_mode(layer, "stream")
        stream_out = torch.cat([layer(x[i : i + 1]) for i in range(t)])
    assert torch.allclose(clip_out, stream_out, atol=1e-6)
