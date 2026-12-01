"""Early-recognition helpers: per-frame loss, prefix cutoff, earliness.
Run: python -m pytest tests/"""
import importlib.util
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data.dataset import prefix_cutoff, sample_indices  # noqa: E402
from train import clip_loss  # noqa: E402

spec = importlib.util.spec_from_file_location("prefix", os.path.join(ROOT, "eval", "prefix.py"))
prefix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prefix)


def test_clip_loss_matches_original():
    logits, labels = torch.randn(4, 8, 5), torch.randint(0, 5, (4,))
    assert torch.allclose(clip_loss(logits, labels, "clip"), F.cross_entropy(logits.mean(dim=1), labels))


def test_per_frame_loss_is_mean_over_running_predictions():
    logits, labels = torch.randn(2, 3, 5), torch.tensor([1, 4])
    expected = sum(F.cross_entropy(logits[:, : t + 1].mean(dim=1), labels) for t in range(3)) / 3
    assert torch.allclose(clip_loss(logits, labels, "per_frame"), expected, atol=1e-6)


def test_prefix_cutoff():
    for n in [41, 82, 90]:
        for f in [0.25, 0.5, 0.75, 1.0]:
            assert prefix_cutoff(n, f) == max(1, int(n * f))
    assert max(sample_indices(80, 8, 0.5)) < 40


def test_stream_frames_used_and_earliness():
    class FakeDataset:
        num_frames = 8
        clips = [("a", 0, 80), ("b", 1, 80)]
    assert prefix.stream_frames_used(FakeDataset, 1.0) == [8, 8]
    assert prefix.stream_frames_used(FakeDataset, 0.5) == [4, 4]
    assert prefix.earliness([0.2, 0.5, 0.8, 0.9], 0.9, 0.9) == 0.2  # 4th grid point
    assert prefix.earliness([0.1, 0.2], 0.9, 0.9) is None
