"""Early-recognition helpers: per-frame loss, onset-aligned prefixes, onset heuristic, earliness.
Run: python -m pytest tests/"""
import importlib.util
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data.dataset import prefix_cutoff, sample_indices  # noqa: E402
from data.onset import onset_from_motion  # noqa: E402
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


def test_prefix_cutoff_without_onset_is_unchanged():
    for n in [41, 82, 90]:
        for f in [0.25, 0.5, 0.75, 1.0]:
            assert prefix_cutoff(n, f) == max(1, int(n * f))
    assert sample_indices(80, 8, 0.5) == sample_indices(80, 8, 0.5, onset=0)


def test_prefix_cutoff_with_onset():
    assert prefix_cutoff(80, 0.0, onset=40) == 40     # nothing of the stroke seen yet
    assert prefix_cutoff(80, 0.5, onset=40) == 60     # half of the stroke
    assert prefix_cutoff(80, 1.0, onset=40) == 80
    assert max(sample_indices(80, 8, 0.5, onset=40)) < 60


def test_onset_finds_start_of_motion_burst():
    motion = np.r_[np.full(30, 1.0), np.linspace(1, 20, 10), np.full(10, 20.0), np.full(20, 1.0)]
    onset = onset_from_motion(motion)
    assert 28 <= onset <= 36


def test_stream_frames_used_and_earliness():
    class FakeDataset:
        num_frames = 8
        clips = [("a", 0, 80), ("b", 1, 80)]
    used_full = prefix.stream_frames_used(FakeDataset, 1.0, None)
    assert used_full == [8, 8]
    used_half = prefix.stream_frames_used(FakeDataset, 0.5, {"a": 40})
    assert used_half[0] > prefix.stream_frames_used(FakeDataset, 0.5, None)[0]  # onset shifts the cutoff later
    assert prefix.earliness([0.2, 0.5, 0.8, 0.9], 0.9, 0.9) == 0.2  # 4th grid point
    assert prefix.earliness([0.1, 0.2], 0.9, 0.9) is None
