"""Whole-model checks: causality and clip/stream equivalence. Run: python -m pytest tests/"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset import sample_indices  # noqa: E402
from models import build_model  # noqa: E402
from models.temporal_shift import CausalShift, set_mode  # noqa: E402


def make(backbone, shift, num_frames=8):
    cfg = {
        "data": {"num_frames": num_frames},
        "model": {"backbone": backbone, "pretrained": "none", "shift": shift, "shift_div": 8, "num_classes": 5},
    }
    torch.manual_seed(0)
    model = build_model(cfg)
    # A randomly initialized net in eval mode squashes its input to near-constant logits, which
    # would make these tests pass vacuously. One train-mode pass sets the BatchNorm running
    # statistics to real activation statistics so the signal survives to the output.
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.momentum = 1.0
    model.train()
    with torch.no_grad():
        model.forward_frames(torch.randn(2, num_frames, 3, 96, 96))
    return model.eval()


@pytest.mark.parametrize("backbone", ["mobilenet_v2", "mobilenet_v3_small"])
def test_shift_layers_inserted(backbone):
    shifted = [m for m in make(backbone, "causal").modules() if isinstance(m, CausalShift)]
    plain = [m for m in make(backbone, "none").modules() if isinstance(m, CausalShift)]
    assert len(shifted) > 0 and len(plain) == 0


@pytest.mark.parametrize("backbone", ["mobilenet_v2", "mobilenet_v3_small"])
def test_model_is_causal(backbone):
    """Changing frame 5 must not change the logits of frames 0-4, and must change frame 6."""
    model = make(backbone, "causal")
    clip = torch.randn(1, 8, 3, 96, 96)
    other = clip.clone()
    other[:, 5] += 1.0
    with torch.no_grad():
        a = model.forward_frames(clip)
        b = model.forward_frames(other)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-5)
    assert (a[:, 5] - b[:, 5]).abs().max() > 1e-3
    assert (a[:, 6] - b[:, 6]).abs().max() > 1e-3


@pytest.mark.parametrize("backbone", ["mobilenet_v2", "mobilenet_v3_small"])
def test_clip_matches_stream(backbone):
    model = make(backbone, "causal")
    clip = torch.randn(1, 8, 3, 96, 96)
    with torch.no_grad():
        clip_logits = model.forward_frames(clip)[0]
        set_mode(model, "stream")
        stream_logits = torch.cat([model.forward_frames(clip[:, t : t + 1])[0] for t in range(8)])
    assert clip_logits.std() > 1e-3  # logits actually vary, so the comparison is not vacuous
    assert torch.allclose(clip_logits, stream_logits, atol=1e-4)


def test_sample_indices():
    full = sample_indices(80, 8)
    assert full == sorted(full) and len(full) == 8 and full[0] >= 0 and full[-1] < 80
    half = sample_indices(80, 8, prefix_fraction=0.5)
    assert max(half) < 40


def test_handedness_canonicalization(tmp_path):
    """Left-handed subjects come out mirrored, right-handed ones unchanged, unlabeled ones raise."""
    import csv
    import json

    import numpy as np
    from PIL import Image

    from data.dataset import StrokeClips

    frames = tmp_path / "frames"
    rows = []
    for subject in [1, 2]:
        clip_id = f"p{subject}_foreflat_s1"
        (frames / clip_id).mkdir(parents=True)
        for k in range(1, 9):
            image = np.zeros((64, 96, 3), dtype=np.uint8)
            image[:, :20] = 255  # bright stripe on the left edge
            Image.fromarray(image).save(frames / clip_id / f"{k:06d}.jpg")
        rows.append([clip_id, subject, "beginner", "forehand_flat", "forehand", 1, 8])
    with open(frames / "index.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "subject", "skill", "fine_label", "label", "repeat", "num_frames"])
        writer.writerows(rows)
    (tmp_path / "splits.json").write_text(json.dumps({"val": [1, 2]}))
    (tmp_path / "labels.yaml").write_text("classes: [forehand, backhand, serve, volley, smash]\n")
    (tmp_path / "hands.csv").write_text("subject,hand,note\n1,R,\n2,L,\n")

    cfg = {
        "data": {"frames_root": str(frames), "num_frames": 8, "resolution": 64, "splits": str(tmp_path / "splits.json"),
                 "label_map": str(tmp_path / "labels.yaml"), "handedness": str(tmp_path / "hands.csv"),
                 "canonicalize_handedness": True},
        "train": {"hflip": False},
    }
    dataset = StrokeClips(cfg, "val")
    right, _ = dataset[0]
    left, _ = dataset[1]
    assert right[0, 0, 32, 2] > right[0, 0, 32, -3]  # stripe still on the left
    assert left[0, 0, 32, 2] < left[0, 0, 32, -3]    # stripe moved to the right
    assert torch.allclose(left, right.flip(-1), atol=1e-5)

    (tmp_path / "hands.csv").write_text("subject,hand,note\n1,R,\n2,?,\n")
    with pytest.raises(ValueError):
        StrokeClips(cfg, "val")
