"""Clip dataset over extracted frames, filtered by the committed subject split."""
import csv
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import Dataset

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prefix_cutoff(num_available, prefix_fraction=1.0, onset=0):
    """Number of leading frames observed at `prefix_fraction`.

    With onset=0 this is `prefix_fraction` of the whole clip. With a swing onset (data/onset.py)
    the fraction is measured over [onset, end), so 25% means a quarter of the stroke, not a
    quarter of the clip including the setup before it. The setup frames stay visible.
    """
    return max(1, onset + int((num_available - onset) * prefix_fraction))


def sample_indices(num_available, num_frames, prefix_fraction=1.0, onset=0):
    """Uniformly sample `num_frames` indices from the first `prefix_fraction` of a clip.

    Frame i is the center of the i-th of `num_frames` equal segments, so the result is
    deterministic. prefix_fraction < 1 is the "resample" early-recognition setting: frames
    past the cutoff are never seen. Indices are 0-based and in temporal order.
    """
    usable = prefix_cutoff(num_available, prefix_fraction, onset)
    indices = []
    for i in range(num_frames):
        indices.append(min(usable - 1, int((i + 0.5) * usable / num_frames)))
    return indices


def crop_and_resize(frames, train, resolution, hflip):
    """Apply ONE spatial transform to every frame of a clip.

    frames: (T, 3, H, W) float in [0, 1]. Using the same crop for all frames keeps the motion
    intact, which per-frame random crops would destroy.
    Eval: center square crop of the full height. Train: random square crop of 75-100% of it.
    """
    _, _, h, w = frames.shape
    if train:
        side = int(h * random.uniform(0.75, 1.0))
        top = random.randint(0, h - side)
        left = random.randint(0, w - side)
    else:
        side = h
        top = 0
        left = (w - side) // 2
    frames = frames[:, :, top : top + side, left : left + side]
    frames = F.interpolate(frames, size=(resolution, resolution), mode="bilinear", antialias=True, align_corners=False)
    if train and hflip and random.random() < 0.5:
        frames = frames.flip(-1)
    return (frames - MEAN) / STD


def preprocess_frame(raw_bgr, resolution):
    """One raw camera frame (H, W, 3) uint8 BGR -> model input (1, 1, 3, res, res), same as eval."""
    frame = torch.from_numpy(np.ascontiguousarray(raw_bgr[:, :, ::-1])).permute(2, 0, 1).float().div_(255.0)
    return crop_and_resize(frame.unsqueeze(0), train=False, resolution=resolution, hflip=False).unsqueeze(0)


class StrokeClips(Dataset):
    def __init__(self, cfg, split, train=False, prefix_fraction=1.0, onsets=None):
        data_cfg = cfg["data"]
        self.root = os.path.expanduser(data_cfg["frames_root"])
        self.num_frames = data_cfg["num_frames"]
        self.resolution = data_cfg["resolution"]
        self.train = train
        self.hflip = cfg["train"].get("hflip", False)
        self.prefix_fraction = prefix_fraction
        self.onsets = onsets or {}  # clip_id -> swing onset frame (0-based); missing means 0

        with open(data_cfg["splits"]) as f:
            subjects = set(json.load(f)[split])
        with open(data_cfg["label_map"]) as f:
            self.classes = yaml.safe_load(f)["classes"]

        self.clips = []
        self.meta = []
        with open(os.path.join(self.root, "index.csv")) as f:
            for row in csv.DictReader(f):
                if int(row["subject"]) in subjects:
                    self.clips.append((row["clip_id"], self.classes.index(row["label"]), int(row["num_frames"])))
                    self.meta.append(row)
        if len(self.clips) == 0:
            raise RuntimeError(f"no clips for split '{split}' under {self.root}")

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        clip_id, label, available = self.clips[i]
        frames = []
        for idx in sample_indices(available, self.num_frames, self.prefix_fraction, self.onsets.get(clip_id, 0)):
            image = Image.open(os.path.join(self.root, clip_id, f"{idx + 1:06d}.jpg")).convert("RGB")
            frames.append(torch.from_numpy(np.asarray(image).copy()))
        clip = torch.stack(frames).permute(0, 3, 1, 2).float() / 255.0  # (T, 3, H, W)
        return crop_and_resize(clip, self.train, self.resolution, self.hflip), label
