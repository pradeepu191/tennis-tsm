"""Clip dataset over extracted frames, filtered by the committed subject split."""
import csv
import json
import os

import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset


def sample_indices(num_available, num_frames, prefix_fraction=1.0):
    """Uniformly sample `num_frames` indices from the first `prefix_fraction` of a clip.

    prefix_fraction < 1 is the early-recognition setting: frames past the cutoff are never seen.
    Indices are 0-based and in temporal order.
    """
    usable = max(1, int(num_available * prefix_fraction))
    indices = []
    for i in range(num_frames):
        # center of the i-th of num_frames equal segments
        indices.append(min(usable - 1, int((i + 0.5) * usable / num_frames)))
    return indices


class StrokeClips(Dataset):
    def __init__(self, cfg, split, transform, prefix_fraction=1.0):
        data_cfg = cfg["data"]
        self.root = data_cfg["frames_root"]
        self.num_frames = data_cfg["num_frames"]
        self.transform = transform
        self.prefix_fraction = prefix_fraction

        with open(data_cfg["splits"]) as f:
            subjects = set(json.load(f)[split])
        with open(data_cfg["label_map"]) as f:
            self.classes = yaml.safe_load(f)["classes"]

        self.clips = []
        with open(os.path.join(self.root, "index.csv")) as f:
            for row in csv.DictReader(f):
                if int(row["subject"]) in subjects:
                    self.clips.append((row["clip_id"], self.classes.index(row["label"]), int(row["num_frames"])))

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        clip_id, label, available = self.clips[i]
        frames = []
        for idx in sample_indices(available, self.num_frames, self.prefix_fraction):
            image = Image.open(os.path.join(self.root, clip_id, f"{idx + 1:06d}.jpg")).convert("RGB")
            frames.append(self.transform(image))
        # (T, C, H, W)
        # TODO: spatial augmentation must use the same crop/flip for every frame in a clip.
        # TODO: horizontal flip swaps handedness. Decide whether it is label-preserving here.
        return torch.stack(frames), label
