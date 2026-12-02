"""Exercise the actual video path with synthetic weights, without claiming accuracy."""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from config import load_config
from models import build_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def demo_inputs(tmp_path):
    cfg = load_config(ROOT / "configs/mbv2_tsm.yaml")
    cfg["model"]["pretrained"] = "none"
    cfg["data"]["resolution"] = 32
    cfg["data"]["num_frames"] = 2
    ckpt = tmp_path / "synthetic.pt"
    torch.save(dict(model=build_model(cfg).state_dict(), cfg=cfg,
                    classes=["forehand", "backhand", "serve", "volley", "smash"]), ckpt)
    video = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    return ckpt, video


def run_demo(*args):
    return subprocess.run([sys.executable, "demo/run_video.py", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=60,
                          env={**os.environ, "OMP_NUM_THREADS": "1"})


def test_demo_preflight_runs_inference_without_output(demo_inputs):
    ckpt, video = demo_inputs
    result = run_demo("--ckpt", ckpt, "--video", video, "--check-only")
    assert result.returncode == 0, result.stderr
    assert "Preflight passed" in result.stdout
    assert not video.with_name("input_tsm.mp4").exists()


def test_demo_writes_readable_annotation_and_timeline(demo_inputs, tmp_path):
    ckpt, video = demo_inputs
    output = tmp_path / "annotated.mp4"
    result = run_demo("--ckpt", ckpt, "--video", video, "--out", output, "--stride-sec", "0.1")
    assert result.returncode == 0, result.stderr
    cap = cv2.VideoCapture(str(output))
    ok, _ = cap.read()
    cap.release()
    assert ok
    assert len(output.with_name("annotated_timeline.csv").read_text().splitlines()) == 5


def test_missing_checkpoint_has_actionable_error(tmp_path):
    result = run_demo("--ckpt", tmp_path / "missing.pt", "--video", tmp_path / "clip.mp4", "--check-only")
    assert result.returncode != 0
    assert "trained checkpoint" in result.stderr
