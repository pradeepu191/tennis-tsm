"""External benchmark checks: inventory, portrait framing, and causal cutoffs."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.prepare_external import collect_clips, prepare
from eval.external import stream_predictions, evaluate_checkpoint, verify_dataset, core_config


def test_full_precision_default():
    from eval.external import configure_precision
    previous = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    try:
        configure_precision()
        assert not torch.backends.cudnn.allow_tf32
        assert not torch.backends.cuda.matmul.allow_tf32
        configure_precision(True)
        assert torch.backends.cudnn.allow_tf32
        assert torch.backends.cuda.matmul.allow_tf32
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = previous


def test_inventory_uses_remaining_files(tmp_path):
    rows = []
    for label in ["forehand", "backhand", "serve", "volley", "smash"]:
        name = f"{label}.mp4"
        (tmp_path / name).touch()
        rows.append({"clip_id": label, "clip_filename": name, "class_label": label})
    rows.append({"clip_id": "deleted", "clip_filename": "deleted.mp4", "class_label": "forehand"})
    (tmp_path / "project_manifest.json").write_text(json.dumps(rows))
    selected, removed = collect_clips(tmp_path, 1)
    assert len(selected) == 5
    assert removed == ["deleted"]
    with pytest.raises(ValueError, match="class counts"):
        collect_clips(tmp_path, 5)


def test_inventory_rejects_duplicate_ids(tmp_path):
    (tmp_path / "a.mp4").touch()
    row = {"clip_id": "same", "clip_filename": "a.mp4", "class_label": "forehand"}
    (tmp_path / "project_manifest.json").write_text(json.dumps([row, row]))
    with pytest.raises(ValueError, match="duplicate"):
        collect_clips(tmp_path, 1)


def test_stream_never_reads_future_frame():
    logits = torch.tensor([[[0., 4.], [5., 0.]]])
    # With two uniformly sampled frames, first sample is at index 25 of 100.
    pred, used = stream_predictions(logits, [100], 0.25)
    assert pred.tolist() == [-1] and used == [0]
    pred, used = stream_predictions(logits, [100], 0.26)
    assert pred.tolist() == [1] and used == [1]
    pred, used = stream_predictions(logits, [100], 1.)
    assert pred.tolist() == [0] and used == [2]


def test_portrait_preparation_and_checkpoint_pipeline(tmp_path, monkeypatch):
    """Real ffmpeg -> loader -> model -> metrics, with synthetic weights only."""
    import subprocess
    from models import build_model

    source = tmp_path / "source"
    source.mkdir()
    rows = []
    for label in ["forehand", "backhand", "serve", "volley", "smash"]:
        path = source / f"{label}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "color=c=red:s=48x96:r=10:d=1", "-c:v", "libx264", str(path)], check=True)
        rows.append({"clip_id": label, "clip_filename": path.name, "class_label": label})
    (source / "project_manifest.json").write_text(json.dumps(rows))
    prepared = tmp_path / "prepared"
    report = prepare(source, prepared, per_class=1, size=64)
    assert report["num_clips"] == 5
    frame = np.asarray(Image.open(prepared / "frames/forehand/000001.jpg"))
    assert frame.shape == (64, 64, 3)
    assert frame[:, :12].max() < 10
    assert frame[:, 24:40, 0].min() > 230
    cfg = {"name": "synthetic", "seed": 0,
           "data": {"num_frames": 2, "resolution": 32},
           "train": {"num_workers": 0, "batch_size": 2, "hflip": True},
           "model": {"backbone": "mobilenet_v3_small", "pretrained": "none",
                     "shift": "causal", "shift_div": 8, "num_classes": 5}}
    ckpt = tmp_path / "synthetic.pt"
    torch.save({"cfg": cfg, "model": build_model(cfg).state_dict(), "epoch": 0,
                "commit": "synthetic-test-only"}, ckpt)
    evaluated = evaluate_checkpoint(ckpt, prepared, torch.device("cpu"))
    result, predictions, prefix, evaluated_cfg = evaluated
    assert result["num_clips"] == len(predictions) == 5
    assert sum(map(sum, result["confusion"])) == 5
    assert len(prefix) == 40
    assert prefix[0]["coverage"] == 0
    assert prefix[19]["accuracy"] == result["accuracy"]
    assert prefix[-1]["accuracy"] == result["accuracy"]
    with pytest.raises(FileExistsError):
        prepare(source, prepared, per_class=1, size=64)
    # Exercise output writing, plotting, and CLI status without logging synthetic metrics.
    import eval.external as external
    logged = []
    monkeypatch.setattr(external, "append_run", lambda *args: logged.append(args))
    monkeypatch.setattr(external, "evaluate_checkpoint", lambda *args: evaluated)
    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["external.py", "--data-root", str(prepared),
                                     "--checkpoints", str(ckpt), "--out", str(out), "--device", "cpu"])
    external.main()
    assert len(logged) == 1
    assert (out / "comparison.png").is_file()
    assert len(list(out.glob("*/confusion.png"))) == 1
    status = json.loads((out / "evaluation_status.json").read_text())
    assert not status["complete_core_comparison"]
    (prepared / "frames/forehand/000001.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verify_dataset(prepared)


def test_old_v3_name_does_not_imply_flip():
    cfg = {"data": {"num_frames": 8, "resolution": 224}, "train": {"hflip": False},
           "model": {"backbone": "mobilenet_v3_small", "shift": "causal", "shift_div": 8}}
    assert core_config(cfg) is None
    cfg["train"]["hflip"] = True
    assert core_config(cfg) == "mbv3s_tsm"
