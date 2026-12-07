"""The presentation must not select by predictions or reveal future outputs."""
import hashlib

import pytest

from demo import create_comparison
from demo.create_comparison import render, select_clips, visible_step


def test_selection_is_fixed_and_balanced():
    manifest = [dict(class_label=label, clip_id=f"{label}_{i:02d}")
                for label in ["forehand", "backhand", "serve", "volley", "smash"] for i in [3, 2, 1]]
    chosen = select_clips(manifest, 2)
    assert len(chosen) == 10
    assert [r["clip_id"] for r in chosen[:2]] == ["forehand_01", "forehand_02"]


def test_no_prediction_before_first_sample_and_no_future_logits():
    indices = [6, 18, 30, 42]
    assert visible_step(indices, 5) is None
    assert visible_step(indices, 6) == 0
    assert visible_step(indices, 29) == 1
    assert visible_step(indices, 42) == 3


def test_render_rejects_output_that_is_source_before_writing(tmp_path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"original")
    records = {"clip": {"metadata": {"clip_filename": "clip.mp4",
                                    "source_sha256": hashlib.sha256(b"original").hexdigest()}}}
    with pytest.raises(ValueError, match="source"):
        render(records, tmp_path, source)
    assert source.read_bytes() == b"original"


def test_failed_encoding_preserves_previous_output(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "demo.mp4"
    output.write_bytes(b"previous successful demo")
    records = {"clip": {"metadata": {"clip_filename": source.name,
                                    "source_sha256": hashlib.sha256(b"source").hexdigest()}}}

    def fail(records, source_root, encoded, preview_dir):
        encoded.write_bytes(b"partial video")
        raise RuntimeError("encoding failed")

    monkeypatch.setattr(create_comparison, "encode_video", fail)
    with pytest.raises(RuntimeError, match="encoding failed"):
        render(records, tmp_path, output)
    assert output.read_bytes() == b"previous successful demo"
