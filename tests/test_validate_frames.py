import csv

import pytest

from scripts.validate_frames import validate_frames


def make_frames(root):
    folder = root / "p1_foreflat_s1"
    folder.mkdir()
    (folder / "000001.jpg").write_bytes(b"frame")
    (folder / "000002.jpg").write_bytes(b"frame")
    with (root / "index.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["clip_id", "subject", "label", "num_frames"])
        writer.writeheader()
        writer.writerow(dict(clip_id=folder.name, subject=1, label="forehand", num_frames=2))
    return folder


def test_valid_frames(tmp_path):
    make_frames(tmp_path)
    assert validate_frames(tmp_path, expected_clips=1) == 1


def test_partial_index_rejected(tmp_path):
    make_frames(tmp_path)
    with pytest.raises(ValueError, match="Expected 1980"):
        validate_frames(tmp_path)


def test_missing_frame_rejected(tmp_path):
    folder = make_frames(tmp_path)
    (folder / "000002.jpg").unlink()
    with pytest.raises(ValueError, match="frames"):
        validate_frames(tmp_path, expected_clips=1)


def test_duplicate_clip_rejected(tmp_path):
    make_frames(tmp_path)
    with (tmp_path / "index.csv").open("a") as handle:
        handle.write("p1_foreflat_s1,1,forehand,2\n")
    with pytest.raises(ValueError, match="Duplicate"):
        validate_frames(tmp_path, expected_clips=2)


@pytest.mark.parametrize("old,new,message", [("forehand", "unknown", "Invalid class"),
                                            ("p1_foreflat_s1,1", "p1_foreflat_s1,2", "Invalid clip/subject")])
def test_invalid_metadata_rejected(tmp_path, old, new, message):
    make_frames(tmp_path)
    index = tmp_path / "index.csv"
    index.write_text(index.read_text().replace(old, new))
    with pytest.raises(ValueError, match=message):
        validate_frames(tmp_path, expected_clips=1)
