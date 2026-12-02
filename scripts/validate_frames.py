"""Reject incomplete THETIS frame extraction before training."""
import argparse
import csv
import re
from pathlib import Path


def validate_frames(root, expected_clips=1980):
    """Check the index, subject/label fields and complete numbered frame files."""
    with (root / "index.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != expected_clips:
        raise ValueError(f"Expected {expected_clips} clips; found {len(rows)}. Re-run frame extraction.")
    seen, subjects = set(), set()
    for row in rows:
        clip = row["clip_id"]
        if clip in seen:
            raise ValueError(f"Duplicate clip in index: {clip}")
        seen.add(clip)
        match = re.fullmatch(r"p(\d+)_[A-Za-z0-9]+_s\d+", clip)
        if match is None or int(match.group(1)) != int(row["subject"]):
            raise ValueError(f"Invalid clip/subject: {clip}")
        subjects.add(int(row["subject"]))
        if row["label"] not in {"forehand", "backhand", "serve", "volley", "smash"}:
            raise ValueError(f"Invalid class in {clip}: {row['label']}")
        count = int(row["num_frames"])
        frames = sorted((root / clip).glob("*.jpg"))
        expected = [f"{i:06d}.jpg" for i in range(1, count + 1)]
        if count <= 0 or [p.name for p in frames] != expected or any(p.stat().st_size == 0 for p in frames):
            raise ValueError(f"Incomplete frames for {clip}; re-run frame extraction.")
    if expected_clips == 1980 and subjects != set(range(1, 56)):
        raise ValueError("Expected THETIS subjects 1–55")
    print(f"Validated {len(rows)} clips and their numbered, nonempty frame files.")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-root", type=Path, required=True)
    args = parser.parse_args()
    validate_frames(args.frames_root.expanduser())


if __name__ == "__main__":
    main()
