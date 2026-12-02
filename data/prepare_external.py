"""Prepare local external MP4s without changing source footage or THETIS splits."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from PIL import Image, ImageDraw
import yaml

ROOT = Path(__file__).resolve().parents[1]
CLASSES = yaml.safe_load((ROOT / "data/label_map.yaml").read_text())["classes"]


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_csv(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_clips(source, per_class):
    """Reconcile the original manifest with files remaining after manual deletions."""
    source = Path(source).resolve()
    rows = json.loads((source / "project_manifest.json").read_text())
    selected, removed, ids, paths = [], [], set(), set()
    for row in rows:
        clip_id = row["clip_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", clip_id):
            raise ValueError(f"unsafe clip ID: {clip_id}")
        if clip_id in ids:
            raise ValueError(f"duplicate clip ID: {clip_id}")
        ids.add(clip_id)
        path = (source / row["clip_filename"]).resolve()
        if not path.is_relative_to(source):
            raise ValueError(f"clip path outside source: {path}")
        if not path.is_file():
            removed.append(clip_id)
            continue
        if path in paths:
            raise ValueError(f"duplicate video: {path}")
        paths.add(path)
        if row["class_label"] not in CLASSES:
            raise ValueError(f"unknown class: {row['class_label']}")
        selected.append({**row, "class_id": CLASSES.index(row["class_label"])})
    counts = Counter(row["class_label"] for row in selected)
    if counts != {label: per_class for label in CLASSES}:
        raise ValueError(f"expected {per_class} per class; class counts: {dict(counts)}")
    # Refuse to silently omit newly added, unlabelled MP4s.
    unlisted = {p.resolve() for p in source.rglob("*.mp4")} - paths
    if unlisted:
        raise ValueError(f"MP4s absent from manifest: {sorted(map(str, unlisted))}")
    selected.sort(key=lambda r: (r["class_id"], r["clip_id"]))
    return selected, removed


def extract_clip(source, target, size):
    """Fit the entire image inside a square; never crop or mirror the source."""
    target.mkdir(parents=True)
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,nb_read_frames,avg_frame_rate",
        "-of", "json", str(source)], check=True, capture_output=True, text=True)
    info = json.loads(probe.stdout)["streams"][0]
    transform = (f"scale={size}:{size}:force_original_aspect_ratio=decrease,"
                 f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1")
    subprocess.run([
        "ffmpeg", "-v", "error", "-xerror", "-i", str(source), "-map", "0:v:0",
        "-vf", transform, "-fps_mode", "passthrough", "-q:v", "2",
        str(target / "%06d.jpg")], check=True)
    frames = sorted(target.glob("*.jpg"))
    if not frames or len(frames) != int(info["nb_read_frames"]):
        raise ValueError(f"incomplete frame extraction: {source}")
    for frame in frames:
        with Image.open(frame) as image:
            image.load()
            if image.size != (size, size):
                raise ValueError(f"wrong frame dimensions: {frame}")
    return len(frames), info


def contact_sheet(root, rows):
    tile_w, tile_h = 288, 116
    sheet = Image.new("RGB", (tile_w * 5, tile_h * ((len(rows) + 4) // 5)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        x, y = (i % 5) * tile_w, (i // 5) * tile_h
        count = row["num_frames"]
        draw.text((x + 4, y + 2), row["clip_id"], fill="black")
        for j, k in enumerate([1, (count + 1) // 2, count]):
            with Image.open(root / "frames" / row["clip_id"] / f"{k:06d}.jpg") as image:
                sheet.paste(image.resize((96, 96)), (x + j * 96, y + 20))
    sheet.save(root / "contact_sheet.jpg", quality=92)


def prepare(source, out, per_class=5, size=256):
    source, out = Path(source).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"Prepared dataset already exists: {out}. Choose a new output directory.")
    if per_class < 1 or size < 32 or size % 2:
        raise ValueError("per-class must be positive; size must be even and at least 32")
    clips, removed = collect_clips(source, per_class)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".external-", dir=out.parent) as temporary:
        stage = Path(temporary) / "prepared"
        stage.mkdir()
        index, selected, frame_hashes = [], [], {}
        for row in clips:
            path = source / row["clip_filename"]
            count, info = extract_clip(path, stage / "frames" / row["clip_id"], size)
            index.append({"clip_id": row["clip_id"], "subject": 1001, "skill": "external",
                          "fine_label": "unspecified", "label": row["class_label"],
                          "repeat": 0, "num_frames": count})
            selected.append({**row, "num_frames": count, "source_sha256": sha256(path),
                             "source_video_info": info})
            for frame in sorted((stage / "frames" / row["clip_id"]).glob("*.jpg")):
                frame_hashes[str(frame.relative_to(stage))] = sha256(frame)
            print(f"Prepared {row['clip_id']}: {count} frames", flush=True)
        write_csv(stage / "frames/index.csv", index)
        (stage / "splits.json").write_text(json.dumps({"external": [1001]}, indent=2) + "\n")
        (stage / "label_map.yaml").write_text(yaml.safe_dump({"classes": CLASSES}))
        (stage / "manifest.json").write_text(json.dumps(selected, indent=2) + "\n")
        write_csv(stage / "manifest.csv", [{k: v for k, v in row.items() if k != "source_video_info"}
                                           for row in selected])
        contact_sheet(stage, index)
        report = {"num_clips": len(clips), "class_counts": dict(Counter(r["class_label"] for r in clips)),
                  "classes": CLASSES, "excluded_missing_clips": removed,
                  "total_frames": sum(row["num_frames"] for row in index),
                  "source_root": str(source), "subject": 1001,
                  "preprocessing": {"size": size, "spatial": "aspect-preserving fit; black square padding",
                                    "mirrored": False, "temporal": "all decoded frames; no FPS conversion"},
                  "files_sha256": {name: sha256(stage / name) for name in
                                   ["frames/index.csv", "splits.json", "label_map.yaml", "manifest.json"]},
                  "frame_sha256": frame_hashes}
        (stage / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "recordings/external_tennis")
    parser.add_argument("--out", type=Path, default=ROOT / "recordings/external_tennis/prepared_25")
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()
    report = prepare(args.source, args.out, args.per_class, args.size)
    print(f"Verified {report['num_clips']} clips / {report['total_frames']} frames in {args.out}")
    print("Excluded deleted clips:", report["excluded_missing_clips"])


if __name__ == "__main__":
    main()
