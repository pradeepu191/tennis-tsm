"""Decode each THETIS RGB video to JPEG frames and write an index of clips.

Input:  <src>/VIDEO_RGB/<fine_label>/p{subject}_{token}_s{repeat}.avi
Output: <out>/<clip_id>/000001.jpg ...
        <out>/index.csv with columns clip_id, subject, skill, fine_label, label, repeat, num_frames

Usage: python data/extract_frames.py --src ~/data/thetis --out ~/data/thetis_frames
"""
import argparse
import csv
import os
import re
from multiprocessing import Pool

import cv2
import yaml

CLIP_NAME = re.compile(r"^p(\d+)_([A-Za-z0-9]+)_s(\d+)\.avi$")
LAST_BEGINNER = 31  # THETIS README: p1-p31 beginners, p32-p55 experts


def parse_clip_name(filename):
    """Return (subject_id, token, repeat) for a THETIS RGB file name such as p12_foreflat_s2.avi."""
    match = CLIP_NAME.match(filename)
    if match is None:
        raise ValueError(f"unexpected THETIS file name: {filename}")
    return int(match.group(1)), match.group(2), int(match.group(3))


def extract(job):
    video_path, out_dir, short_side = job
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        scale = short_side / min(h, w)
        frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        count += 1
        cv2.imwrite(os.path.join(out_dir, f"{count:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cap.release()
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="directory containing VIDEO_RGB/")
    parser.add_argument("--out", required=True)
    parser.add_argument("--short-side", type=int, default=256)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--label-map", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "label_map.yaml"))
    args = parser.parse_args()
    src = os.path.join(os.path.expanduser(args.src), "VIDEO_RGB")
    out = os.path.expanduser(args.out)

    with open(args.label_map) as f:
        spec = yaml.safe_load(f)
    label_map, tokens = spec["map"], spec["token"]

    jobs, rows = [], []
    for fine_label in sorted(os.listdir(src)):
        folder = os.path.join(src, fine_label)
        if not os.path.isdir(folder):
            continue
        if fine_label not in label_map:
            raise ValueError(f"folder {fine_label} is not in label_map.yaml")
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith(".avi"):
                continue
            subject, token, repeat = parse_clip_name(name)
            # the folder is the label of record, the file name token must agree with it
            if token != tokens[fine_label]:
                raise ValueError(f"{fine_label}/{name}: token {token} does not match folder")
            clip_id = os.path.splitext(name)[0]
            skill = "beginner" if subject <= LAST_BEGINNER else "expert"
            jobs.append((os.path.join(folder, name), os.path.join(out, clip_id), args.short_side))
            rows.append([clip_id, subject, skill, fine_label, label_map[fine_label], repeat])

    os.makedirs(out, exist_ok=True)
    with Pool(args.workers) as pool:
        counts = pool.map(extract, jobs, chunksize=8)

    empty = []
    with open(os.path.join(out, "index.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "subject", "skill", "fine_label", "label", "repeat", "num_frames"])
        for row, count in zip(rows, counts):
            if count == 0:
                empty.append(row[0])
                continue
            writer.writerow(row + [count])

    subjects = set(row[1] for row in rows)
    print(f"{len(rows) - len(empty)} clips indexed, {len(subjects)} subjects, "
          f"frames per clip min {min(counts)} / max {max(counts)}")
    if empty:
        print(f"WARNING: {len(empty)} videos decoded to zero frames and were skipped: {empty[:10]}")


if __name__ == "__main__":
    main()
