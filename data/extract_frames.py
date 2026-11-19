"""Decode each THETIS video to JPEG frames and write an index of clips.

Output:
  <out>/<clip_id>/000001.jpg ...
  <out>/index.csv with columns: clip_id, subject, fine_label, label, num_frames
"""
import argparse
import csv
import os

import cv2
import yaml


def parse_clip_name(filename):
    """Return (subject_id, fine_label) for a THETIS video file name.

    TODO(day 1): implement against the real naming scheme. The subject ID parsed here
    is what the subject-disjoint split keys on, so get it right before any training.
    """
    raise NotImplementedError


def extract(video_path, out_dir, short_side=256):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        scale = short_side / min(h, w)
        frame = cv2.resize(frame, (round(w * scale), round(h * scale)))
        count += 1
        cv2.imwrite(os.path.join(out_dir, f"{count:06d}.jpg"), frame)
    cap.release()
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label-map", default=os.path.join(os.path.dirname(__file__), "label_map.yaml"))
    args = parser.parse_args()

    with open(args.label_map) as f:
        label_map = yaml.safe_load(f)["map"]

    rows = []
    for root, _, files in os.walk(args.src):
        for name in sorted(files):
            if not name.lower().endswith((".avi", ".mp4")):
                continue
            subject, fine_label = parse_clip_name(name)
            clip_id = os.path.splitext(name)[0]
            num_frames = extract(os.path.join(root, name), os.path.join(args.out, clip_id))
            rows.append([clip_id, subject, fine_label, label_map[fine_label], num_frames])

    with open(os.path.join(args.out, "index.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "subject", "fine_label", "label", "num_frames"])
        writer.writerows(rows)
    print(f"{len(rows)} clips indexed")


if __name__ == "__main__":
    main()
