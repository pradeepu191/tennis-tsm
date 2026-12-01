"""Estimate when the swing starts in each THETIS clip, from frame-to-frame motion.

THETIS clips include standing still before the stroke, so "the first 25% of the clip" is mostly
setup. This finds the start of the main motion burst so eval/prefix.py --align onset can measure
prefixes over the stroke itself.

Method: share of changed pixels (noise-thresholded) between consecutive downsampled grayscale
frames in the central half of the image, smoothed; the onset is where that signal last rises
through baseline + `frac` * (peak - baseline) before its peak. A heuristic: spot-check it
(--montage) before trusting it. About 2% of clips still get an onset of 0-2 frames.

Usage: python data/onset.py --frames-root ~/data/thetis_frames            # writes onsets.csv
       python data/onset.py --frames-root ~/data/thetis_frames --montage out.jpg --clips 20
"""
import argparse
import csv
import os
from multiprocessing import Pool

import cv2
import numpy as np


def onset_from_motion(motion, frac=0.3, smooth=5):
    """motion: per-frame motion energy (len n). Returns the 0-based onset frame."""
    motion = np.asarray(motion, dtype=np.float64)
    if len(motion) < 3:
        return 0
    k = min(smooth, len(motion))
    smoothed = np.convolve(motion, np.ones(k) / k, mode="same")
    peak = int(np.argmax(smoothed))
    baseline = np.percentile(smoothed, 20)
    threshold = baseline + frac * (smoothed[peak] - baseline)
    t = peak
    while t > 0 and smoothed[t - 1] >= threshold:
        t -= 1
    return t


def motion_energy(clip_dir, pixel_threshold=15):
    """Per frame: share of pixels in the central half of the frame that changed by more than
    `pixel_threshold` gray levels since the previous frame.

    The threshold rejects sensor/compression noise, which otherwise swamps the small player.
    The central crop drops bystanders walking at the sides; THETIS players stand near the center.
    """
    names = sorted(n for n in os.listdir(clip_dir) if n.endswith(".jpg"))
    prev, energy = None, []
    for name in names:
        gray = cv2.imread(os.path.join(clip_dir, name), cv2.IMREAD_GRAYSCALE)
        gray = cv2.resize(gray, (96, 72), interpolation=cv2.INTER_AREA).astype(np.float32)
        gray = gray[:, gray.shape[1] // 4 : 3 * gray.shape[1] // 4]
        energy.append(0.0 if prev is None else float((np.abs(gray - prev) > pixel_threshold).mean()))
        prev = gray
    # Some THETIS clips start with one corrupted frame (e.g. a green frame from another scene),
    # so both differences that touch frame 0 are unreliable: copy the first clean value.
    if len(energy) > 2:
        energy[0] = energy[1] = energy[2]
    elif len(energy) > 1:
        energy[0] = energy[1]
    return energy


def _job(args):
    root, clip_id = args
    return clip_id, onset_from_motion(motion_energy(os.path.join(root, clip_id)))


def load_onsets(frames_root):
    """clip_id -> onset frame, from <frames_root>/onsets.csv."""
    path = os.path.join(os.path.expanduser(frames_root), "onsets.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: run python data/onset.py --frames-root {frames_root}")
    with open(path) as f:
        return {row["clip_id"]: int(row["onset"]) for row in csv.DictReader(f)}


def montage(root, rows, out_path, per_clip=8):
    """One row per clip: `per_clip` evenly spaced frames, the one nearest the onset outlined in red."""
    lines = []
    for row in rows:
        n, onset = int(row["num_frames"]), int(row["onset"])
        picks = sorted(set(np.linspace(0, n - 1, per_clip).round().astype(int).tolist()))
        nearest = min(picks, key=lambda i: abs(i - onset))
        tiles = []
        for i in picks:
            img = cv2.resize(cv2.imread(os.path.join(root, row["clip_id"], f"{i + 1:06d}.jpg")), (128, 96))
            if i == nearest:
                cv2.rectangle(img, (0, 0), (127, 95), (0, 0, 255), 4)
            cv2.putText(img, str(i), (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            tiles.append(img)
        tiles += [np.zeros_like(tiles[0])] * (per_clip - len(tiles))
        label = np.zeros((96, 170, 3), np.uint8)
        cv2.putText(label, row["clip_id"][:20], (3, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(label, f"onset {onset}/{n}", (3, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        lines.append(np.hstack([label] + tiles))
    cv2.imwrite(out_path, np.vstack(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-root", required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--montage", help="write a spot-check image instead of onsets.csv")
    parser.add_argument("--clips", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    root = os.path.expanduser(args.frames_root)

    with open(os.path.join(root, "index.csv")) as f:
        index = list(csv.DictReader(f))

    if args.montage:
        onsets = load_onsets(root)
        rng = np.random.default_rng(args.seed)
        rows = [dict(r, onset=onsets[r["clip_id"]]) for r in rng.choice(index, size=args.clips, replace=False)]
        montage(root, rows, args.montage)
        print("wrote", args.montage)
        return

    with Pool(args.workers) as pool:
        result = dict(pool.map(_job, [(root, r["clip_id"]) for r in index], chunksize=16))
    out = os.path.join(root, "onsets.csv")
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "onset", "num_frames"])
        for r in index:
            writer.writerow([r["clip_id"], result[r["clip_id"]], r["num_frames"]])
    rel = np.array([result[r["clip_id"]] / int(r["num_frames"]) for r in index])
    print(f"{len(index)} onsets -> {out} | onset as fraction of clip: median {np.median(rel):.2f}, "
          f"10th pct {np.percentile(rel, 10):.2f}, 90th pct {np.percentile(rel, 90):.2f}")


if __name__ == "__main__":
    main()
