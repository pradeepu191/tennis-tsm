"""Streaming stroke recognition on a recorded video (or webcam), one frame at a time.

The model runs in stream mode (causal shift with feature caches), like a live deployment. Two
details keep it consistent with training:
  * Frame spacing. Training samples num_frames frames spread over a whole THETIS clip, so the
    shift sees features about clip_length / num_frames apart (~0.4 s). Feeding every camera
    frame (~33 ms apart) would show the shift a time gap it never trained on. The demo therefore
    runs the model every `stride` seconds (default: mean THETIS clip length / fps / num_frames,
    from <frames_root>/index.csv, else 0.45 s), as the official TSM demo also skips frames.
  * Consensus. Training averages num_frames logits, so the display averages the last
    num_frames model outputs (like the TSM demo's history averaging).

Usage: python demo/run_video.py --ckpt checkpoints/mbv2_tsm/best.pt --video clip.mp4 --out out.mp4
       python demo/run_video.py --ckpt ... --webcam 0          # live window, q to quit
Writes the annotated video and a CSV timeline (time, per-class probabilities). Footage of real
people stays local; recordings/ and *.mp4 are gitignored.
"""
import argparse
import collections
import csv
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data.dataset import preprocess_frame  # noqa: E402
from engine import load_checkpoint  # noqa: E402
from models.temporal_shift import set_mode  # noqa: E402

THETIS_FPS = 18  # AVI header rate of almost all THETIS RGB clips


def default_stride_sec(cfg):
    path = os.path.join(os.path.expanduser(cfg["data"]["frames_root"]), "index.csv")
    if not os.path.exists(path):
        return 0.45
    with open(path) as f:
        lengths = [int(row["num_frames"]) for row in csv.DictReader(f)]
    return float(np.mean(lengths)) / THETIS_FPS / cfg["data"]["num_frames"]


def draw(frame, classes, probs, latency_ms):
    h, w = frame.shape[:2]
    panel_w = 220
    cv2.rectangle(frame, (0, 0), (panel_w, 30 + 24 * len(classes)), (0, 0, 0), -1)
    top = int(np.argmax(probs)) if probs is not None else -1
    title = f"{classes[top]} {probs[top]:.2f}" if probs is not None else "warming up"
    cv2.putText(frame, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    for i, name in enumerate(classes):
        y = 40 + 24 * i
        p = 0.0 if probs is None else float(probs[i])
        color = (0, 200, 0) if i == top else (180, 180, 180)
        cv2.rectangle(frame, (90, y - 12), (90 + int(120 * p), y + 4), color, -1)
        cv2.putText(frame, name, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(frame, f"model {latency_ms:.1f} ms", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video")
    source.add_argument("--webcam", type=int)
    parser.add_argument("--out", help="annotated video path (default: <video>_tsm.mp4)")
    parser.add_argument("--stride-sec", type=float, help="seconds between model steps (default from THETIS)")
    parser.add_argument("--mirror", action="store_true", help="flip frames horizontally (other handedness)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, cfg, checkpoint = load_checkpoint(args.ckpt, device)
    set_mode(model, "stream")
    classes = checkpoint["classes"]
    res, window = cfg["data"]["resolution"], cfg["data"]["num_frames"]
    stride_sec = args.stride_sec or default_stride_sec(cfg)

    cap = cv2.VideoCapture(args.video if args.video else args.webcam)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video or args.webcam}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    skip = max(1, round(fps * stride_sec))
    print(f"{cfg['name']} | {fps:.1f} fps source | model every {skip} frames ({skip / fps:.2f} s) | window {window}")

    writer, timeline = None, []
    if args.video:
        out = args.out or os.path.splitext(args.video)[0] + "_tsm.mp4"
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    history = collections.deque(maxlen=window)
    probs, latency_ms, i = None, 0.0, 0
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            if i % skip == 0:
                start = time.perf_counter()
                history.append(model(preprocess_frame(frame, res).to(device))[0].cpu())
                latency_ms = 1000 * (time.perf_counter() - start)
                probs = torch.softmax(torch.stack(list(history)).mean(dim=0), dim=0).numpy()
                timeline.append([i / fps] + probs.round(4).tolist())
            frame = draw(frame, classes, probs, latency_ms)
            if writer is not None:
                writer.write(frame)
            else:
                cv2.imshow("tennis-tsm", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            i += 1
    cap.release()
    if writer is not None:
        writer.release()
        csv_path = os.path.splitext(out)[0] + "_timeline.csv"
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerows([["time_s"] + classes] + timeline)
        print(f"wrote {out} and {csv_path} ({len(timeline)} model steps)")
    else:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
