"""Create an honest, captioned four-model demo from the prepared external clips.

Uses the first two clip IDs per class, never selection by model success. Inference
is sequential on the evaluation's eight uniform samples; playback shows only
logits available by the current source frame. This is a recorded-clip replay,
not a real-time camera benchmark. Requires ffmpeg and Denley's extracted weights.
"""
import argparse
import bisect
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.dataset import sample_indices  # noqa: E402
from engine import load_checkpoint  # noqa: E402
from eval.external import ExternalClips, configure_precision, external_config, verify_dataset  # noqa: E402
from models.temporal_shift import set_mode  # noqa: E402

CLASSES = ["forehand", "backhand", "serve", "volley", "smash"]
MODELS = [("mbv2_tsm", "MobileNetV2 + TSM"), ("mbv2_noshift", "MobileNetV2 / no shift"),
          ("mbv3s_tsm", "MobileNetV3-Small + TSM"), ("mbv3s_noshift", "MobileNetV3-Small / no shift")]
BG, PANEL, INK, MUTED, TEAL, BLUE = "#101b26", "#1b2b3a", "#f5f7f8", "#adbecb", "#67dcc5", "#89b7ff"
WIDTH, HEIGHT, FPS = 1280, 720, 30


def select_clips(manifest, per_class):
    selected = []
    for label in CLASSES:
        candidates = sorted((r for r in manifest if r["class_label"] == label), key=lambda r: r["clip_id"])
        if len(candidates) < per_class:
            raise ValueError(f"Need {per_class} clips for {label}")
        selected.extend(candidates[:per_class])
    return selected


def visible_step(indices, frame_index):
    """Latest causally available prediction, or None before the first sample."""
    step = bisect.bisect_right(indices, frame_index) - 1
    return step if step >= 0 else None


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def infer(selected, data_root, checkpoint_root):
    verify_dataset(data_root)
    references = list(csv.DictReader((ROOT / "results/recovered_heldout_20261202/summary.csv").open()))
    records = {r["clip_id"]: dict(metadata=r, models=[]) for r in selected}
    configure_precision(False)
    torch.set_num_threads(1)
    for prefix, title in MODELS:
        reference = next(r for r in references if r["model"].startswith(prefix + "_hflip_"))
        path = checkpoint_root / reference["model"] / "best.pt"
        digest = sha256(path)
        if digest != reference["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash does not match the recorded evaluation: {path}")
        model, cfg, checkpoint = load_checkpoint(str(path), torch.device("cpu"))
        if checkpoint["classes"] != CLASSES or cfg["data"]["num_frames"] != 8:
            raise ValueError("Unexpected checkpoint classes or frame count")
        dataset = ExternalClips(external_config(cfg, data_root))
        index = {row["clip_id"]: i for i, row in enumerate(dataset.meta)}
        for row in selected:
            clip, label = dataset[index[row["clip_id"]]]
            assert CLASSES[label] == row["class_label"]
            set_mode(model, "stream")  # independent clips must not inherit feature history
            logits = []
            with torch.inference_mode():
                for frame in clip:
                    logits.append(model(frame[None, None])[0].cpu())
            stacked = torch.stack(logits)
            probabilities = torch.softmax(stacked.cumsum(0) / torch.arange(1, 9)[:, None], dim=1)
            if not torch.isfinite(probabilities).all():
                raise ValueError("Nonfinite model probabilities")
            records[row["clip_id"]]["models"].append(dict(
                name=title, checkpoint_sha256=digest, checkpoint=reference["model"],
                indices=sample_indices(row["num_frames"], 8), probabilities=probabilities.tolist()))
        print(f"Inferred {len(selected)} clips: {title}", flush=True)
    return records


def font(size, bold=False):
    names = (["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "DejaVuSans-Bold.ttf"] if bold else
             ["/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"])
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


FONTS = {size: font(size) for size in (14, 16, 18, 20, 24, 28, 34, 48, 64)}


def text(draw, xy, value, size=20, color=INK):
    draw.text(xy, value, fill=color, font=FONTS[size])


def title_card(closing=False):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(canvas)
    d.rectangle((54, 66, 138, 72), fill=TEAL)
    text(d, (54, 100), "MIT 6.5940  /  EFFICIENT VIDEO UNDERSTANDING", 20, TEAL)
    text(d, (54, 170), "Tennis, frame by frame." if not closing else "A demo of transfer, too.", 64)
    lines = (["Four trained models. The same unseen tennis strokes.",
              "MobileNetV2 + MobileNetV3-Small, with and without temporal shift.",
              "Watch each prediction evolve as more frames are observed."] if not closing else
             ["These indoor shadow swings differ from the THETIS training videos.",
              "Wrong labels are shown alongside correct predictions.",
              "Five stroke classes; no idle/background class or event detection."])
    for i, line in enumerate(lines):
        text(d, (58, 286 + i * 48), line, 24, MUTED)
    text(d, (58, 478), "Recorded-video replay  /  full FP32  /  no retraining", 24, TEAL)
    text(d, (58, 525), "10 clips: the first two IDs per stroke, selected before inference.", 20, MUTED)
    text(d, (58, 562), "Eight uniform samples per clip; causal predictions with reset history.", 20, MUTED)
    text(d, (58, 645), "github.com/pradeepu191/tennis-tsm", 20)
    return canvas


def scene(record, frame, frame_index, scene_index, total):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(canvas)
    row = record["metadata"]
    text(d, (42, 26), "TENNIS / IN MOTION", 34)
    text(d, (44, 77), "Recorded-video demo  |  trained models  |  causal prefix predictions", 18, MUTED)
    text(d, (1090, 36), f"{scene_index:02d} / {total:02d}", 28, TEAL)
    text(d, (44, 119), "RECORDED STROKE: " + row["class_label"].upper(), 20, TEAL)
    # Full portrait source fits the display; inference uses verified square-padded prepared frames.
    rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    rgb.thumbnail((364, 468), Image.Resampling.LANCZOS)
    canvas.paste(rgb, (42 + (364 - rgb.width) // 2, 158 + (468 - rgb.height) // 2))
    for i, result in enumerate(record["models"]):
        y = 150 + i * 116
        accent = TEAL if "+ TSM" in result["name"] else BLUE
        d.rounded_rectangle((442, y, 1238, y + 102), radius=13, fill=PANEL)
        d.rectangle((442, y + 15, 446, y + 87), fill=accent)
        text(d, (462, y + 15), result["name"], 20, accent)
        step = visible_step(result["indices"], frame_index)
        if step is None:
            text(d, (462, y + 52), "Waiting for the first sampled frame", 24, MUTED)
            continue
        probs = result["probabilities"][step]
        prediction = int(np.argmax(probs))
        score = probs[prediction]
        text(d, (462, y + 48), CLASSES[prediction].capitalize(), 28)
        text(d, (850, y + 19), f"{step + 1}/8 frames observed", 16, MUTED)
        text(d, (705, y + 49), f"Top-class softmax: {score:.0%}", 20)
        status = "MATCH" if CLASSES[prediction] == row["class_label"] else "MISMATCH"
        text(d, (1100, y + 20), status, 16, accent if status == "MATCH" else "#f4ae8c")
        d.rounded_rectangle((705, y + 80, 1216, y + 86), radius=3, fill=BG)
        d.rounded_rectangle((705, y + 80, 705 + max(4, int(511 * score)), y + 86), radius=3, fill=accent)
    text(d, (44, 642), row["clip_id"] + "  |  original speed", 16, MUTED)
    text(d, (442, 642), "Same inputs across models. Predictions use only samples observed so far.", 16, MUTED)
    progress = max(0, min(1, (frame_index + 1) / row["num_frames"]))
    d.rectangle((44, 678, 1236, 683), fill=PANEL)
    if progress:
        d.rectangle((44, 678, 44 + int(1192 * progress), 683), fill=TEAL)
    return canvas


def render(records, source_root, out):
    """Protect original footage and preserve prior output until encoding succeeds."""
    if out.suffix.lower() != ".mp4":
        raise ValueError("Demo output must end in .mp4")
    for record in records.values():
        row = record["metadata"]
        source = source_root / row["clip_filename"]
        if out.resolve() == source.resolve():
            raise ValueError("Output cannot replace a source video")
        if sha256(source) != row["source_sha256"]:
            raise ValueError(f"Source video changed: {source}")
    with tempfile.TemporaryDirectory(prefix=".demo-", dir=out.parent) as temporary:
        encoded = Path(temporary) / "encoded.mp4"
        count = encode_video(records, source_root, encoded, out.parent)
        encoded.replace(out)
    return count


def encode_video(records, source_root, out, preview_dir):
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0", "-an",
               "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(out)]
    count = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        def write(frame, repeat=1):
            nonlocal count
            for _ in range(repeat):
                encoder.stdin.write(frame.tobytes())
            count += repeat
        try:
            write(title_card(), 6 * FPS)
            for number, record in enumerate(records.values(), 1):
                row = record["metadata"]
                source = source_root / row["clip_filename"]
                if sha256(source) != row["source_sha256"]:
                    raise ValueError(f"Source video changed: {source}")
                cap = cv2.VideoCapture(str(source))
                try:
                    if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > .01:
                        raise ValueError("Expected a readable 30-FPS source video")
                    index = 0
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        if index == 0:
                            write(scene(record, frame, -1, number, len(records)), FPS // 2)
                        composed = scene(record, frame, index, number, len(records))
                        write(composed)
                        if index == row["num_frames"] // 2:
                            composed.save(preview_dir / f"preview_{row['clip_id']}.jpg", quality=92)
                        index += 1
                    if index != row["num_frames"]:
                        raise ValueError(f"Frame count mismatch for {source}")
                    write(composed, FPS // 2)  # readable final prediction before the next clip
                finally:
                    cap.release()
                print(f"Rendered {number}/{len(records)}: {row['clip_id']}", flush=True)
            write(title_card(closing=True), 8 * FPS)
        finally:
            encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("ffmpeg video encoding failed")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "recordings/external_tennis/prepared_25")
    parser.add_argument("--source-root", type=Path, default=ROOT / "recordings/external_tennis")
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--out", type=Path, default=ROOT / "recordings/demo_20261207/tennis_tsm_demo.mp4")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    selected = select_clips(json.loads((args.data_root / "manifest.json").read_text()), 2)
    records = infer(selected, args.data_root, args.checkpoint_root)
    frames = render(records, args.source_root, args.out)
    provenance = dict(selection="First two clip IDs per class, before inference", classes=CLASSES,
                      inference="CPU FP32; sequential cached stream; running mean of 8 uniform sampled-frame logits",
                      video_frames=frames, fps=FPS, duration_seconds=frames / FPS,
                      video_sha256=sha256(args.out), records=records)
    args.out.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Created {args.out} ({frames / FPS:.1f} seconds)")


if __name__ == "__main__":
    main()
