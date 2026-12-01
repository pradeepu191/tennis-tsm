"""Build a contact sheet for labeling each subject's playing hand.

For every subject, shows three frames from one forehand clip (30%, 45% and 60% of the way
through), labeled with the subject ID. The racket is in the playing hand.

Usage: python scripts/handedness_sheet.py --frames-root ~/data/thetis_frames
Writes ~/data/handedness_sheet.jpg (kept out of the repo, it shows people) and, if it does not
exist yet, the template data/handedness.csv with a "?" for every subject. Replace each "?"
with L or R, then commit the CSV. The note column is free text (for example "filmed from behind").
"""
import argparse
import csv
import os

from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THUMB = (200, 150)
LABEL_H = 20
PER_ROW = 3
FRACTIONS = [0.30, 0.45, 0.60]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-root", default="~/data/thetis_frames")
    parser.add_argument("--token", default="foreflat", help="shot type token used in clip names")
    parser.add_argument("--out", default="~/data/handedness_sheet.jpg")
    args = parser.parse_args()
    root = os.path.expanduser(args.frames_root)

    # one clip per subject: the first repeat of the chosen shot type
    clips = {}
    with open(os.path.join(root, "index.csv")) as f:
        for row in csv.DictReader(f):
            subject = int(row["subject"])
            if row["clip_id"] == f"p{subject}_{args.token}_s{row['repeat']}" and subject not in clips:
                clips[subject] = (row["clip_id"], int(row["num_frames"]))
    subjects = sorted(clips)

    cell_w = THUMB[0] * len(FRACTIONS)
    cell_h = THUMB[1] + LABEL_H
    rows = (len(subjects) + PER_ROW - 1) // PER_ROW
    sheet = Image.new("RGB", (cell_w * PER_ROW, cell_h * rows), "white")
    draw = ImageDraw.Draw(sheet)

    for n, subject in enumerate(subjects):
        clip_id, num_frames = clips[subject]
        x0 = (n % PER_ROW) * cell_w
        y0 = (n // PER_ROW) * cell_h
        draw.text((x0 + 6, y0 + 4), f"p{subject}   ({clip_id})", fill="black")
        for k, fraction in enumerate(FRACTIONS):
            index = min(num_frames, max(1, round(fraction * num_frames)))
            frame = Image.open(os.path.join(root, clip_id, f"{index:06d}.jpg")).convert("RGB")
            sheet.paste(frame.resize(THUMB), (x0 + k * THUMB[0], y0 + LABEL_H))
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline="black")

    out = os.path.expanduser(args.out)
    sheet.save(out, quality=90)
    print(f"{len(subjects)} subjects -> {out}")

    template = os.path.join(ROOT, "data", "handedness.csv")
    if not os.path.exists(template):
        with open(template, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["subject", "hand", "note"])
            for subject in subjects:
                writer.writerow([subject, "?", ""])
        print(f"wrote template {template}: replace each ? with L or R")


if __name__ == "__main__":
    main()
