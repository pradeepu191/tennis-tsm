"""Fetch only the THETIS RGB videos (about 3.5 GB) into a directory outside this repo.

The dataset lives in a git repo that also holds depth, mask and skeleton videos. A blobless
clone plus a sparse checkout of VIDEO_RGB downloads just the 1,980 RGB clips.

Usage: python data/download_thetis.py --out ~/data/thetis
"""
import argparse
import os
import subprocess

REPO = "https://github.com/THETIS-dataset/dataset"


def run(args, cwd=None):
    print("+", " ".join(args))
    subprocess.run(args, cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = os.path.expanduser(args.out)

    if not os.path.isdir(os.path.join(out, ".git")):
        run(["git", "clone", "--filter=blob:none", "--no-checkout", REPO, out])
    run(["git", "sparse-checkout", "set", "VIDEO_RGB"], cwd=out)
    run(["git", "checkout", "main"], cwd=out)

    count = 0
    for _, _, files in os.walk(os.path.join(out, "VIDEO_RGB")):
        for name in files:
            if name.endswith(".avi"):
                count += 1
    print(f"{count} RGB videos in {out}/VIDEO_RGB (expected 1980)")


if __name__ == "__main__":
    main()
