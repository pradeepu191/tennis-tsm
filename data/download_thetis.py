"""Fetch the THETIS RGB videos into a local directory outside the repo.

Source: https://github.com/THETIS-dataset/dataset
TODO(day 1): confirm which archive holds the RGB videos, then implement the download here
so every teammate ends up with an identical directory tree.
"""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.parse_args()
    raise NotImplementedError("fill in once the RGB archive location is confirmed")


if __name__ == "__main__":
    main()
