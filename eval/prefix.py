"""Early action recognition: accuracy vs. fraction of the stroke observed.

For each held-out clip, predict from only the first 25/50/75/100% of frames
(cfg["eval"]["prefix_fractions"]) and report accuracy and macro-F1 at each point.

Open design choice to settle before running (affects what the curve means):
  A. Fixed frame count: resample `num_frames` frames inside the prefix. Same compute at every
     fraction, but the frame rate the model sees changes with the fraction.
  B. Fixed frame rate: stream the clip in order and read the running prediction at each cutoff.
     Matches deployment, needs stream mode and a fixed stride.
B is the honest streaming number. A is cheaper and works for the no-shift baseline too.

Caveat from the proposal: prefix length is only a proxy for stroke phase if clip boundaries
are consistent. Inspect clips before interpreting.
"""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="test")
    parser.parse_args()
    # TODO (CJ, Deepu, days 5-9): StrokeClips(..., prefix_fraction=f) per fraction,
    # reuse eval.classify.metrics, write results/<name>_prefix.csv.
    raise NotImplementedError


if __name__ == "__main__":
    main()
