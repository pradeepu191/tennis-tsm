"""Fine-tune a backbone (with or without causal shift) on THETIS stroke clips."""
import argparse

import torch

from config import load_config
from models import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--frames-root")
    parser.add_argument("--out", default="checkpoints")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.frames_root:
        cfg["data"]["frames_root"] = args.frames_root
    torch.manual_seed(cfg["seed"])

    model = build_model(cfg)
    print(cfg["name"], sum(p.numel() for p in model.parameters()), "params")

    # TODO (CJ, Collin, days 2-5):
    #   - StrokeClips(cfg, "train" / "val", transform) loaders
    #   - SGD + cosine schedule from cfg["train"]
    #   - select best checkpoint on val macro-F1, never on test
    #   - save cfg and git commit alongside the checkpoint
    raise NotImplementedError


if __name__ == "__main__":
    main()
