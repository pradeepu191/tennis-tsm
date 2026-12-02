"""Causal (online) temporal shift.

Idea from Lin et al., "TSM: Temporal Shift Module for Efficient Video Understanding" (ICCV 2019).
Only past -> current shifting is used, so training matches streaming inference.
"""
import torch
import torch.nn as nn


def causal_shift(x, num_frames, shift_div=8):
    """Clip-mode shift for training and offline eval.

    x: (N*T, C, H, W) with frames of each clip contiguous and in temporal order.
    The first C/shift_div channels at time t are replaced by those from time t-1.
    At t=0 they are zero, which matches an empty cache at stream start.
    """
    nt, c, h, w = x.shape
    x = x.view(nt // num_frames, num_frames, c, h, w)
    fold = c // shift_div
    out = torch.zeros_like(x)
    out[:, 1:, :fold] = x[:, :-1, :fold]
    out[:, :, fold:] = x[:, :, fold:]
    return out.view(nt, c, h, w)


class CausalShift(nn.Module):
    """Wraps a block so its input is temporally shifted first.

    mode "clip":   input is (N*T, C, H, W), shift across the T axis.
    mode "stream": input is (1, C, H, W), one frame at a time, using a feature cache.
    Both modes compute the same function of the frame sequence. tests/ should assert that.
    """

    def __init__(self, block, num_frames, shift_div=8):
        super().__init__()
        self.block = block
        self.num_frames = num_frames
        self.shift_div = shift_div
        self.mode = "clip"
        self.cache = None

    def reset(self):
        self.cache = None

    def forward(self, x):
        if self.mode == "clip":
            return self.block(causal_shift(x, self.num_frames, self.shift_div))

        fold = x.shape[1] // self.shift_div
        current = x[:, :fold]
        if self.cache is None:
            past = torch.zeros_like(current)
        else:
            past = self.cache
        self.cache = current.detach().clone()
        return self.block(torch.cat([past, x[:, fold:]], dim=1))


def set_mode(model, mode):
    """Switch every CausalShift in `model` between "clip" and "stream", clearing caches."""
    for module in model.modules():
        if isinstance(module, CausalShift):
            module.mode = mode
            module.reset()
