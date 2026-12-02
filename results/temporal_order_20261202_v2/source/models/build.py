"""Model factory: 2D backbone, optional causal shift, average-over-time consensus head."""
import os

import torch
import torch.nn as nn
import torchvision

from .temporal_shift import CausalShift


def _wrap_mobilenet_v2(net, num_frames, shift_div):
    # Shift the input of the first conv in each residual InvertedResidual block,
    # as in the official online TSM MobileNetV2.
    for block in net.features:
        if isinstance(block, torchvision.models.mobilenetv2.InvertedResidual) and block.use_res_connect:
            block.conv[0] = CausalShift(block.conv[0], num_frames, shift_div)


def _wrap_mobilenet_v3(net, num_frames, shift_div):
    # Same rule as MobileNetV2: residual blocks only, shift the input of the block's first layer.
    # The squeeze-excite layers sit after the shifted conv, so they see mixed-time features.
    for block in net.features:
        if isinstance(block, torchvision.models.mobilenetv3.InvertedResidual) and block.use_res_connect:
            block.block[0] = CausalShift(block.block[0], num_frames, shift_div)


def _wrap_resnet(net, num_frames, shift_div):
    # Stretch goal. Shift the input of conv1 in each BasicBlock.
    for layer in [net.layer1, net.layer2, net.layer3, net.layer4]:
        for block in layer:
            block.conv1 = CausalShift(block.conv1, num_frames, shift_div)


def load_tsm_kinetics(net, path):
    """Load the official TSM MobileNetV2 Kinetics-400 checkpoint (mit-han-lab/temporal-shift-module,
    TSM_kinetics_RGB_mobilenetv2_shift8_blockres_avg_segment8_e100_dense.pth) into torchvision's
    mobilenet_v2. Same layers in the same order; only names differ (TSM: features.N.conv.K[.net],
    torchvision: nested ConvBNReLU). So tensors are matched in order and every shape is checked.
    The 400-class head is dropped, as the repo's --tune_from does for a new dataset; the released file
    stores it as base_model.classifier (test_models.py maps that name to new_fc), keys without "module."."""
    state = torch.load(path, map_location="cpu")
    theirs = [(k, v) for k, v in state.get("state_dict", state).items() if "fc" not in k and "classifier" not in k]
    ours = [k for k in net.state_dict() if not k.startswith("classifier")]
    if len(theirs) != len(ours):
        raise ValueError(f"{path}: {len(theirs)} backbone tensors, torchvision mobilenet_v2 has {len(ours)}")
    target = net.state_dict()
    for name, (their_name, value) in zip(ours, theirs):
        if value.shape != target[name].shape:
            raise ValueError(f"{their_name} {tuple(value.shape)} does not fit {name} {tuple(target[name].shape)}")
    net.load_state_dict({name: value for name, (_, value) in zip(ours, theirs)}, strict=False)


class VideoClassifier(nn.Module):
    def __init__(self, backbone, num_frames):
        super().__init__()
        self.backbone = backbone
        self.num_frames = num_frames

    def forward_frames(self, clips):
        """clips: (N, T, C, H, W) -> per-frame logits (N, T, K).

        With causal shift (or no shift), the logits at frame t depend only on frames <= t.
        The early-recognition eval relies on that.
        """
        n, t = clips.shape[:2]
        logits = self.backbone(clips.flatten(0, 1))
        return logits.view(n, t, -1)

    def forward(self, clips):
        # consensus: mean of per-frame logits over time
        return self.forward_frames(clips).mean(dim=1)


def build_model(cfg):
    model_cfg = cfg["model"]
    num_frames = cfg["data"]["num_frames"]
    name = model_cfg["backbone"]
    pretrained = model_cfg["pretrained"]
    weights = "IMAGENET1K_V1" if pretrained == "imagenet" else None
    if pretrained == "kinetics_tsm" and name != "mobilenet_v2":
        raise ValueError("pretrained: kinetics_tsm exists only for mobilenet_v2")
    num_classes = model_cfg["num_classes"]

    if name == "mobilenet_v2":
        net = torchvision.models.mobilenet_v2(weights=weights)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, num_classes)
        wrap = _wrap_mobilenet_v2
    elif name == "mobilenet_v3_small":
        net = torchvision.models.mobilenet_v3_small(weights=weights)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, num_classes)
        wrap = _wrap_mobilenet_v3
    elif name == "resnet18":
        net = torchvision.models.resnet18(weights=weights)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        wrap = _wrap_resnet
    else:
        raise ValueError(f"unknown backbone {name}")

    if pretrained == "kinetics_tsm":
        load_tsm_kinetics(net, os.path.expanduser(model_cfg["pretrained_path"]))
    if "dropout" in model_cfg:  # TSM's small-dataset fine-tuning uses 0.8; torchvision default 0.2
        net.classifier[0].p = model_cfg["dropout"]

    if model_cfg["shift"] == "causal":
        wrap(net, num_frames, model_cfg["shift_div"])
    elif model_cfg["shift"] != "none":
        raise ValueError(f"unknown shift {model_cfg['shift']}")

    return VideoClassifier(net, num_frames)
