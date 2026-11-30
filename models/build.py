"""Model factory: 2D backbone, optional causal shift, average-over-time consensus head."""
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
    weights = "IMAGENET1K_V1" if model_cfg["pretrained"] == "imagenet" else None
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

    if model_cfg["shift"] == "causal":
        wrap(net, num_frames, model_cfg["shift_div"])
    elif model_cfg["shift"] != "none":
        raise ValueError(f"unknown shift {model_cfg['shift']}")

    return VideoClassifier(net, num_frames)
