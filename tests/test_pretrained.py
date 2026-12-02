"""Kinetics checkpoint loading and TSM partial BN.
Run: python -m pytest tests/"""
import os
import sys

import torch
import torch.nn as nn
import torchvision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models.build import build_model, load_tsm_kinetics  # noqa: E402

SHIFTED = {3, 5, 6, 8, 9, 10, 12, 13, 15, 16}  # ops/models.py: residual blocks with len(conv) == 8


def tsm_name(tv_name):
    """torchvision mobilenet_v2 key -> key in the official TSM checkpoint (archs/mobilenet_v2.py layout)."""
    parts = tv_name.split(".")
    block = int(parts[1])
    if parts[2] == "conv":  # InvertedResidual: TSM keeps one flat Sequential
        flat = {1: {("0", "0"): "0", ("0", "1"): "1", ("1",): "3", ("2",): "4"}}.get(
            block, {("0", "0"): "0", ("0", "1"): "1", ("1", "0"): "3", ("1", "1"): "4", ("2",): "6", ("3",): "7"})
        inner = tuple(parts[3:-1])
        index = flat[inner]
        net = ".net" if block in SHIFTED and index == "0" else ""
        parts = parts[:3] + [index + net, parts[-1]]
    return "base_model." + ".".join(parts)  # the released file has no "module." prefix


def test_official_layout_loads_into_the_right_layers(tmp_path):
    source = torchvision.models.mobilenet_v2()
    state = {tsm_name(k): v.clone() for k, v in source.state_dict().items() if not k.startswith("classifier")}
    assert "base_model.features.3.conv.0.net.weight" in state  # shifted block, as in the checkpoint
    state["base_model.classifier.weight"], state["base_model.classifier.bias"] = torch.zeros(400, 1280), torch.zeros(400)
    path = tmp_path / "tsm.pth"
    torch.save({"state_dict": state}, path)  # the released file holds only state_dict

    target = torchvision.models.mobilenet_v2(num_classes=5)
    load_tsm_kinetics(target, str(path))
    for name, value in source.state_dict().items():
        if not name.startswith("classifier"):
            assert torch.equal(target.state_dict()[name], value), name


def test_partial_bn_freezes_all_but_first_bn():
    cfg = {"data": {"num_frames": 2},
           "model": {"backbone": "mobilenet_v2", "pretrained": "none", "shift": "causal", "shift_div": 8,
                     "num_classes": 5, "dropout": 0.8}}
    model = build_model(cfg)
    assert model.backbone.classifier[0].p == 0.8
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    frozen = bns[1:]  # same rule as train.py with train.partial_bn
    for m in frozen:
        m.weight.requires_grad = m.bias.requires_grad = False
    model.train()
    for m in frozen:
        m.eval()
    before = [m.running_mean.clone() for m in bns]
    model(torch.randn(2, 2, 3, 64, 64)).sum().backward()
    assert not torch.equal(bns[0].running_mean, before[0])  # first BN still adapts
    assert all(torch.equal(m.running_mean, b) for m, b in zip(frozen, before[1:]))
    assert all(m.weight.grad is None for m in frozen)
