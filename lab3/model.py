import numpy as np
import torch
from torchvision import models

LR_HEAD = 3e-3
LR_BACKBONE = 3e-4
WEIGHT_DECAY = 1e-4

TRAINABLE = {
    "scratch": None,
    "frozen": ["fc"],
    "unfreeze": ["layer4", "fc"],
}

EVAL_MODULES = {
    "scratch": [],
    "frozen": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
    "unfreeze": ["conv1", "bn1", "layer1", "layer2", "layer3"],
}

TOP_MODULES = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]


def build(regime, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    weights = None if regime == "scratch" else models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Linear(512, 6)
    for name, p in model.named_parameters():
        names = TRAINABLE[regime]
        p.requires_grad = names is None or name.split(".")[0] in names
    model.to(device)
    if regime == "scratch":
        groups = [{"params": list(model.parameters()), "lr": LR_HEAD}]
    elif regime == "frozen":
        groups = [{"params": list(model.fc.parameters()), "lr": LR_HEAD}]
    else:
        groups = [
            {"params": list(model.fc.parameters()), "lr": LR_HEAD},
            {"params": list(model.layer4.parameters()), "lr": LR_BACKBONE},
        ]
    opt = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    return model, opt


def set_train_mode(model, regime):
    model.train()
    for name in EVAL_MODULES[regime]:
        getattr(model, name).eval()


def count(params):
    return sum(p.numel() for p in params)
