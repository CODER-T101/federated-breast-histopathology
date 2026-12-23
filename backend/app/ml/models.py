"""DenseNet121 model helpers shared by every training mode."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def create_densenet121(num_classes: int = 2, pretrained: bool = True, dropout: float = 0.3):
    """DenseNet121 for benign/malignant breast histopathology classification."""
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.classifier.in_features, num_classes),
    )
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Stage 1: train only the classifier head."""
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def unfreeze_last_block(model: nn.Module) -> None:
    """Stage 2: fine-tune DenseBlock4, the final norm layer and the head."""
    freeze_backbone(model)
    for module in (model.features.denseblock4, model.features.norm5):
        for parameter in module.parameters():
            parameter.requires_grad = True


def configure_stage(model: nn.Module, stage: str) -> None:
    if stage == "head":
        freeze_backbone(model)
    elif stage == "finetune":
        unfreeze_last_block(model)
    else:
        raise ValueError(f"Unknown training stage {stage!r}.")


def set_frozen_batchnorm_eval(model: nn.Module) -> None:
    """Keep frozen BatchNorm layers from updating their running statistics.

    A frozen BatchNorm in eval mode is a fixed per-channel affine map, so it
    also never mixes information between samples (which matters for DP).
    """
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not any(parameter.requires_grad for parameter in module.parameters()):
                module.eval()


def extract_features(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """DenseNet121 pooled features (the classifier's input), shape [B, 1024]."""
    features = F.relu(model.features(images), inplace=True)
    return torch.flatten(F.adaptive_avg_pool2d(features, 1), 1)


def predict_probabilities(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Class probabilities, averaging over crops when given ``[B, N, C, H, W]``."""
    if images.dim() == 5:
        batch, crops = images.shape[:2]
        logits = model(images.flatten(0, 1)).float()
        return torch.softmax(logits, dim=1).view(batch, crops, -1).mean(dim=1)
    return torch.softmax(model(images).float(), dim=1)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def state_to_arrays(model: nn.Module) -> list:
    return [tensor.detach().cpu().numpy() for tensor in model.state_dict().values()]


def load_arrays(model: nn.Module, arrays: list) -> None:
    """Load a list of numpy arrays (Flower parameter order) into ``model``."""
    state = model.state_dict()
    if len(arrays) != len(state):
        raise ValueError(
            f"Parameter count mismatch: got {len(arrays)}, expected {len(state)}."
        )
    updated = {}
    for (name, current), array in zip(state.items(), arrays):
        tensor = torch.as_tensor(array, dtype=current.dtype, device=current.device)
        if tensor.shape != current.shape:
            raise ValueError(f"Parameter shape mismatch: {name}")
        updated[name] = tensor
    model.load_state_dict(updated, strict=True)
